"""Phase 2 scripted multi-object same-scene LIBERO data generator for Visual-Prompted SmolVLA.

Runs in WSL ($HOME/.venvs/vla-phase5/bin/python) with MUJOCO_GL=egl PYOPENGL_PLATFORM=egl.
Subcommands:
  - pilot:    30-episode Gate 2 test covering all 10 SKUs + hard mask-hit assert + sanity_grid.png
  - generate: Full verified multi-object dataset saved directly as a LeRobotDataset (PyAV compatible)
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np

from scripts.vp_benchmark_contract import render_agentview_and_masks
from scripts.vp_visual_prompt import (
    FIXED_VP_PROMPT,
    backproject_upright_pixel,
    draw_visual_prompt,
    draw_wrist_prompt_if_visible,
    upright_to_wire_uv,
    wire_to_upright_uv,
)
from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import SIZE

# Per-SKU grasp height offsets relative to the object's root body z-coordinate (meters).
# Positive = slightly above body origin; calibrated for LIBERO OSC_POSE Panda gripper.
GRASP_Z_OVERRIDE: dict[str, float] = {
    "alphabet_soup": 0.042,
    "tomato_sauce": 0.042,
    "salad_dressing": 0.066,
    "milk": 0.068,
    "ketchup": 0.056,
    "bbq_sauce": 0.060,
    "orange_juice": 0.068,
    "cream_cheese": 0.015,
    "butter": 0.015,
    "chocolate_pudding": 0.022,
}

# Hold-down orientation target: default top-down Panda gripper quaternion in robosuite world frame.
SAFE_Z_MIN = 0.22
BASKET_DROP_Z_OFFSET = 0.14
POS_SCALE = 0.05  # OSC_POSE controller output_max[:3]


def sku_from_obj_name(obj_name: str) -> str:
    return obj_name[:-2] if obj_name.endswith("_1") else obj_name


def largest_cc_centroid(mask: np.ndarray) -> tuple[float, float, list[int]]:
    """Return (cx, cy, bbox_xyxy) of the largest connected component inside mask."""
    u8 = mask.astype(np.uint8)
    n_lbl, lbls, stats, centroids = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if n_lbl <= 1:
        raise ValueError("Empty GT mask for object")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = [int(stats[best, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
    cx, cy = float(centroids[best][0]), float(centroids[best][1])
    # Guarantee (cx, cy) itself lies strictly inside the mask (for concave shapes).
    if not mask[int(round(cy)), int(round(cx))]:
        ys, xs = np.nonzero(lbls == best)
        d = (xs - cx) ** 2 + (ys - cy) ** 2
        idx = int(np.argmin(d))
        cx, cy = float(xs[idx]), float(ys[idx])
    return cx, cy, [x, y, x + bw - 1, y + bh - 1]


def render_wire_pair_and_seg(renderer, sim, scene_opt, *, with_seg: bool = False):
    """Render clean wire camera1 (agentview) & camera2 (wrist) via a single persistent MuJoCo Renderer.

    Avoids EGL context corruption from mixing robosuite's OffscreenRenderContext with mujoco.Renderer.close().
    Wire convention verified in Phase 0: wire = upright[:, ::-1] (horizontal flip).
    """
    import mujoco

    renderer.disable_segmentation_rendering()
    renderer.update_scene(sim.data._data, camera="agentview", scene_option=scene_opt)
    cam1_up = renderer.render().copy()
    cam1_wire = np.ascontiguousarray(cam1_up[:, ::-1])

    renderer.update_scene(sim.data._data, camera="robot0_eye_in_hand", scene_option=scene_opt)
    cam2_up = renderer.render().copy()
    cam2_wire = np.ascontiguousarray(cam2_up[:, ::-1])

    geom_seg = None
    if with_seg:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(sim.data._data, camera="agentview", scene_option=scene_opt)
        seg = renderer.render().copy()
        geom_seg = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
        renderer.disable_segmentation_rendering()
    return cam1_wire, cam2_wire, geom_seg


def compute_wire_marker_anchor_from_seg(sim, target_obj: str, geom_seg: np.ndarray, native) -> tuple[tuple[float, float], list[int], np.ndarray]:
    """Compute exact frame-0 wire marker (u, v), wire bbox, and wire GT mask (with hard assert)."""
    from scripts.vp_benchmark_contract import object_geom_ids

    gids = object_geom_ids(sim, native.objects_dict[target_obj].root_body)
    upright_mask = np.isin(geom_seg, gids)
    u_up, v_up, box_up = largest_cc_centroid(upright_mask)
    u_w, v_w = upright_to_wire_uv(u_up, v_up, SIZE)
    wire_mask = upright_mask[:, ::-1]
    assert wire_mask[int(round(v_w)), int(round(u_w))], (
        f"Hard orientation assert FAILED for {target_obj}: wire=({u_w:.1f},{v_w:.1f})"
    )
    box_w = [SIZE - 1 - box_up[2], box_up[1], SIZE - 1 - box_up[0], box_up[3]]
    return (u_w, v_w), box_w, wire_mask


def delta_action(cur_pos: np.ndarray, target_pos: np.ndarray, grip: float, gain: float = 1.0, max_norm: float = 0.85) -> np.ndarray:
    """Compute smooth OSC_POSE delta action toward target_pos in world frame."""
    d = (target_pos - cur_pos) / POS_SCALE * gain
    norm = float(np.linalg.norm(d))
    if norm > max_norm:
        d = d * (max_norm / norm)
    act = np.zeros(7, dtype=np.float32)
    act[:3] = np.clip(d, -1.0, 1.0)
    act[6] = float(grip)
    return act


def run_scripted_episode(
    env,
    target_obj: str,
    seed: int,
    rng: np.random.Generator,
    *,
    renderer=None,
    scene_opt=None,
    jitter_px: float = 4.0,
    xy_offset: tuple[float, float] = (0.0, 0.0),
    z_offset: float = 0.0,
    max_steps: int = 210,
    record_frames: bool = True,
    descend_max_norm: float = 0.60,
    close_steps: int = 12,
    hover_xy_jitter: float = 0.002,
    wrist_marker: bool = False,
    recovery_prob: float = 0.0,
) -> dict:
    """Execute one scripted pick-and-place episode for target_obj with locked frame-0 Visual Prompt."""
    import mujoco
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep

    state_proc = LiberoProcessorStep()
    raw, _ = env.reset(seed=seed)
    native = env._env.env
    sim = native.sim
    relation, goal_obj, destination = native.parsed_problem["goal_state"][0]
    if target_obj not in native.objects_dict:
        raise ValueError(f"{target_obj} missing from scene")

    owns_renderer = renderer is None
    if owns_renderer:
        scene_opt = mujoco.MjvOption()
        scene_opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
        renderer = mujoco.Renderer(sim.model._model, SIZE, SIZE)

    try:
        # Compute exact frame-0 wire marker from the clean persistent renderer (HARD ASSERT inside GT mask!).
        cam1_0, cam2_0, geom_seg = render_wire_pair_and_seg(renderer, sim, scene_opt, with_seg=True)
        (u0_clean, v0_clean), box_w_clean, _ = compute_wire_marker_anchor_from_seg(sim, target_obj, geom_seg, native)
        if jitter_px > 0:
            ju = float(rng.uniform(-jitter_px, jitter_px))
            jv = float(rng.uniform(-jitter_px, jitter_px))
        else:
            ju, jv = 0.0, 0.0
        u0, v0 = u0_clean + ju, v0_clean + jv

        # Calibrated frame-0 RGB-D back-projection using ONLY jittered (u0, v0) + noisy agentview depth (zero GT pose).
        p_est = None
        if wrist_marker:
            renderer.enable_depth_rendering()
            renderer.update_scene(sim.data._data, camera="agentview", scene_option=scene_opt)
            depth1 = renderer.render().copy()
            renderer.disable_depth_rendering()
            u0_up, v0_up = wire_to_upright_uv(u0, v0, SIZE)
            cx0 = int(np.clip(round(u0_up), 0, SIZE - 1))
            cy0 = int(np.clip(round(v0_up), 0, SIZE - 1))
            d_noisy = float(depth1[cy0, cx0]) + float(rng.normal(0.0, 0.004))
            cid1 = sim.model.camera_name2id("agentview")
            p_est = backproject_upright_pixel(
                sim.data.cam_xpos[cid1],
                sim.data.cam_xmat[cid1],
                float(sim.model.cam_fovy[cid1]),
                u0_up,
                v0_up,
                d_noisy,
                size=SIZE,
                ray_inset_m=0.015,
            )

        # Sanity assert: renderer matches robosuite frame-0 camera!
        obs0 = adapt_observation(raw, FIXED_VP_PROMPT, seed, 0)
        cam1_ref = np.frombuffer(obs0.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
        cam2_ref = np.frombuffer(obs0.images[1], dtype=np.uint8).reshape(SIZE, SIZE, 3)
        mae1 = float(np.mean(np.abs(cam1_0.astype(np.float32) - cam1_ref.astype(np.float32))))
        mae2 = float(np.mean(np.abs(cam2_0.astype(np.float32) - cam2_ref.astype(np.float32))))
        assert mae1 < 2.0 and mae2 < 2.0, f"Renderer camera mismatch! mae1={mae1:.3f} mae2={mae2:.3f}"

        # Disable robosuite internal camera rendering during scripted steps (we render cleanly via `renderer`!).
        cam_sensors = []
        for cname in env.camera_name:
            sensor = native._observables[cname]
            orig = sensor._sensor
            dummy = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
            def _reuse(_, arr=dummy):
                return arr
            _reuse.__modality__ = orig.__modality__
            cam_sensors.append((sensor, orig))
            sensor._sensor = _reuse

        # Helper to read current 3D poses from MuJoCo.
        obj_bid = sim.model.body_name2id(native.objects_dict[target_obj].root_body)
        bsk_key = destination if destination in native.objects_dict else destination.replace("_contain_region", "")
        if bsk_key not in native.objects_dict:
            bsk_key = "basket_1"
        bsk_bid = sim.model.body_name2id(native.objects_dict[bsk_key].root_body)
        init_obj_pos = sim.data.body_xpos[obj_bid].copy()
        init_bsk_pos = sim.data.body_xpos[bsk_bid].copy()

        sku = sku_from_obj_name(target_obj)
        base_grasp_z = GRASP_Z_OVERRIDE.get(sku, float(init_obj_pos[2]) + 0.008)
        grasp_z = max(0.012, base_grasp_z + z_offset)
        safe_z = max(SAFE_Z_MIN, float(init_obj_pos[2]) + 0.16)
        drop_z = float(init_bsk_pos[2]) + BASKET_DROP_Z_OFFSET

        hover_xy = init_obj_pos[:2] + np.asarray(xy_offset, dtype=np.float64) + rng.normal(0.0, hover_xy_jitter, size=2)
        grasp_pos = np.array([hover_xy[0], hover_xy[1], grasp_z], dtype=np.float64)
        hover_pos = np.array([hover_xy[0], hover_xy[1], safe_z], dtype=np.float64)
        basket_hover = np.array([init_bsk_pos[0] + rng.uniform(-0.015, 0.015), init_bsk_pos[1] + rng.uniform(-0.015, 0.015), safe_z + 0.03], dtype=np.float64)
        basket_drop = np.array([basket_hover[0], basket_hover[1], drop_z], dtype=np.float64)

        use_recovery = recovery_prob > 0.0 and float(rng.random()) < recovery_prob
        if use_recovery:
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rad = float(rng.uniform(0.012, 0.018))
            miss_xy = grasp_pos[:2] + np.array([rad * np.cos(ang), rad * np.sin(ang)], dtype=np.float64)
            miss_pos = np.array([miss_xy[0], miss_xy[1], grasp_z + 0.020], dtype=np.float64)
            recenter_pos = np.array([grasp_pos[0], grasp_pos[1], grasp_z + 0.050], dtype=np.float64)
        else:
            miss_pos = None
            recenter_pos = None

        phase = "hover"
        phase_steps = 0
        has_descended = False
        post_success_steps = 0
        success = False
        frames = []
        states = []
        actions = []
        snap_images = {}

        try:
            for step in range(max_steps):
                fmt_raw = raw if step == 0 else env._format_raw_obs(raw)
                eef_pos = np.asarray(fmt_raw["robot_state"]["eef"]["pos"], dtype=np.float64)
                obj_pos = sim.data.body_xpos[obj_bid].copy()
                if eef_pos[2] < 0.145:
                    has_descended = True

                if phase == "hover":
                    act = delta_action(eef_pos, hover_pos, grip=-1.0, gain=0.95, max_norm=0.80)
                    if np.linalg.norm(eef_pos - hover_pos) < 0.022 or phase_steps >= 45:
                        grasp_pos[:2] = obj_pos[:2] + np.asarray(xy_offset, dtype=np.float64)
                        if use_recovery:
                            miss_pos[:2] = grasp_pos[:2] + (miss_pos[:2] - hover_xy)
                            recenter_pos[:2] = grasp_pos[:2]
                            phase = "recovery_miss"
                        else:
                            phase = "descend"
                        phase_steps = 0
                elif phase == "recovery_miss":
                    act = delta_action(eef_pos, miss_pos, grip=-1.0, gain=0.85, max_norm=descend_max_norm)
                    if np.linalg.norm(eef_pos - miss_pos) < 0.014 or phase_steps >= 26:
                        phase = "recovery_hold"
                        phase_steps = 0
                elif phase == "recovery_hold":
                    act = delta_action(eef_pos, miss_pos, grip=-1.0, gain=0.40, max_norm=0.15)
                    if phase_steps >= 3:
                        phase = "recovery_recenter"
                        phase_steps = 0
                elif phase == "recovery_recenter":
                    act = delta_action(eef_pos, recenter_pos, grip=-1.0, gain=0.90, max_norm=0.55)
                    if np.linalg.norm(eef_pos - recenter_pos) < 0.014 or phase_steps >= 20:
                        phase = "descend"
                        phase_steps = 0
                elif phase == "descend":
                    act = delta_action(eef_pos, grasp_pos, grip=-1.0, gain=0.85, max_norm=descend_max_norm)
                    desc_thresh = 0.010 if descend_max_norm < 0.5 else 0.012
                    desc_cap = 44 if descend_max_norm < 0.5 else 38
                    if np.linalg.norm(eef_pos - grasp_pos) < desc_thresh or phase_steps >= desc_cap:
                        phase = "close"
                        phase_steps = 0
                elif phase == "close":
                    act = delta_action(eef_pos, grasp_pos, grip=1.0, gain=0.4, max_norm=0.20)
                    if phase_steps >= close_steps:
                        phase = "lift"
                        phase_steps = 0
                elif phase == "lift":
                    lift_tgt = np.array([grasp_pos[0], grasp_pos[1], safe_z], dtype=np.float64)
                    act = delta_action(eef_pos, lift_tgt, grip=1.0, gain=0.90, max_norm=0.75)
                    if phase_steps >= 18 and obj_pos[2] < init_obj_pos[2] + 0.020:
                        break
                    if eef_pos[2] >= safe_z - 0.025 or phase_steps >= 35:
                        phase = "move"
                        phase_steps = 0
                elif phase == "move":
                    act = delta_action(eef_pos, basket_hover, grip=1.0, gain=0.95, max_norm=0.80)
                    if np.linalg.norm(eef_pos[:2] - basket_hover[:2]) < 0.028 or phase_steps >= 48:
                        phase = "drop"
                        phase_steps = 0
                elif phase == "drop":
                    grip_cmd = 1.0 if phase_steps < 8 else -1.0
                    act = delta_action(eef_pos, basket_drop, grip=grip_cmd, gain=0.75, max_norm=0.55)
                    if phase_steps >= 26:
                        phase = "done"
                        phase_steps = 0
                else:
                    act = np.zeros(7, dtype=np.float32)
                    act[6] = -1.0

                if phase in ("hover", "move"):
                    act[:3] = np.clip(act[:3] + rng.normal(0.0, 0.015, size=3), -1.0, 1.0)

                need_snap = (step == 0) or (phase == "close" and phase_steps == 0) or (phase == "drop" and phase_steps == 9)
                if record_frames or need_snap:
                    if step == 0:
                        cam1, cam2 = cam1_0, cam2_0
                    else:
                        cam1, cam2, _ = render_wire_pair_and_seg(renderer, sim, scene_opt, with_seg=False)
                    cam1_marked = draw_visual_prompt(cam1, u0, v0, box_xyxy=None)
                    cam2_in = (
                        draw_wrist_prompt_if_visible(cam2, sim, p_est, float(eef_pos[2]), has_descended, size=SIZE)[0]
                        if (wrist_marker and p_est is not None)
                        else cam2
                    )
                    if step == 0:
                        snap_images["start"] = (cam1_marked.copy(), cam2_in.copy())
                    elif phase == "close" and phase_steps == 0:
                        snap_images["grasp"] = (cam1_marked.copy(), cam2_in.copy())
                    elif phase == "drop" and phase_steps == 9:
                        snap_images["drop"] = (cam1_marked.copy(), cam2_in.copy())
                    if record_frames:
                        # Compute exact LeRobot 8-dim state vector using LiberoProcessorStep (avoids 2*pi sign flip!).
                        rs_in = {"robot_state": {
                            "eef": {k: fmt_raw["robot_state"]["eef"][k][None, ...] for k in ("pos", "quat")},
                            "gripper": {"qpos": fmt_raw["robot_state"]["gripper"]["qpos"][None, ...]},
                        }}
                        st_vec = state_proc.observation(preprocess_observation(rs_in))["observation.state"][0].detach().cpu().numpy().astype(np.float32)
                        if step == 0:
                            st_diff = float(np.max(np.abs(st_vec - np.asarray(obs0.state, dtype=np.float32))))
                            assert st_diff < 1e-5, f"State vector mismatch vs adapt_observation: {st_diff}"
                        frames.append((cam1_marked, cam2_in))
                        states.append(st_vec)
                        actions.append(act.copy())

                raw, _, _, _ = env._env.step(act)
                phase_steps += 1
                step_ok = bool(native._eval_predicate([relation, target_obj, destination]))
                if step_ok:
                    success = True
                    post_success_steps += 1
                    if post_success_steps >= 4:
                        break
                if phase == "done" and phase_steps >= 6:
                    break
        finally:
            for sensor, orig in cam_sensors:
                sensor._sensor = orig
    finally:
        if owns_renderer:
            renderer.close()

    return {
        "target_obj": target_obj,
        "sku": sku,
        "canonical_goal": goal_obj,
        "is_swap": target_obj != goal_obj,
        "success": success,
        "steps": len(actions) if record_frames else step + 1,
        "u0_wire": round(u0, 2),
        "v0_wire": round(v0, 2),
        "u0_clean": round(u0_clean, 2),
        "v0_clean": round(v0_clean, 2),
        "wrist_marker": bool(wrist_marker),
        "used_recovery": bool(use_recovery),
        "frames": frames,
        "states": states,
        "actions": actions,
        "snaps": snap_images,
    }


def make_sanity_grid(snaps_by_sku: dict[str, dict], out_path: Path) -> None:
    """Save 10-row visual sanity grid: each SKU at start/grasp/drop (cam1 marked + cam2 wrist)."""
    rows = []
    for sku in sorted(snaps_by_sku.keys()):
        entry = snaps_by_sku[sku]
        snaps = entry["snaps"]
        ok = entry["success"]
        panels = []
        for stage in ("start", "grasp", "drop"):
            if stage in snaps:
                c1, c2 = snaps[stage]
                pair = np.concatenate([cv2.resize(c1, (160, 160)), cv2.resize(c2, (160, 160))], axis=1)
            else:
                pair = np.full((160, 320, 3), 30, dtype=np.uint8)
            color = (0, 255, 0) if ok else (255, 80, 80)
            pair = cv2.copyMakeBorder(pair, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(pair, f"{sku} [{stage}] {'OK' if ok else 'FAIL'}", (4, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
            panels.append(pair)
        rows.append(np.concatenate(panels, axis=1))
    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def cmd_pilot(args: argparse.Namespace) -> None:
    """30-episode Gate 2 check covering ALL 10 SKUs (task 0..9, state 6, 3 targets per task)."""
    rng = np.random.default_rng(123)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    snaps_by_sku = {}
    t0 = perf_counter()

    for tid in range(10):
        env, _ = make_env("libero_object", task_id=tid, init_state=args.state)
        try:
            native = env._env.env
            _, goal_obj, _ = native.parsed_problem["goal_state"][0]
            non_basket = [k for k in native.objects_dict if k != "basket_1"]
            # Always include canonical goal + 2 other objects in the same scene.
            others = [k for k in non_basket if k != goal_obj]
            chosen = [goal_obj] + others[:2]
            for obj in chosen:
                ep = run_scripted_episode(env, obj, seed=1000 + tid * 10, rng=rng, jitter_px=3.0, record_frames=False)
                if not ep["success"]:
                    # Test Plan B2 retry with slight offset.
                    ep = run_scripted_episode(
                        env, obj, seed=1001 + tid * 10, rng=rng, jitter_px=3.0,
                        xy_offset=(0.0, 0.0), z_offset=-0.005, record_frames=False,
                    )
                    ep["retried"] = True
                else:
                    ep["retried"] = False
                sku = ep["sku"]
                if sku not in snaps_by_sku or (ep["success"] and not snaps_by_sku[sku]["success"]):
                    snaps_by_sku[sku] = ep
                results.append({k: ep[k] for k in ("sku", "target_obj", "is_swap", "success", "steps", "retried", "u0_clean", "v0_clean")})
                print(f"PILOT t={tid} obj={obj} swap={ep['is_swap']} ok={ep['success']} st={ep['steps']} retry={ep['retried']}", flush=True)
        finally:
            env.close()

    make_sanity_grid(snaps_by_sku, args.output / "sanity_grid.png")
    by_sku = {}
    for sku in sorted({r["sku"] for r in results}):
        sub = [r for r in results if r["sku"] == sku]
        by_sku[sku] = {"ok": sum(r["success"] for r in sub), "total": len(sub)}
    total_ok = sum(r["success"] for r in results)
    summary = {
        "n_episodes": len(results),
        "total_success": total_ok,
        "rate_pct": round(100.0 * total_ok / len(results), 1),
        "first_try_success": sum(1 for r in results if r["success"] and not r["retried"]),
        "seconds": round(perf_counter() - t0, 1),
        "by_sku": by_sku,
        "episodes": results,
    }
    (args.output / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("PILOT_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "episodes"}), flush=True)


def create_dataset_with_fallback(repo_id: str, root: Path, fps: int = 20, *, streaming: bool = False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.images.camera1": {"dtype": "video", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channel"]},
        "observation.images.camera2": {"dtype": "video", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
        "action": {"dtype": "float32", "shape": (7,), "names": ["action"]},
    }
    modes = [(True, "h264"), (False, "h264"), (False, "libsvtav1")] if streaming else [(False, "h264"), (False, "libsvtav1")]
    for use_stream, codec in modes:
        try:
            if root.exists():
                shutil.rmtree(root)
            ds = LeRobotDataset.create(
                repo_id=repo_id,
                fps=fps,
                features=features,
                root=root,
                robot_type="panda",
                use_videos=True,
                vcodec=codec,
                batch_encoding_size=1,
                streaming_encoding=use_stream,
                encoder_threads=4,
                image_writer_processes=0,
                image_writer_threads=0 if use_stream else 4,
            )
            print(f"DATASET_CREATED codec={codec} streaming={use_stream} root={root}", flush=True)
            return ds, codec
        except Exception as exc:
            print(f"CODEC_FAILED {codec} streaming={use_stream}: {exc}", flush=True)
    raise RuntimeError("No supported video codec worked for LeRobotDataset.create")


def cmd_generate(args: argparse.Namespace) -> None:
    """Generate full verified multi-object same-scene LeRobotDataset from held-out train states."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rng = np.random.default_rng(args.seed)
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_root = out_dir / "dataset"

    # Strictly disjoint from test states (0, 2, 4) and gallery state (5)!
    forbidden = {0, 2, 4, 5}
    train_states = [s for s in range(args.state_start, args.state_end + 1) if s not in forbidden]
    if not train_states:
        raise ValueError("No valid train states after excluding {0, 2, 4, 5}")

    ds, codec = create_dataset_with_fallback("local/smolvla-vp-libero-object", ds_root, fps=20)
    per_sku = Counter()
    per_task = Counter()
    attempts = 0
    saved = 0
    swap_saved = 0
    t0 = perf_counter()

    target_per_task = max(1, args.target_episodes // 10)
    snaps_by_sku = {}

    for tid in range(10):
        saved_this_task = 0
        state_idx = 0
        while saved_this_task < target_per_task and state_idx < len(train_states) * 3:
            state = train_states[state_idx % len(train_states)]
            state_idx += 1
            env, _ = make_env("libero_object", task_id=tid, init_state=state)
            try:
                native = env._env.env
                non_basket = sorted(k for k in native.objects_dict if k != "basket_1")
                rng.shuffle(non_basket)
                for obj in non_basket:
                    if saved_this_task >= target_per_task:
                        break
                    attempts += 1
                    ep = run_scripted_episode(
                        env, obj, seed=args.seed + attempts, rng=rng,
                        jitter_px=args.jitter_px, record_frames=True,
                    )
                    if not ep["success"]:
                        # One rejection-sampling retry with slight downward grasp nudge.
                        attempts += 1
                        ep = run_scripted_episode(
                            env, obj, seed=args.seed + attempts, rng=rng,
                            jitter_px=args.jitter_px, z_offset=-0.005, record_frames=True,
                        )
                    if not ep["success"]:
                        continue

                    for (c1, c2), st, act in zip(ep["frames"], ep["states"], ep["actions"], strict=True):
                        ds.add_frame({
                            "observation.images.camera1": c1,
                            "observation.images.camera2": c2,
                            "observation.state": st,
                            "action": act,
                            "task": FIXED_VP_PROMPT,
                        })
                    ds.save_episode()
                    saved += 1
                    saved_this_task += 1
                    swap_saved += int(ep["is_swap"])
                    per_sku[ep["sku"]] += 1
                    per_task[str(tid)] += 1
                    if ep["sku"] not in snaps_by_sku:
                        snaps_by_sku[ep["sku"]] = ep
                    if saved % 25 == 0:
                        elapsed = perf_counter() - t0
                        print(f"PROGRESS saved={saved}/{args.target_episodes} attempts={attempts} rate={100*saved/attempts:.1f}% elapsed={elapsed:.0f}s", flush=True)
            finally:
                env.close()

    ds.finalize()
    if snaps_by_sku:
        make_sanity_grid(snaps_by_sku, out_dir / "sanity_grid_full.png")

    # Sanity reload check with PyAV.
    check_ds = LeRobotDataset("local/smolvla-vp-libero-object", root=str(ds_root), episodes=[0], video_backend="pyav")
    sample = check_ds[0]
    reload_ok = {
        "ep0_len": len(check_ds),
        "keys": sorted(sample.keys()),
        "task": str(sample["task"]),
        "state_shape": list(sample["observation.state"].shape),
        "action_shape": list(sample["action"].shape),
        "cam1_shape": list(sample["observation.images.camera1"].shape),
    }

    summary = {
        "codec": codec,
        "fixed_prompt": FIXED_VP_PROMPT,
        "train_states_pool": train_states,
        "forbidden_states": sorted(forbidden),
        "saved_episodes": saved,
        "swap_episodes": swap_saved,
        "attempts": attempts,
        "raw_success_rate_pct": round(100.0 * saved / max(1, attempts), 1),
        "seconds": round(perf_counter() - t0, 1),
        "per_sku": dict(sorted(per_sku.items())),
        "per_task": dict(per_task),
        "reload_check": reload_ok,
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GENERATE_DONE:", json.dumps(summary), flush=True)


def cmd_gen_shard(args: argparse.Namespace) -> None:
    """Fast parallel shard worker: saves verified episodes as compact .npz (zero ffmpeg inside worker)."""
    rng = np.random.default_rng(args.seed)
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    forbidden = {0, 2, 4, 5}
    train_states = [s for s in range(args.state_start, args.state_end + 1) if s not in forbidden]
    if not train_states:
        raise ValueError("No valid train states after excluding {0, 2, 4, 5}")

    attempts = 0
    saved = 0
    swap_saved = 0
    per_sku = Counter()
    per_task = Counter()
    t0 = perf_counter()
    meta_path = out_dir / "meta.jsonl"

    with meta_path.open("w", encoding="utf-8") as mf:
        for tid in args.tasks:
            saved_this_task = 0
            state_idx = 0
            while saved_this_task < args.per_task and state_idx < len(train_states) * 3:
                state = train_states[state_idx % len(train_states)]
                state_idx += 1
                env, _ = make_env("libero_object", task_id=tid, init_state=state)
                try:
                    native = env._env.env
                    non_basket = sorted(k for k in native.objects_dict if k != "basket_1")
                    rng.shuffle(non_basket)
                    for obj in non_basket:
                        if saved_this_task >= args.per_task:
                            break
                        attempts += 1
                        ep = run_scripted_episode(
                            env, obj, seed=args.seed + attempts, rng=rng,
                            jitter_px=args.jitter_px, record_frames=True,
                        )
                        if not ep["success"]:
                            attempts += 1
                            ep = run_scripted_episode(
                                env, obj, seed=args.seed + attempts, rng=rng,
                                jitter_px=args.jitter_px, z_offset=-0.005, record_frames=True,
                            )
                        if not ep["success"]:
                            continue

                        ep_file = f"ep_{tid:02d}_{saved_this_task:03d}.npz"
                        cam1_arr = np.stack([f[0] for f in ep["frames"]], axis=0)
                        cam2_arr = np.stack([f[1] for f in ep["frames"]], axis=0)
                        st_arr = np.stack(ep["states"], axis=0).astype(np.float32)
                        act_arr = np.stack(ep["actions"], axis=0).astype(np.float32)
                        np.savez(out_dir / ep_file, cam1=cam1_arr, cam2=cam2_arr, state=st_arr, action=act_arr)

                        rec = {
                            "file": ep_file,
                            "task_id": tid,
                            "state": state,
                            "target_obj": ep["target_obj"],
                            "sku": ep["sku"],
                            "canonical_goal": ep["canonical_goal"],
                            "is_swap": ep["is_swap"],
                            "steps": ep["steps"],
                            "u0_wire": ep["u0_wire"],
                            "v0_wire": ep["v0_wire"],
                        }
                        mf.write(json.dumps(rec) + "\n")
                        mf.flush()
                        saved += 1
                        saved_this_task += 1
                        swap_saved += int(ep["is_swap"])
                        per_sku[ep["sku"]] += 1
                        per_task[str(tid)] += 1
                        if saved % 10 == 0:
                            print(f"SHARD {out_dir.name}: saved={saved}/{args.per_task*len(args.tasks)} attempts={attempts} elapsed={perf_counter()-t0:.0f}s", flush=True)
                finally:
                    env.close()

    summary = {
        "tasks": args.tasks,
        "train_states_pool": train_states,
        "forbidden_states": sorted(forbidden),
        "saved": saved,
        "swap_saved": swap_saved,
        "attempts": attempts,
        "seconds": round(perf_counter() - t0, 1),
        "per_sku": dict(sorted(per_sku.items())),
        "per_task": dict(per_task),
    }
    (out_dir / "shard_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SHARD_DONE {out_dir.name}: {json.dumps(summary)}", flush=True)


def cmd_pack_dataset(args: argparse.Namespace) -> None:
    """Pack all .npz shards deterministically into one clean LeRobotDataset (h264, PyAV verified)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = perf_counter()
    shard_dirs = sorted(p for p in args.shards_dir.iterdir() if p.is_dir() and (p / "meta.jsonl").exists())
    if not shard_dirs:
        raise RuntimeError(f"No shard directories with meta.jsonl found in {args.shards_dir}")

    entries = []
    total_attempts = 0
    train_states_pool = None
    forbidden_states = [0, 2, 4, 5]
    for sd in shard_dirs:
        ss = json.loads((sd / "shard_summary.json").read_text(encoding="utf-8"))
        total_attempts += int(ss["attempts"])
        train_states_pool = ss["train_states_pool"]
        for line in (sd / "meta.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append((sd, json.loads(line)))
    entries.sort(key=lambda pair: (pair[1]["task_id"], pair[1]["file"]))
    print(f"PACKING {len(entries)} episodes from {len(shard_dirs)} shards (attempts={total_attempts})", flush=True)

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_root = out_dir / "dataset"
    ds, codec = create_dataset_with_fallback("local/smolvla-vp-libero-object", ds_root, fps=20, streaming=True)

    per_sku = Counter()
    per_task = Counter()
    swap_saved = 0
    snaps_by_sku = {}

    for idx, (sd, rec) in enumerate(entries):
        with np.load(sd / rec["file"]) as npz:
            cam1 = npz["cam1"]
            cam2 = npz["cam2"]
            state = npz["state"]
            action = npz["action"]
        t_len = len(action)
        for j in range(t_len):
            ds.add_frame({
                "observation.images.camera1": cam1[j],
                "observation.images.camera2": cam2[j],
                "observation.state": state[j],
                "action": action[j],
                "task": FIXED_VP_PROMPT,
            })
        ds.save_episode()

        sku = rec["sku"]
        per_sku[sku] += 1
        per_task[str(rec["task_id"])] += 1
        swap_saved += int(rec["is_swap"])
        if sku not in snaps_by_sku and t_len >= 3:
            snaps_by_sku[sku] = {
                "success": True,
                "snaps": {
                    "start": (cam1[0].copy(), cam2[0].copy()),
                    "grasp": (cam1[min(t_len // 2, t_len - 1)].copy(), cam2[min(t_len // 2, t_len - 1)].copy()),
                    "drop": (cam1[t_len - 1].copy(), cam2[t_len - 1].copy()),
                },
            }
        if (idx + 1) % 50 == 0 or (idx + 1) == len(entries):
            print(f"PACKED {idx+1}/{len(entries)} elapsed={perf_counter()-t0:.0f}s", flush=True)

    ds.finalize()
    if snaps_by_sku:
        make_sanity_grid(snaps_by_sku, out_dir / "sanity_grid_full.png")

    check_ds = LeRobotDataset("local/smolvla-vp-libero-object", root=str(ds_root), episodes=[0], video_backend="pyav")
    sample = check_ds[0]
    reload_ok = {
        "ep0_len": len(check_ds),
        "keys": sorted(sample.keys()),
        "task": str(sample["task"]),
        "state_shape": list(sample["observation.state"].shape),
        "action_shape": list(sample["action"].shape),
        "cam1_shape": list(sample["observation.images.camera1"].shape),
    }

    summary = {
        "codec": codec,
        "fixed_prompt": FIXED_VP_PROMPT,
        "train_states_pool": train_states_pool,
        "forbidden_states": forbidden_states,
        "saved_episodes": len(entries),
        "swap_episodes": swap_saved,
        "attempts": total_attempts,
        "raw_success_rate_pct": round(100.0 * len(entries) / max(1, total_attempts), 1),
        "pack_seconds": round(perf_counter() - t0, 1),
        "per_sku": dict(sorted(per_sku.items())),
        "per_task": dict(per_task),
        "reload_check": reload_ok,
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("PACK_DONE:", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pilot")
    p.add_argument("--state", type=int, default=6)
    p.add_argument("--output", type=Path, default=Path("artifacts/vp-vla/phase2"))
    p.set_defaults(func=cmd_pilot)

    p = sub.add_parser("generate")
    p.add_argument("--target-episodes", type=int, default=700)
    p.add_argument("--state-start", type=int, default=6)
    p.add_argument("--state-end", type=int, default=35)
    p.add_argument("--jitter-px", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("artifacts/vp-vla/phase2"))
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("gen-shard")
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--per-task", type=int, default=40)
    p.add_argument("--state-start", type=int, default=6)
    p.add_argument("--state-end", type=int, default=35)
    p.add_argument("--jitter-px", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_gen_shard)

    p = sub.add_parser("pack-dataset")
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_pack_dataset)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
