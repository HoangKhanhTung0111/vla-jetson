"""Paired closed-loop LIBERO evaluation for Visual-Prompted SmolVLA checkpoints.

Runs in WSL ($HOME/.venvs/vla-phase5/bin/python) with MUJOCO_GL=egl PYOPENGL_PLATFORM=egl.
CRITICAL: Reads frozen Phase 0 GT masks from disk without creating/closing mujoco.Renderer
after env.reset(), preventing EGL FBO corruption.
"""

import argparse
from collections import deque
from hashlib import sha256
import http.client
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from scripts.eval_ood_robustness import perturb_rgb
from scripts.vp_generate_data import delta_action, largest_cc_centroid
from scripts.vp_visual_prompt import (
    FIXED_VP_PROMPT,
    backproject_upright_pixel,
    draw_visual_prompt,
    draw_wrist_prompt_if_visible,
    upright_to_wire_uv,
    wire_to_upright_uv,
)
from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import HORIZON, PADDED_ACTION_DIM, SIZE


class RemotePolicyBackend:
    """Remote Jetson C++/CUDA PolicyServer backend over loopback or SSH tunnel."""

    def __init__(self, host: str, port: int, horizon: int, ssh_target: str | None = None):
        from scripts.eval_smolvla_plus_remote import LoopbackPolicyClient
        from vla_jetson.libero_wire import Observation

        self._Client = LoopbackPolicyClient
        self._Obs = Observation
        self.host = host
        self.port = port
        self.ssh_target = ssh_target
        self.horizon = horizon
        self.client = LoopbackPolicyClient(host, port, timeout=120, ssh_target=ssh_target)
        self.chunk_latencies_ms = self.client.chunk_latencies_ms
        self.server_inf_ms = self.client.server_inf_ms
        self.budget_ms = float(horizon) * 50.0  # 20 Hz control loop = 50 ms per step
        self.info = self.client.info | {"remote_port": port, "horizon": horizon, "budget_ms": self.budget_ms}
        self._monitoring = False

    def _reconnect(self):
        old_lats = self.chunk_latencies_ms
        old_sinf = self.server_inf_ms
        try:
            self.client.close()
        except Exception:
            pass
        self.client = self._Client(self.host, self.port, timeout=120, ssh_target=self.ssh_target)
        self.client.chunk_latencies_ms = old_lats
        self.client.server_inf_ms = old_sinf
        self.chunk_latencies_ms = old_lats
        self.server_inf_ms = old_sinf
        if self._monitoring:
            self.start_monitor()

    def start_monitor(self):
        try:
            self.client._post_empty("/v1/start")
            self._monitoring = True
        except Exception:
            self._monitoring = False

    def stop_monitor(self):
        if not self._monitoring:
            return None
        self._monitoring = False
        try:
            return self.client._post_empty("/v1/stop")
        except Exception:
            return None

    def predict(
        self,
        observation,
        cam1_override: np.ndarray | None = None,
        cam2_override: np.ndarray | None = None,
        task_override: str | None = None,
    ):
        task_text = task_override if task_override is not None else observation.task
        img0 = np.ascontiguousarray(cam1_override).tobytes() if cam1_override is not None else observation.images[0]
        img1 = np.ascontiguousarray(cam2_override).tobytes() if cam2_override is not None else observation.images[1]
        wire_obs = self._Obs(observation.step, task_text, observation.state, (img0, img1), observation.noise)
        try:
            return self.client.predict(wire_obs)
        except (OSError, http.client.HTTPException, AttributeError):
            self._reconnect()
            return self.client.predict(wire_obs)

    def close(self):
        self.client.close()


class VisualPromptSmolVLABackend:
    """Local PyTorch backend for fine-tuned Visual-Prompted SmolVLA checkpoints."""

    def __init__(self, model_dir: Path, backbone_dir: Path, horizon: int, denoising_steps: int = 10):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.model_dir = model_dir.resolve()
        self.backbone_dir = backbone_dir.resolve()
        self.chunk_latencies_ms: list[float] = []

        config = PreTrainedConfig.from_pretrained(self.model_dir, local_files_only=True)
        config.n_action_steps = horizon
        config.num_steps = denoising_steps
        config.vlm_model_name = str(self.backbone_dir)
        config.load_vlm_weights = False
        config.device = "cuda"

        torch.cuda.reset_peak_memory_stats()
        self.policy = SmolVLAPolicy.from_pretrained(
            self.model_dir, config=config, local_files_only=True, strict=True
        ).eval()
        self.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)

        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=str(self.model_dir),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(self.backbone_dir)}},
        )
        self.info = {
            "model_dir": str(self.model_dir),
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "denoising_steps": config.num_steps,
            "num_vlm_layers": config.num_vlm_layers,
            "empty_cameras": config.empty_cameras,
            "param_count": sum(p.numel() for p in self.policy.parameters()),
            "parameter_dtypes": sorted({str(p.dtype) for p in self.policy.parameters()}),
        }

    @torch.inference_mode()
    def predict(
        self,
        observation,
        cam1_override: np.ndarray | None = None,
        cam2_override: np.ndarray | None = None,
        task_override: str | None = None,
    ):
        task_text = task_override if task_override is not None else observation.task
        batch = {"task": task_text, "observation.state": torch.tensor(observation.state)}

        raw_cam1 = (
            cam1_override
            if cam1_override is not None
            else np.frombuffer(observation.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
        )
        raw_cam2 = (
            cam2_override
            if cam2_override is not None
            else np.frombuffer(observation.images[1], dtype=np.uint8).reshape(SIZE, SIZE, 3)
        )

        # Feed camera1/camera2 directly so checkpoints work with or without rename_map.
        batch["observation.images.camera1"] = (
            torch.from_numpy(np.array(raw_cam1, copy=True)).permute(2, 0, 1).contiguous().float().div_(255)
        )
        batch["observation.images.camera2"] = (
            torch.from_numpy(np.array(raw_cam2, copy=True)).permute(2, 0, 1).contiguous().float().div_(255)
        )

        batch = self.pre(batch)
        noise = torch.frombuffer(bytearray(observation.noise), dtype=torch.float32).reshape(
            1, HORIZON, PADDED_ACTION_DIM
        )
        self.policy.reset()
        torch.cuda.synchronize()
        t0 = perf_counter()
        action = self.policy.predict_action_chunk(batch, noise=noise.to("cuda"))
        torch.cuda.synchronize()
        self.chunk_latencies_ms.append((perf_counter() - t0) * 1000.0)
        return self.post(action)[0].detach().cpu().numpy()


def _cached_sensor(original, frame):
    def reuse(_):
        return frame

    reuse.__modality__ = original.__modality__
    return reuse


def _compute_oracle_anchor(pack_dir: Path, scene_meta: dict, target_obj: str) -> tuple[tuple[float, float], list[int], np.ndarray]:
    masks_npz = np.load(pack_dir / scene_meta["masks_npz"])
    if target_obj not in masks_npz:
        raise KeyError(f"Target {target_obj} missing from {scene_meta['masks_npz']}")
    upright_mask = masks_npz[target_obj].astype(bool)
    u_up, v_up, box_up = largest_cc_centroid(upright_mask)
    u_w, v_w = upright_to_wire_uv(u_up, v_up, SIZE)
    wire_mask = upright_mask[:, ::-1]
    cu = int(np.clip(round(u_w), 0, SIZE - 1))
    cv = int(np.clip(round(v_w), 0, SIZE - 1))
    assert wire_mask[cv, cu], f"Oracle mask-hit assert FAILED for {target_obj} in {scene_meta['scene_id']}: wire=({u_w:.1f},{v_w:.1f})"
    box_w = [SIZE - 1 - box_up[2], box_up[1], SIZE - 1 - box_up[0], box_up[3]]
    return (u_w, v_w), box_w, wire_mask


def _apply_ood_wire(rgb: np.ndarray, condition: str, seed: int, step: int, cam_idx: int) -> np.ndarray:
    if not condition or condition == "clean":
        return rgb
    raw_b = perturb_rgb(np.ascontiguousarray(rgb).tobytes(), condition, seed=seed, step=step, cam_idx=cam_idx)
    return np.frombuffer(raw_b, dtype=np.uint8).reshape(SIZE, SIZE, 3).copy()


def _offline_wire_mask_hit(pack_dir: Path, scene_meta: dict, target_obj: str, uv_wire: list[float] | None, ood_cond: str) -> tuple[bool, bool]:
    if uv_wire is None:
        return False, False
    with np.load(pack_dir / scene_meta["masks_npz"]) as npz:
        upright_mask = npz[target_obj].astype(bool)
    wire_mask = upright_mask[:, ::-1]
    if ood_cond == "shift_8px":
        # perturb_rgb pads (8, 0) top and (8, 0) left -> mask shifts down +8, right +8.
        shifted = np.pad(wire_mask, ((8, 0), (8, 0)), mode="edge")[:SIZE, :SIZE]
        wire_mask = shifted
    cx = int(np.clip(round(uv_wire[0]), 0, SIZE - 1))
    cy = int(np.clip(round(uv_wire[1]), 0, SIZE - 1))
    hit_exact = bool(wire_mask[cy, cx])
    ys, xs = np.nonzero(wire_mask)
    if len(xs) == 0:
        return False, False
    min_dist = float(np.sqrt(((xs - uv_wire[0]) ** 2 + (ys - uv_wire[1]) ** 2).min()))
    return hit_exact, bool(hit_exact or min_dist <= 8.0)


def _estimate_p_est_from_rgbd(sim, marker_uv_wire: tuple[float, float], ood_cond: str) -> np.ndarray:
    """Estimate 3D target point at frame 0 from marker pixel + agentview RGB-D depth (zero GT pose)."""
    _, d_raw = sim.render(SIZE, SIZE, camera_name="agentview", depth=True)
    extent = float(sim.model.stat.extent)
    near = float(sim.model.vis.map.znear) * extent
    far = float(sim.model.vis.map.zfar) * extent
    d_lin_up = (near / (1.0 - d_raw * (1.0 - near / far)))[::-1].copy()
    # Apply the exact same edge-pad shift in wire frame under shift_8px OOD (zero GT leakage).
    d_wire = d_lin_up[:, ::-1]
    if ood_cond == "shift_8px":
        d_wire = np.pad(d_wire, ((8, 0), (8, 0)), mode="edge")[:SIZE, :SIZE]
    u_w, v_w = marker_uv_wire
    u_up, v_up = wire_to_upright_uv(u_w, v_w, SIZE)
    d_up = d_wire[:, ::-1]
    cx = int(np.clip(round(u_up), 0, SIZE - 1))
    cy = int(np.clip(round(v_up), 0, SIZE - 1))
    depth_m = float(d_up[cy, cx])
    cid = sim.model.camera_name2id("agentview")
    return backproject_upright_pixel(
        sim.data.cam_xpos[cid],
        sim.data.cam_xmat[cid],
        float(sim.model.cam_fovy[cid]),
        u_up,
        v_up,
        depth_m,
        size=SIZE,
        ray_inset_m=0.015,
    )


def run_episode(
    env,
    contract,
    backend: VisualPromptSmolVLABackend,
    *,
    case: dict,
    pack_dir: Path,
    scene_meta: dict,
    marker_mode: str,
    horizon: int,
    seed: int,
    save_filmstrip: bool = False,
    grounder=None,
    wrist_marker: bool = False,
    retry_max: int = 0,
) -> tuple[dict, np.ndarray | None, list[np.ndarray]]:
    env.init_state_id = case["state"]
    raw, _ = env.reset(seed=seed)
    native = env._env.env
    sim = native.sim
    relation, goal, destination = native.parsed_problem["goal_state"][0]
    target_obj = case["target"]
    if target_obj not in native.objects_dict:
        raise ValueError(f"{target_obj} missing from scene {case['scene_id']}")

    ood_cond = case.get("ood", "clean")
    first = adapt_observation(raw, case["prompt"], seed, 0)
    first_wire = np.frombuffer(first.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)

    # Verify live frame-0 orientation and scene match frozen Phase 0 contract.
    ref_wire_bgr = cv2.imread(str(pack_dir / scene_meta["wire_png"]))
    if ref_wire_bgr is None:
        raise FileNotFoundError(f"Missing reference wire image: {pack_dir / scene_meta['wire_png']}")
    ref_wire = cv2.cvtColor(ref_wire_bgr, cv2.COLOR_BGR2RGB)
    frame0_mae = float(np.mean(np.abs(first_wire.astype(np.float32) - ref_wire.astype(np.float32))))
    assert frame0_mae < 1.0, (
        f"Frame-0 MAE drift for {case['scene_id']} (state={case['state']}, seed={seed}): mae={frame0_mae:.4f}"
    )

    first_wire_p = _apply_ood_wire(first_wire, ood_cond, seed, 0, 0)

    marker_uv = None
    marker_box = None
    task_override = None
    grounder_info = {}
    if marker_mode == "oracle":
        marker_uv, marker_box, _ = _compute_oracle_anchor(pack_dir, scene_meta, target_obj)
        if ood_cond == "shift_8px":
            marker_uv = (min(marker_uv[0] + 8.0, SIZE - 1.0), min(marker_uv[1] + 8.0, SIZE - 1.0))
        task_override = FIXED_VP_PROMPT
    elif marker_mode == "grounder":
        if grounder is None:
            raise ValueError("grounder instance required for marker_mode='grounder'")
        upright_p = np.ascontiguousarray(first_wire_p[:, ::-1])
        g = grounder.ground(upright_p, case["prompt"])
        if g["center_uv_wire"] is not None:
            marker_uv = (float(g["center_uv_wire"][0]), float(g["center_uv_wire"][1]))
            b = g["box_xyxy"]
            marker_box = [SIZE - 1 - b[2], b[1], SIZE - 1 - b[0], b[3]]
        hit_exact, hit_8px = _offline_wire_mask_hit(pack_dir, scene_meta, target_obj, g["center_uv_wire"], ood_cond)
        grounder_info = {
            "routed_sku": g["routed_sku"],
            "route_score": g["route_score"],
            "match_score": g["match_score"],
            "grounder_ms": g["total_ms"],
            "grounder_n_props": g["n_proposals"],
            "grounder_hit_exact": hit_exact,
            "grounder_hit_8px": hit_8px,
        }
        task_override = FIXED_VP_PROMPT
    elif marker_mode == "none":
        task_override = case["prompt"]
    else:
        raise ValueError(f"Unsupported marker_mode={marker_mode!r}")

    preview_frame = (
        draw_visual_prompt(first_wire_p, marker_uv[0], marker_uv[1])
        if marker_uv is not None
        else first_wire_p.copy()
    )

    p_est = None
    if wrist_marker and marker_uv is not None:
        p_est = _estimate_p_est_from_rgbd(sim, marker_uv, ood_cond)

    cameras = []
    if horizon > 1:
        for name in env.camera_name:
            sensor = native._observables[name]
            camera = sensor._sensor
            cameras.append((sensor, camera, _cached_sensor(camera, raw["pixels"][env.camera_name_mapping[name]])))

    # 3D geometry tracking for zero-overhead failure diagnostics.
    obj_bids = {
        obj_name: sim.model.body_name2id(obj.root_body)
        for obj_name, obj in native.objects_dict.items()
        if obj_name != "basket_1"
    }
    init_z = {name: float(sim.data.body_xpos[bid][2]) for name, bid in obj_bids.items()}
    min_eef_to_target_xy = float("inf")
    min_eef_to_canonical_xy = float("inf")
    min_eef_z = float("inf")
    closest_obj_at_lowest_z = None
    closest_dist_at_lowest_z = float("inf")
    max_target_lift = 0.0
    max_other_lift = 0.0
    max_other_lift_obj = None
    film_targets = [0, 45, 90, 140, 200]
    film_frames: list[np.ndarray] = []
    next_film_idx = 0

    initial_sha = sha256(first.encode()).hexdigest()
    begin = perf_counter()
    calls = 0
    success = False
    canonical_success = False
    chunk = None
    step = 0
    # Zero-GT proprioceptive state for Method 2 auto-retry & wrist-marker stop rule.
    has_descended = False
    low_z_seen = float("inf")
    close_cmd_streak = 0
    eef_hist: deque[np.ndarray] = deque(maxlen=65)
    retries_used = 0
    retry_triggers: list[str] = []
    last_retry_step = -999
    retry_active = False
    retry_steps_left = 0
    retry_target: np.ndarray | None = None
    chunk_step = 0
    retry_offsets = ((0.010, 0.0), (-0.010, 0.008))
    try:
        for step in range(contract["horizon"]):
            fmt_cur = first if step == 0 else None
            if retry_active:
                cur_obs = env._format_raw_obs(raw)
                cur_eef = np.asarray(cur_obs["robot_state"]["eef"]["pos"], dtype=np.float64)
                action = delta_action(cur_eef, retry_target, grip=-1.0, gain=0.95, max_norm=0.80)
                retry_steps_left -= 1
                need_frame = retry_steps_left == 0
                if retry_steps_left == 0:
                    retry_active = False
                    chunk_step = 0
            else:
                if chunk_step % horizon == 0:
                    obs_seed = seed + retries_used * 1000
                    obs = first if (step == 0 and retries_used == 0) else adapt_observation(env._format_raw_obs(raw), case["prompt"], obs_seed, step)
                    cam1_wire = np.frombuffer(obs.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                    cam2_wire = np.frombuffer(obs.images[1], dtype=np.uint8).reshape(SIZE, SIZE, 3)
                    cam1_p = first_wire_p if step == 0 else _apply_ood_wire(cam1_wire, ood_cond, seed, step, 0)
                    cam2_p = _apply_ood_wire(cam2_wire, ood_cond, seed, step, 1)
                    cam1_in = draw_visual_prompt(cam1_p, marker_uv[0], marker_uv[1]) if marker_uv is not None else cam1_p
                    if wrist_marker and p_est is not None:
                        raw_fmt = raw if step == 0 else env._format_raw_obs(raw)
                        cur_eef_z = float(raw_fmt["robot_state"]["eef"]["pos"][2])
                        cam2_p, _ = draw_wrist_prompt_if_visible(cam2_p, sim, p_est, cur_eef_z, has_descended, size=SIZE)
                    if save_filmstrip and next_film_idx < len(film_targets) and step >= film_targets[next_film_idx]:
                        snap = cam1_in.copy()
                        cv2.putText(snap, f"t={step}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
                        film_frames.append(snap)
                        next_film_idx += 1
                    chunk = backend.predict(obs, cam1_override=cam1_in, cam2_override=cam2_p, task_override=task_override)
                    if chunk.shape != (50, 7) or not np.isfinite(chunk).all():
                        raise ValueError(f"Bad chunk: {chunk.shape}")
                    calls += 1
                action = chunk[chunk_step % horizon]
                chunk_step += 1
                need_frame = chunk_step % horizon == 0
            for sensor, original, cached in cameras:
                sensor._sensor = original if need_frame else cached
            raw, _, done, _ = env._env.step(action)

            # Update 3D diagnostics + zero-GT proprioceptive tracking.
            fmt_diag = env._format_raw_obs(raw)
            eef_pos = np.asarray(fmt_diag["robot_state"]["eef"]["pos"], dtype=np.float64)
            qpos = np.asarray(fmt_diag["robot_state"]["gripper"]["qpos"], dtype=np.float64)
            finger_gap = float(abs(qpos[0] - qpos[1])) if len(qpos) >= 2 else float(abs(qpos[0]))
            if eef_pos[2] < 0.145:
                has_descended = True
            if not retry_active:
                if eef_pos[2] < low_z_seen:
                    low_z_seen = float(eef_pos[2])
                if float(action[6]) > 0.3:
                    close_cmd_streak += 1
                else:
                    close_cmd_streak = 0
                eef_hist.append(eef_pos.copy())
            tgt_pos = sim.data.body_xpos[obj_bids[target_obj]]
            d_tgt = float(np.linalg.norm(eef_pos[:2] - tgt_pos[:2]))
            if d_tgt < min_eef_to_target_xy:
                min_eef_to_target_xy = d_tgt
            if goal in obj_bids:
                d_can = float(np.linalg.norm(eef_pos[:2] - sim.data.body_xpos[obj_bids[goal]][:2]))
                if d_can < min_eef_to_canonical_xy:
                    min_eef_to_canonical_xy = d_can
            if float(eef_pos[2]) < min_eef_z:
                min_eef_z = float(eef_pos[2])
                best_obj = None
                best_d = float("inf")
                for oname, obid in obj_bids.items():
                    od = float(np.linalg.norm(eef_pos[:2] - sim.data.body_xpos[obid][:2]))
                    if od < best_d:
                        best_d = od
                        best_obj = oname
                closest_obj_at_lowest_z = best_obj
                closest_dist_at_lowest_z = best_d
            for oname, obid in obj_bids.items():
                lift = float(sim.data.body_xpos[obid][2]) - init_z[oname]
                if oname == target_obj:
                    if lift > max_target_lift:
                        max_target_lift = lift
                elif lift > max_other_lift:
                    max_other_lift = lift
                    max_other_lift_obj = oname

            canonical_success = bool(env._env.check_success())
            success = (
                canonical_success
                if target_obj == goal
                else bool(native._eval_predicate([relation, target_obj, destination]))
            )
            if success or done:
                break

            # Method 2: conservative zero-GT proprioceptive empty-grasp / true low-Z stall auto-retry.
            # Never interrupt a normal slow grasp (close takes ~15-25 steps around t=70-125).
            if (
                retry_max > 0
                and not retry_active
                and retries_used < retry_max
                and step >= 135
                and step < contract["horizon"] - 70
                and (step - last_retry_step) >= 60
            ):
                trig = None
                if (
                    low_z_seen < 0.145
                    and close_cmd_streak >= 10
                    and eef_pos[2] > low_z_seen + 0.055
                    and finger_gap < 0.006
                ):
                    trig = "empty_grasp_lift"
                elif eef_pos[2] < 0.165 and len(eef_hist) >= 65 and finger_gap < 0.015:
                    arr = np.asarray(eef_hist, dtype=np.float64)
                    xy_span = float(np.max(np.ptp(arr[:, :2], axis=0)))
                    z_span = float(np.ptp(arr[:, 2]))
                    if xy_span < 0.012 and z_span < 0.012:
                        trig = "low_z_stall"
                elif eef_pos[2] < 0.165 and len(eef_hist) >= 65 and close_cmd_streak == 0:
                    # Frozen hovering just above target without even closing gripper.
                    arr = np.asarray(eef_hist, dtype=np.float64)
                    xy_span = float(np.max(np.ptp(arr[:, :2], axis=0)))
                    z_span = float(np.ptp(arr[:, 2]))
                    if xy_span < 0.012 and z_span < 0.012:
                        trig = "hover_stall"
                if trig is not None:
                    dx, dy = retry_offsets[retries_used % len(retry_offsets)]
                    retry_target = np.array([eef_pos[0] + dx, eef_pos[1] + dy, max(0.25, eef_pos[2] + 0.12)], dtype=np.float64)
                    retry_active = True
                    retry_steps_left = 16
                    low_z_seen = float("inf")
                    close_cmd_streak = 0
                    eef_hist.clear()
                    retries_used += 1
                    retry_triggers.append(f"{trig}@{step}")
                    last_retry_step = step
    finally:
        for sensor, original, _ in cameras:
            sensor._sensor = original

    inside = [
        obj for obj in native.objects_dict
        if obj != "basket_1" and native._eval_predicate([relation, obj, destination])
    ]
    rec = {
        "suite": case["suite"],
        "scene_id": case["scene_id"],
        "task_id": case["task_id"],
        "state": case["state"],
        "seed": seed,
        "target": target_obj,
        "canonical_goal": goal,
        "prompt": case["prompt"],
        "task_fed": task_override,
        "condition": case["condition"],
        "ood": ood_cond,
        "marker_mode": marker_mode,
        "marker_uv_wire": [round(marker_uv[0], 2), round(marker_uv[1], 2)] if marker_uv else None,
        "marker_box_wire": marker_box,
        "frame0_mae": round(frame0_mae, 4),
        "success": success,
        "canonical_success": canonical_success,
        "inside": inside,
        "steps": step + 1,
        "calls": calls,
        "seconds": round(perf_counter() - begin, 3),
        "initial_sha256": initial_sha,
        "min_eef_to_target_xy": round(min_eef_to_target_xy, 4),
        "min_eef_to_canonical_xy": round(min_eef_to_canonical_xy, 4) if np.isfinite(min_eef_to_canonical_xy) else None,
        "min_eef_z": round(min_eef_z, 4),
        "closest_obj_at_lowest_z": closest_obj_at_lowest_z,
        "closest_dist_at_lowest_z": round(closest_dist_at_lowest_z, 4),
        "max_target_lift": round(max_target_lift, 4),
        "max_other_lift_obj": max_other_lift_obj,
        "max_other_lift": round(max_other_lift, 4),
        "wrist_marker": bool(wrist_marker),
        "retries_used": retries_used,
        "retry_triggers": retry_triggers,
    } | grounder_info
    return rec, preview_frame, film_frames


def save_fail_filmstrip(strips: list[tuple[str, list[np.ndarray]]], out_path: Path, n_cols: int = 5) -> None:
    if not strips:
        return
    rows = []
    for label, frames in strips[:10]:
        padded = [cv2.resize(f, (160, 160)) for f in frames[:n_cols]]
        while len(padded) < n_cols:
            padded.append(np.zeros((160, 160, 3), dtype=np.uint8))
        row = np.concatenate(padded, axis=1)
        row = cv2.copyMakeBorder(row, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(row, label[:105], (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 110, 110), 1, cv2.LINE_AA)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def save_audit_grid(tiles: list[tuple[str, bool, np.ndarray]], out_path: Path, cols: int = 6) -> None:
    if not tiles:
        return
    rendered = []
    for label, ok, img in tiles:
        panel = cv2.copyMakeBorder(img, 20, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        color = (80, 255, 80) if ok else (255, 90, 90)
        cv2.putText(panel, label[:34], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
        rendered.append(panel)
    blank = np.zeros_like(rendered[0])
    while len(rendered) % cols != 0:
        rendered.append(blank)
    rows = [np.concatenate(rendered[i:i + cols], axis=1) for i in range(0, len(rendered), cols)]
    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def aggregate_summary(rows: list[dict], backend_stats: dict, marker_mode: str) -> dict:
    def _tally(subset: list[dict]) -> dict:
        ok = sum(1 for r in subset if r["success"])
        n = len(subset)
        return {"ok": ok, "n": n, "pct": round(100.0 * ok / n, 1) if n else None}

    s0 = [r for r in rows if r["suite"] == "S0"]
    s0_stock = [r for r in s0 if r["condition"] == "canonical_stock"]
    s0_swap = [r for r in s0 if r["condition"] != "canonical_stock"]

    s2 = [r for r in rows if r["suite"] == "S2"]
    s2_stock = [r for r in s2 if r["condition"] == "canonical_stock"]
    s2_swap = [r for r in s2 if r["condition"] != "canonical_stock"]

    s2_ff = [r for r in rows if r["suite"] == "S2_FREEFORM"]
    s2_ff_stock = [r for r in s2_ff if "stock" in r["condition"]]
    s2_ff_swap = [r for r in s2_ff if "stock" not in r["condition"]]

    c10 = [r for r in rows if r["suite"] == "CANONICAL_10"]

    ood = [r for r in rows if r["suite"] == "OOD"]
    ood_by_cond = {
        cond: _tally([r for r in ood if r.get("ood") == cond])
        for cond in sorted({r.get("ood", "clean") for r in ood})
    }

    s0_swap_t = _tally(s0_swap)
    s2_swap_t = _tally(s2_swap)
    c10_t = _tally(c10)
    ood_t = _tally(ood)

    gate3_pass = bool(
        marker_mode == "oracle"
        and s0_swap_t["n"] == 10
        and s2_swap_t["n"] == 12
        and s0_swap_t["ok"] >= 7
        and s2_swap_t["ok"] >= 8
    )
    gate4_pass = bool(
        marker_mode == "grounder"
        and s0_swap_t["n"] == 10 and s0_swap_t["ok"] >= 8
        and s2_swap_t["n"] == 12 and s2_swap_t["ok"] >= 9
        and c10_t["n"] == 10 and c10_t["ok"] >= 9
        and ood_t["n"] > 0 and (ood_t["pct"] or 0.0) >= 85.0
    )

    g_rows = [r for r in rows if "grounder_hit_exact" in r]
    grounder_stats = None
    if g_rows:
        g_ok = sum(1 for r in g_rows if r["grounder_hit_exact"])
        g_8 = sum(1 for r in g_rows if r["grounder_hit_8px"])
        grounder_stats = {
            "n": len(g_rows),
            "hit_exact": g_ok,
            "hit_exact_pct": round(100.0 * g_ok / len(g_rows), 1),
            "hit_8px": g_8,
            "hit_8px_pct": round(100.0 * g_8 / len(g_rows), 1),
            "mean_ms": round(float(np.mean([r["grounder_ms"] for r in g_rows])), 1),
        }

    failed = [r for r in rows if not r["success"]]
    failed_swap = [r for r in failed if r["target"] != r.get("canonical_goal")]
    diagnostics = {
        "n_failed": len(failed),
        "fail_approached_target_lt5cm": sum(1 for r in failed if r["min_eef_to_target_xy"] < 0.05),
        "fail_lowest_obj_is_target": sum(1 for r in failed if r["closest_obj_at_lowest_z"] == r["target"]),
        "fail_lifted_target_gt2cm": sum(1 for r in failed if r["max_target_lift"] > 0.02),
        "fail_lowest_obj_is_canonical": sum(
            1 for r in failed_swap if r["closest_obj_at_lowest_z"] == r.get("canonical_goal")
        ),
        "n_failed_swap": len(failed_swap),
    }

    return {
        "marker_mode": marker_mode,
        "fixed_prompt": FIXED_VP_PROMPT if marker_mode in ("oracle", "grounder") else None,
        "metrics": {
            "S0_all": _tally(s0),
            "S0_stock": _tally(s0_stock),
            "S0_swap": s0_swap_t,
            "S2_all": _tally(s2),
            "S2_stock": _tally(s2_stock),
            "S2_swap": s2_swap_t,
            "S2_FREEFORM_all": _tally(s2_ff),
            "S2_FREEFORM_stock": _tally(s2_ff_stock),
            "S2_FREEFORM_swap": _tally(s2_ff_swap),
            "CANONICAL_10": c10_t,
            "OOD_all": ood_t,
            "OOD_by_condition": ood_by_cond,
        },
        "grounder_offline": grounder_stats,
        "diagnostics": diagnostics,
        "gate3_thresholds": {"S0_swap_min": "7/10", "S2_swap_min": "8/12"},
        "gate3_pass": gate3_pass,
        "gate4_thresholds": {"S0_swap_min": "8/10", "S2_swap_min": "9/12", "CANONICAL_10_min": "9/10", "OOD_min_pct": 85.0},
        "gate4_pass": gate4_pass,
        "backend": backend_stats,
        "episodes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--remote-port", type=int, default=0)
    parser.add_argument("--remote-host", default="127.0.0.1")
    parser.add_argument("--ssh-target", default=None)
    parser.add_argument(
        "--backbone-dir",
        type=Path,
        default=Path("artifacts/alt-checkpoints/smolvla-libero-plus/backbone"),
    )
    parser.add_argument("--pack-dir", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    parser.add_argument("--marker-mode", choices=("oracle", "grounder", "none"), default="oracle")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("s0", "s2", "s2_freeform", "canonical10", "ood"),
        default=["s0", "s2", "canonical10"],
    )
    parser.add_argument("--gallery-dir", type=Path, default=Path("artifacts/vp-vla/phase1/gallery_state5"))
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--wrist-marker", action="store_true")
    parser.add_argument("--retry-max", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--save-filmstrip", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    manifest = json.loads((args.pack_dir / "manifest.json").read_text(encoding="utf-8"))
    scenes = manifest["scenes"]
    suite_map = {
        "s0": "S0",
        "s2": "S2",
        "s2_freeform": "S2_FREEFORM",
        "canonical10": "CANONICAL_10",
        "ood": "OOD",
    }
    wanted = {suite_map[s] for s in args.suites}
    all_pack_cases = list(manifest["cases"]) + list(manifest.get("ood_cases", []))
    cases = [c for c in all_pack_cases if c["suite"] in wanted]

    args.output.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output / "episodes.jsonl"
    rows: list[dict] = []
    done_keys: set[tuple[str, str, str, str, str]] = set()
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append(rec)
            done_keys.add((rec["suite"], rec["scene_id"], rec["target"], rec["condition"], rec.get("ood", "clean")))
        print(f"RESUME: loaded {len(rows)} completed episodes from {jsonl_path}", flush=True)
    elif jsonl_path.exists() and not args.resume:
        jsonl_path.unlink()

    grounder = None
    if args.marker_mode == "grounder":
        from scripts.vp_grounder import VisualPromptGrounder
        grounder = VisualPromptGrounder(args.gallery_dir, clip_on_cpu=True)
    if args.remote_port > 0:
        backend = RemotePolicyBackend(args.remote_host, args.remote_port, args.horizon, ssh_target=args.ssh_target)
        backend.start_monitor()
    else:
        if args.model_dir is None:
            raise ValueError("Provide either --model-dir or --remote-port")
        backend = VisualPromptSmolVLABackend(args.model_dir, args.backbone_dir, args.horizon, denoising_steps=args.denoising_steps)
    print("BACKEND:", json.dumps(backend.info), flush=True)

    # Group episodes by (env_task_id, state) to reuse make_env cleanly.
    grouped: dict[tuple[int, int], list[dict]] = {}
    for c in cases:
        smeta = scenes[c["scene_id"]]
        key = (int(smeta["task_id"]), int(smeta["state"]))
        grouped.setdefault(key, []).append(c)

    grid_tiles: list[tuple[str, bool, np.ndarray]] = []
    fail_strips: list[tuple[str, list[np.ndarray]]] = []
    with jsonl_path.open("a", encoding="utf-8") as jsonl_f:
        for (env_tid, state), group_cases in sorted(grouped.items()):
            pending_cases = [
                c for c in group_cases
                if (c["suite"], c["scene_id"], c["target"], c["condition"], c.get("ood", "clean")) not in done_keys
            ]
            if not pending_cases:
                continue
            env, contract = make_env("libero_object", task_id=env_tid, init_state=state)
            try:
                for c in pending_cases:
                    smeta = scenes[c["scene_id"]]
                    # Match Phase 0 capture seed convention: seed = seed_base + state.
                    ep_seed = args.seed_base + int(c["state"])
                    rec, preview, film = run_episode(
                        env,
                        contract,
                        backend,
                        case=c,
                        pack_dir=args.pack_dir,
                        scene_meta=smeta,
                        marker_mode=args.marker_mode,
                        horizon=args.horizon,
                        seed=ep_seed,
                        save_filmstrip=args.save_filmstrip,
                        grounder=grounder,
                        wrist_marker=args.wrist_marker,
                        retry_max=args.retry_max,
                    )
                    rows.append(rec)
                    done_keys.add((rec["suite"], rec["scene_id"], rec["target"], rec["condition"], rec.get("ood", "clean")))
                    jsonl_f.write(json.dumps(rec) + "\n")
                    jsonl_f.flush()
                    if preview is not None and c["suite"] in ("S0", "S2", "S2_FREEFORM"):
                        tag = f"{c['suite'][:3]} s{c['state']} {c['target'].replace('_1', '')} {'OK' if rec['success'] else 'FAIL'}"
                        grid_tiles.append((tag, rec["success"], preview))
                    if args.save_filmstrip and (not rec["success"]) and c["suite"] in ("S0", "S2") and len(fail_strips) < 10:
                        flabel = (
                            f"{rec['suite']} {rec['scene_id']} tgt={rec['target'].replace('_1', '')} "
                            f"low={str(rec['closest_obj_at_lowest_z']).replace('_1', '')} "
                            f"xy={rec['min_eef_to_target_xy']:.3f}m lift={rec['max_target_lift']:.3f}m"
                        )
                        fail_strips.append((flabel, film))
                    g_tag = ""
                    if "grounder_hit_exact" in rec:
                        g_tag = f" g_hit={rec['grounder_hit_exact']}({rec['routed_sku']})"
                    r_tag = f" ret={rec['retries_used']}" if args.retry_max > 0 else ""
                    print(
                        f"[{rec['suite']}] {rec['scene_id']} ood={rec['ood']} tgt={rec['target']} cond={rec['condition']} "
                        f"ok={rec['success']}{g_tag}{r_tag} inside={rec['inside']} steps={rec['steps']} mae={rec['frame0_mae']} "
                        f"tgt_xy={rec['min_eef_to_target_xy']:.3f} low={rec['closest_obj_at_lowest_z']} "
                        f"lift={rec['max_target_lift']:.3f} ({rec['seconds']}s)",
                        flush=True,
                    )
            finally:
                env.close()

    lats = backend.chunk_latencies_ms
    if isinstance(backend, RemotePolicyBackend):
        ep_res = backend.stop_monitor()
        sinf = backend.server_inf_ms
        misses = sum(1 for x in sinf if x > backend.budget_ms)
        backend_stats = {
            "info": backend.info,
            "n_chunks": len(lats),
            "rtt_mean_ms": round(float(np.mean(lats)), 2) if lats else None,
            "rtt_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
            "server_inf_mean_ms": round(float(np.mean(sinf)), 2) if sinf else None,
            "server_inf_p95_ms": round(float(np.percentile(sinf, 95)), 2) if sinf else None,
            "server_inf_max_ms": round(float(np.max(sinf)), 2) if sinf else None,
            "budget_20hz_ms": backend.budget_ms,
            "deadline_miss_20hz": misses,
            "deadline_miss_20hz_pct": round(100.0 * misses / len(sinf), 2) if sinf else None,
            "server_energy": ep_res.get("board_energy_estimate") if ep_res else None,
            "server_peak_rss_bytes": ep_res.get("process_peak_rss_bytes") if ep_res else None,
        }
        backend.close()
    else:
        backend_stats = {
            "info": backend.info,
            "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            "n_chunks": len(lats),
            "mean_chunk_ms": round(float(np.mean(lats)), 2) if lats else None,
            "p95_chunk_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
        }
    summary = aggregate_summary(rows, backend_stats, args.marker_mode)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_audit_grid(grid_tiles, args.output / "eval_oracle_grid.png", cols=6)
    if args.save_filmstrip and fail_strips:
        save_fail_filmstrip(fail_strips, args.output / "fail_filmstrip.png")
    print("EVAL_SUMMARY:", json.dumps({
        "marker_mode": summary["marker_mode"],
        "metrics": summary["metrics"],
        "grounder_offline": summary["grounder_offline"],
        "diagnostics": summary["diagnostics"],
        "gate3_pass": summary["gate3_pass"],
        "gate4_pass": summary["gate4_pass"],
        "backend_stats_excerpt": {k: v for k, v in backend_stats.items() if k != "info"},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
