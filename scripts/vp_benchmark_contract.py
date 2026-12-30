"""Frozen Phase 0 benchmark contract and GT MuJoCo segmentation pack for Visual-Prompted VLA.

Runs in WSL ($HOME/.venvs/vla-phase5/bin/python) with MUJOCO_GL=egl PYOPENGL_PLATFORM=egl.
Reuses SCENE2_PROMPTS, SCENE2_FREEFORM_PROMPTS, and perturb_rgb directly from existing scripts.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.eval_alt_checkpoints import SCENE2_FREEFORM_PROMPTS, SCENE2_PROMPTS
from scripts.eval_ood_robustness import CONDITIONS, perturb_rgb
from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import CAMERAS, SIZE

S0_TASK_IDS = (0, 1, 2, 5, 6, 7)
S0_STATES = (0, 2)
S2_STATES = (0, 2, 4)
CANONICAL_TASK_IDS = tuple(range(10))


def object_geom_ids(sim, root_body_name: str) -> list[int]:
    """Return all geom IDs attached to root_body_name and any descendant bodies."""
    model = sim.model
    root_id = model.body_name2id(root_body_name)
    body_ids = {root_id}
    changed = True
    while changed:
        changed = False
        for bid in range(model.nbody):
            if bid not in body_ids and int(model.body_parentid[bid]) in body_ids:
                body_ids.add(bid)
                changed = True
    return [gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in body_ids]


def render_agentview_and_masks(env, width: int = SIZE, height: int = SIZE) -> dict:
    """Render upright MuJoCo RGB + exact per-object masks and 3D-projected centroids."""
    import mujoco
    from robosuite.utils import camera_utils as CU

    native = env._env.env
    sim = native.sim
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
    renderer = mujoco.Renderer(sim.model._model, height, width)
    try:
        renderer.disable_segmentation_rendering()
        renderer.update_scene(sim.data._data, camera="agentview", scene_option=scene_opt)
        mj_rgb = renderer.render().copy()

        renderer.enable_segmentation_rendering()
        renderer.update_scene(sim.data._data, camera="agentview", scene_option=scene_opt)
        seg = renderer.render().copy()
    finally:
        renderer.close()

    # In mujoco.Renderer segmentation: channel 0 = object ID, channel 1 = mjtObj type (5 = mjOBJ_GEOM).
    geom_seg = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
    cam_mat = CU.get_camera_transform_matrix(sim, "agentview", height, width)

    objects = {}
    masks = {}
    for obj_name, obj in native.objects_dict.items():
        gids = object_geom_ids(sim, obj.root_body)
        mask = np.isin(geom_seg, gids)
        ys, xs = np.nonzero(mask)
        bid = sim.model.body_name2id(obj.root_body)
        world_pos = sim.data.body_xpos[bid]
        proj = CU.project_points_from_world_to_camera(world_pos[None, :], cam_mat, height, width)[0]
        if len(xs) > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            centroid = [float(xs.mean()), float(ys.mean())]
        else:
            bbox = None
            centroid = None
        objects[obj_name] = {
            "geom_ids": gids,
            "pixel_count": int(mask.sum()),
            "bbox_xyxy": bbox,
            "mask_centroid_uv": centroid,
            "proj_3d_uv": [float(proj[1]), float(proj[0])],  # CU returns (row, col)
            "world_pos": [float(v) for v in world_pos],
        }
        masks[obj_name] = mask

    return {"mj_rgb": mj_rgb, "geom_seg": geom_seg, "objects": objects, "masks": masks}


def compute_orientation_alignment(mj_rgb: np.ndarray, native_rgb: np.ndarray, wire_rgb: np.ndarray) -> dict:
    """Compare upright mj_rgb against raw robosuite image flips and LeRobot wire image."""
    candidates = {
        "native_raw": native_rgb,
        "native_vflip": native_rgb[::-1, :],
        "native_hflip": native_rgb[:, ::-1],
        "native_vhflip_wire": native_rgb[::-1, ::-1],
        "mj_hflip_vs_wire": mj_rgb[:, ::-1],
    }
    diffs = {}
    for key, arr in candidates.items():
        ref = wire_rgb if key == "mj_hflip_vs_wire" else mj_rgb
        diffs[key] = round(float(np.mean(np.abs(arr.astype(np.float32) - ref.astype(np.float32)))), 4)
    diffs["mj_vs_wire_direct"] = round(float(np.mean(np.abs(mj_rgb.astype(np.float32) - wire_rgb.astype(np.float32)))), 4)
    return diffs


def build_orientation_grid(scene_records: list[dict], out_path: Path) -> None:
    """Save side-by-side audit grid: upright mj_rgb+masks+dots vs wire_rgb+transformed masks."""
    rows = []
    for rec in scene_records:
        mj = rec["mj_rgb"].copy()
        wire = rec["wire_rgb"].copy()
        palette = [
            (0, 255, 0),
            (255, 80, 80),
            (80, 180, 255),
            (255, 220, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 140, 0),
        ]
        for idx, (name, info) in enumerate(rec["objects"].items()):
            color = palette[idx % len(palette)]
            mask = rec["masks"][name]
            if mask.any():
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(mj, contours, -1, color, 1)
                cx, cy = int(round(info["mask_centroid_uv"][0])), int(round(info["mask_centroid_uv"][1]))
                cv2.circle(mj, (cx, cy), 3, color, -1)
                px, py = int(round(info["proj_3d_uv"][0])), int(round(info["proj_3d_uv"][1]))
                cv2.drawMarker(mj, (px, py), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=6, thickness=1)
                cv2.putText(mj, name.replace("_1", "")[:8], (max(2, cx - 18), max(10, cy - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

                # Wire image is horizontally flipped relative to upright mj_rgb when wire = native[::-1, ::-1].
                wmask = mask[:, ::-1].astype(np.uint8)
                wcont, _ = cv2.findContours(wmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(wire, wcont, -1, color, 1)
                wcx = SIZE - 1 - cx
                cv2.circle(wire, (wcx, cy), 3, color, -1)

        mj_lbl = cv2.copyMakeBorder(mj, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        wire_lbl = cv2.copyMakeBorder(wire, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(mj_lbl, f"{rec['scene_id']} upright (mj_rgb + GT + x=3D)", (4, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(wire_lbl, f"{rec['scene_id']} wire (native[::-1,::-1] + hflip GT)", (4, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate([mj_lbl, wire_lbl], axis=1))

    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def cmd_capture(args: argparse.Namespace) -> None:
    from lerobot.envs.libero import _get_suite

    out = args.output
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    suite = _get_suite("libero_object")
    s0_prompts = {}
    for tid in S0_TASK_IDS:
        env_tmp, _ = make_env("libero_object", tid, 0)
        try:
            native = env_tmp._env.env
            _, goal, _ = native.parsed_problem["goal_state"][0]
            s0_prompts[tid] = (goal, str(suite.get_task(tid).language))
        finally:
            env_tmp.close()

    # Collect unique (task_id, state) scenes to capture once.
    needed_scenes: dict[tuple[int, int], str] = {}
    for s in S0_STATES:
        needed_scenes[(0, s)] = f"t00_s{s:02d}"
    for s in S2_STATES:
        needed_scenes[(2, s)] = f"t02_s{s:02d}"
    for tid in CANONICAL_TASK_IDS:
        needed_scenes.setdefault((tid, 0), f"t{tid:02d}_s00")

    scenes_meta = {}
    audit_records = []
    canonical_goals = {}

    for (tid, state), scene_id in sorted(needed_scenes.items()):
        env, _ = make_env("libero_object", tid, state)
        try:
            raw, _ = env.reset(seed=42 + state)
            native = env._env.env
            _, goal_obj, _ = native.parsed_problem["goal_state"][0]
            prompt = str(env.task_description)
            canonical_goals[(tid, state)] = (goal_obj, prompt)

            obs = adapt_observation(raw, prompt, 42 + state, 0)
            native_rgb = raw["pixels"][CAMERAS[0].rsplit(".", 1)[-1]]
            wire_rgb = np.frombuffer(obs.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)

            rendered = render_agentview_and_masks(env, SIZE, SIZE)
            mj_rgb = rendered["mj_rgb"]
            align = compute_orientation_alignment(mj_rgb, native_rgb, wire_rgb)

            rgb_path = out / "scenes" / f"{scene_id}_upright.png"
            wire_path = out / "scenes" / f"{scene_id}_wire.png"
            mask_path = out / "scenes" / f"{scene_id}_masks.npz"
            cv2.imwrite(str(rgb_path), cv2.cvtColor(mj_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(wire_path), cv2.cvtColor(wire_rgb, cv2.COLOR_RGB2BGR))
            np.savez_compressed(str(mask_path), **rendered["masks"])

            scenes_meta[scene_id] = {
                "scene_id": scene_id,
                "task_id": tid,
                "state": state,
                "canonical_target": goal_obj,
                "canonical_prompt": prompt,
                "upright_png": str(rgb_path.relative_to(out).as_posix()),
                "wire_png": str(wire_path.relative_to(out).as_posix()),
                "masks_npz": str(mask_path.relative_to(out).as_posix()),
                "orientation_mae": align,
                "objects": rendered["objects"],
            }
            if scene_id in ("t00_s00", "t02_s00"):
                audit_records.append({
                    "scene_id": scene_id,
                    "mj_rgb": mj_rgb,
                    "wire_rgb": wire_rgb,
                    "objects": rendered["objects"],
                    "masks": rendered["masks"],
                })
            print(f"CAPTURED {scene_id}: align={align} target={goal_obj} px={rendered['objects'][goal_obj]['pixel_count']}", flush=True)
        finally:
            env.close()

    build_orientation_grid(audit_records, out / "orientation_check.png")

    # Assemble frozen evaluation cases (46 clean/freeform + 45 OOD).
    cases = []
    for s in S0_STATES:
        sid = needed_scenes[(0, s)]
        for tid in S0_TASK_IDS:
            target, prompt = s0_prompts[tid]
            cases.append({
                "suite": "S0",
                "scene_id": sid,
                "task_id": tid,
                "state": s,
                "target": target,
                "prompt": prompt,
                "condition": "canonical_stock" if tid == 0 else "swap",
                "ood": "clean",
            })
    for s in S2_STATES:
        sid = needed_scenes[(2, s)]
        for p_idx, (target, prompt, tag) in enumerate(SCENE2_PROMPTS):
            cases.append({
                "suite": "S2",
                "scene_id": sid,
                "task_id": 2,
                "state": s,
                "prompt_idx": p_idx,
                "target": target,
                "prompt": prompt,
                "condition": tag,
                "ood": "clean",
            })
        for p_idx, (target, prompt, tag) in enumerate(SCENE2_FREEFORM_PROMPTS):
            cases.append({
                "suite": "S2_FREEFORM",
                "scene_id": sid,
                "task_id": 2,
                "state": s,
                "prompt_idx": p_idx,
                "target": target,
                "prompt": prompt,
                "condition": tag,
                "ood": "clean",
            })
    for tid in CANONICAL_TASK_IDS:
        sid = needed_scenes[(tid, 0)]
        target, prompt = canonical_goals[(tid, 0)]
        cases.append({
            "suite": "CANONICAL_10",
            "scene_id": sid,
            "task_id": tid,
            "state": 0,
            "target": target,
            "prompt": prompt,
            "condition": "canonical",
            "ood": "clean",
        })

    ood_cases = []
    for cond in CONDITIONS:
        for tid in S0_TASK_IDS:
            target, prompt = s0_prompts[tid]
            ood_cases.append({
                "suite": "OOD",
                "scene_id": "t00_s00",
                "task_id": tid,
                "state": 0,
                "target": target,
                "prompt": prompt,
                "condition": "ood_s0",
                "ood": cond,
            })
        for target, prompt, tag in (SCENE2_PROMPTS[0], SCENE2_PROMPTS[2], SCENE2_PROMPTS[4]):
            ood_cases.append({
                "suite": "OOD",
                "scene_id": "t02_s00",
                "task_id": 2,
                "state": 0,
                "target": target,
                "prompt": prompt,
                "condition": f"ood_s2_{tag}",
                "ood": cond,
            })

    manifest = {
        "image_size": SIZE,
        "ood_conditions": list(CONDITIONS),
        "scenes": scenes_meta,
        "cases": cases,
        "ood_cases": ood_cases,
        "counts": {
            "scenes": len(scenes_meta),
            "S0": sum(1 for c in cases if c["suite"] == "S0"),
            "S2": sum(1 for c in cases if c["suite"] == "S2"),
            "S2_FREEFORM": sum(1 for c in cases if c["suite"] == "S2_FREEFORM"),
            "CANONICAL_10": sum(1 for c in cases if c["suite"] == "CANONICAL_10"),
            "OOD": len(ood_cases),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("MANIFEST_DONE:", json.dumps(manifest["counts"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture")
    p.add_argument("--output", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    p.set_defaults(func=cmd_capture)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
