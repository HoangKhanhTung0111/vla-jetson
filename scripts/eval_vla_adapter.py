"""Paired closed-loop LIBERO evaluation for VLA-Adapter/LIBERO-Object-Pro (0.5B)."""

import argparse
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from vla_jetson.libero_wire import Observation, SIZE, initial_noise


SCENE2_PROMPTS = [
    ("salad_dressing_1", "pick up the salad dressing and place it in the basket", "canonical_stock"),
    ("tomato_sauce_1", "Pick the tomato sauce and place it in the basket", "langgap_ext"),
    ("tomato_sauce_1", "pick up the tomato sauce and place it in the basket", "canonical_wording_swap"),
    ("milk_1", "Pick the milk and place it in the basket", "langgap_ext"),
    ("milk_1", "pick up the milk and place it in the basket", "canonical_wording_swap"),
]

SCENE2_FREEFORM_PROMPTS = [
    ("salad_dressing_1", "bring the salad dressing to the basket", "unseen_freeform_stock"),
    ("tomato_sauce_1", "fetch the tomato sauce and set it inside the basket", "unseen_freeform_swap"),
    ("milk_1", "bring the milk to the basket", "unseen_freeform_swap"),
]

MAX_STEPS = 280
NUM_WAIT = 10


@dataclass
class AdapterConfig:
    model_family: str = "openvla"
    pretrained_checkpoint: str = ""
    use_l1_regression: bool = True
    use_minivlm: bool = True
    num_diffusion_steps: int = 50
    use_film: bool = False
    num_images_in_input: int = 2
    use_proprio: bool = True
    center_crop: bool = True
    num_open_loop_steps: int = 8
    unnorm_key: str = "libero_object_no_noops"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    save_version: str = "vla-adapter"
    use_pro_version: bool = True
    phase: str = "Inference"


def make_libero_env_direct(suite_obj, task_id: int, state_id: int, seed: int):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = suite_obj.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=SIZE, camera_widths=SIZE)
    env.seed(seed)
    init_states = suite_obj.get_task_init_states(task_id)
    env.reset()
    obs_raw = env.set_init_state(init_states[state_id])
    for _ in range(NUM_WAIT):
        obs_raw, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    return env, obs_raw


def compute_wire_sha256(obs_raw, quat2axisangle, prompt: str, seed: int) -> str:
    img_agent = obs_raw["agentview_image"][::-1, ::-1].tobytes()
    img_wrist = obs_raw["robot0_eye_in_hand_image"][::-1, ::-1].tobytes()
    state = np.concatenate(
        (
            obs_raw["robot0_eef_pos"],
            quat2axisangle(obs_raw["robot0_eef_quat"]),
            obs_raw["robot0_gripper_qpos"],
        )
    ).astype(np.float32).tolist()
    wire_obs = Observation(0, prompt, tuple(state), (img_agent, img_wrist), initial_noise(seed, 0))
    return sha256(wire_obs.encode()).hexdigest()


def run_episode_va(
    suite_obj,
    scene_task_id: int,
    state: int,
    seed: int,
    model,
    processor,
    action_head,
    proprio_projector,
    cfg: AdapterConfig,
    resize_size: int,
    va_helpers: dict,
    prompt: str,
    target_obj: str,
    condition_tag: str,
    stream,
    task_id_meta=None,
    latencies_ms=None,
):
    env, obs_raw = make_libero_env_direct(suite_obj, scene_task_id, state, seed)
    try:
        native = env.env
        relation, goal, destination = native.parsed_problem["goal_state"][0]
        if target_obj not in native.objects_dict:
            raise ValueError(f"{target_obj} missing from scene")
        initial = compute_wire_sha256(obs_raw, va_helpers["quat2axisangle"], prompt, seed)

        action_queue: deque = deque(maxlen=cfg.num_open_loop_steps)
        begin = perf_counter()
        calls = 0
        success = False
        canonical_success = False

        for step in range(MAX_STEPS):
            if len(action_queue) == 0:
                img = va_helpers["get_libero_image"](obs_raw)
                wrist_img = va_helpers["get_libero_wrist_image"](obs_raw)
                img_resized = va_helpers["resize_image_for_policy"](img, resize_size)
                wrist_resized = va_helpers["resize_image_for_policy"](wrist_img, resize_size)
                va_obs = {
                    "full_image": img_resized,
                    "wrist_image": wrist_resized,
                    "state": np.concatenate(
                        (
                            obs_raw["robot0_eef_pos"],
                            va_helpers["quat2axisangle"](obs_raw["robot0_eef_quat"]),
                            obs_raw["robot0_gripper_qpos"],
                        )
                    ),
                }
                torch.cuda.synchronize()
                t0 = perf_counter()
                actions = va_helpers["get_action"](
                    cfg,
                    model,
                    va_obs,
                    prompt,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=None,
                    use_film=cfg.use_film,
                    use_minivlm=cfg.use_minivlm,
                )
                torch.cuda.synchronize()
                if latencies_ms is not None:
                    latencies_ms.append((perf_counter() - t0) * 1000.0)
                action_queue.extend(actions)
                calls += 1

            action = np.asarray(action_queue.popleft(), dtype=np.float32)
            action = va_helpers["normalize_gripper_action"](action, binarize=True)
            action = va_helpers["invert_gripper_action"](action)
            obs_raw, _, done, _ = env.step(action.tolist())
            canonical_success = bool(env.check_success())
            success = canonical_success if target_obj == goal else bool(native._eval_predicate([relation, target_obj, destination]))
            stream.write(
                json.dumps({"step": step + 1, "action": action.tolist(), "success": success, "canonical_success": canonical_success})
                + "\n"
            )
            if success or done:
                break

        inside = [obj for obj in native.objects_dict if obj != "basket_1" and native._eval_predicate([relation, obj, destination])]
        row = {
            "prompt": prompt,
            "condition": condition_tag,
            "target": target_obj,
            "state": state,
            "seed": seed,
            "horizon": cfg.num_open_loop_steps,
            "scene_task": scene_task_id,
            "steps": step + 1,
            "calls": calls,
            "success": success,
            "canonical_success": canonical_success,
            "inside": inside,
            "seconds": perf_counter() - begin,
            "initial_sha256": initial,
        }
        if task_id_meta is not None:
            row["task"] = task_id_meta
        return row
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("artifacts/alt-checkpoints/VLA-Adapter-src"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/alt-checkpoints/vla-adapter-object-pro"))
    parser.add_argument("--label", default="vla-adapter-object-pro")
    parser.add_argument("--suite", choices=("smoke", "scene2", "scene0", "freeform", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sys.path.insert(0, str(args.src.resolve()))
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle
    from experiments.robot.openvla_utils import (
        get_action_head,
        get_processor,
        get_proprio_projector,
        resize_image_for_policy,
    )
    from experiments.robot.robot_utils import (
        get_action,
        get_image_resize_size,
        get_model,
        invert_gripper_action,
        normalize_gripper_action,
    )

    va_helpers = {
        "get_libero_image": get_libero_image,
        "get_libero_wrist_image": get_libero_wrist_image,
        "quat2axisangle": quat2axisangle,
        "resize_image_for_policy": resize_image_for_policy,
        "get_action": get_action,
        "normalize_gripper_action": normalize_gripper_action,
        "invert_gripper_action": invert_gripper_action,
    }

    ckpt_str = str(args.checkpoint.resolve())
    cfg = AdapterConfig(pretrained_checkpoint=ckpt_str)
    torch.cuda.reset_peak_memory_stats()
    model = get_model(cfg)
    model.set_version(cfg.save_version)
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8)
    action_head = get_action_head(cfg, model.llm_dim)
    processor = get_processor(cfg)

    if "libero_object" in model.norm_stats:
        cfg.unnorm_key = "libero_object"
    elif "libero_object_no_noops" in model.norm_stats:
        cfg.unnorm_key = "libero_object_no_noops"
    else:
        raise KeyError(f"libero_object unnorm_key missing from norm_stats: {list(model.norm_stats.keys())[:10]}")

    resize_size = get_image_resize_size(cfg)
    total_params = (
        sum(p.numel() for p in model.parameters())
        + sum(p.numel() for p in action_head.parameters())
        + sum(p.numel() for p in proprio_projector.parameters())
    )
    info = {
        "model": "VLA-Adapter/LIBERO-Object-Pro",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "unnorm_key": cfg.unnorm_key,
        "horizon": cfg.num_open_loop_steps,
        "resize_size": resize_size,
        "total_params": total_params,
    }
    print("BACKEND:", json.dumps(info), flush=True)

    suite_obj = benchmark.get_benchmark_dict()["libero_object"]()
    args.output.mkdir(parents=True, exist_ok=True)
    latencies_ms: list[float] = []

    if args.suite == "smoke":
        for sc, prompt, tgt, tag in (
            (0, "pick up the alphabet soup and place it in the basket", "alphabet_soup_1", "s0_stock"),
            (2, "pick up the salad dressing and place it in the basket", "salad_dressing_1", "s2_stock"),
        ):
            with (args.output / f"smoke-{tag}-actions.jsonl").open("w", encoding="utf-8") as stream:
                row = run_episode_va(
                    suite_obj, sc, 0, args.seed, model, processor, action_head, proprio_projector,
                    cfg, resize_size, va_helpers, prompt, tgt, tag, stream, latencies_ms=latencies_ms,
                )
            print("SMOKE:", json.dumps({k: row[k] for k in ("condition", "target", "success", "steps", "inside", "seconds", "initial_sha256")}), flush=True)
        stats = {
            "info": info,
            "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            "n_chunks": len(latencies_ms),
            "mean_chunk_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        }
        print("STATS:", json.dumps(stats), flush=True)
        return

    if args.suite in ("scene2", "all"):
        s2_dir = args.output / "scene2"
        s2_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in (0, 2, 4):
            for p_idx, (target_obj, prompt, tag) in enumerate(SCENE2_PROMPTS):
                name = f"p{p_idx:02d}-state{state:02d}"
                dest = s2_dir / f"{name}.json"
                if dest.exists():
                    rows.append(json.loads(dest.read_text(encoding="utf-8")))
                    continue
                with (s2_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                    row = run_episode_va(
                        suite_obj, 2, state, args.seed + state, model, processor, action_head, proprio_projector,
                        cfg, resize_size, va_helpers, prompt, target_obj, tag, stream, latencies_ms=latencies_ms,
                    )
                row["label"] = args.label
                row["prompt_idx"] = p_idx
                dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                rows.append(row)
                print("S2:", json.dumps({k: row[k] for k in ("prompt_idx", "condition", "target", "state", "success", "canonical_success", "steps", "inside", "seconds")}), flush=True)
        (s2_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if args.suite in ("scene0", "all"):
        s0_dir = args.output / "scene0"
        s0_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in (0, 2):
            for task in (0, 1, 2, 5, 6, 7):
                prompt = suite_obj.get_task(task).language
                target_obj = prompt.removeprefix("pick up the ").removesuffix(" and place it in the basket").replace(" ", "_") + "_1"
                name = f"task{task:02d}-state{state:02d}"
                dest = s0_dir / f"{name}.json"
                if dest.exists():
                    rows.append(json.loads(dest.read_text(encoding="utf-8")))
                    continue
                with (s0_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                    row = run_episode_va(
                        suite_obj, 0, state, args.seed + state, model, processor, action_head, proprio_projector,
                        cfg, resize_size, va_helpers, prompt, target_obj, f"task{task:02d}", stream,
                        task_id_meta=task, latencies_ms=latencies_ms,
                    )
                dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                rows.append(row)
                print("S0:", json.dumps({k: row[k] for k in ("task", "target", "state", "success", "canonical_success", "steps", "inside", "seconds")}), flush=True)
        (s0_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if args.suite in ("freeform", "all"):
        ff_dir = args.output / "scene2_freeform"
        ff_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in (0, 2, 4):
            for p_idx, (target_obj, prompt, tag) in enumerate(SCENE2_FREEFORM_PROMPTS):
                name = f"ff{p_idx:02d}-state{state:02d}"
                dest = ff_dir / f"{name}.json"
                if dest.exists():
                    rows.append(json.loads(dest.read_text(encoding="utf-8")))
                    continue
                with (ff_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                    row = run_episode_va(
                        suite_obj, 2, state, args.seed + state, model, processor, action_head, proprio_projector,
                        cfg, resize_size, va_helpers, prompt, target_obj, tag, stream, latencies_ms=latencies_ms,
                    )
                row["label"] = args.label
                row["prompt_idx"] = p_idx
                dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                rows.append(row)
                print("FF:", json.dumps({k: row[k] for k in ("prompt_idx", "condition", "target", "state", "success", "canonical_success", "steps", "inside", "seconds")}), flush=True)
        (ff_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    stats = {
        "label": args.label,
        "info": info,
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        "n_chunks": len(latencies_ms),
        "mean_chunk_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "p95_chunk_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
    }
    (args.output / "backend.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("STATS:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
