"""Paired closed-loop LIBERO evaluation for alternative lightweight VLA checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import CAMERAS, HORIZON, PADDED_ACTION_DIM, SIZE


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


class SmolVLALiberoPlusBackend:
    """Backend wrapper for lerobot/smolvla_libero_plus (450M, 16-layer, empty_cameras=2)."""

    def __init__(self, assets_dir: Path, horizon: int, upright: bool = False):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        model_dir = assets_dir / "model"
        backbone_dir = assets_dir / "backbone"
        self.upright = upright
        self.chunk_latencies_ms: list[float] = []

        config = PreTrainedConfig.from_pretrained(model_dir, local_files_only=True)
        config.n_action_steps = horizon
        config.vlm_model_name = str(backbone_dir.resolve())
        config.load_vlm_weights = False
        config.device = "cuda"

        torch.cuda.reset_peak_memory_stats()
        self.policy = SmolVLAPolicy.from_pretrained(
            model_dir, config=config, local_files_only=True, strict=True
        ).eval()
        self.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)

        # Point tokenizer to local backbone directory; preserve rename_map (front->camera1, wrist->camera2).
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=str(model_dir),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": config.vlm_model_name}},
        )
        self.info = {
            "model": "lerobot/smolvla_libero_plus",
            "revision": "bb424c8a430f",
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "denoising_steps": config.num_steps,
            "num_vlm_layers": config.num_vlm_layers,
            "expert_width_multiplier": config.expert_width_multiplier,
            "empty_cameras": config.empty_cameras,
            "upright": upright,
            "param_count": sum(p.numel() for p in self.policy.parameters()),
            "parameter_dtypes": sorted({str(p.dtype) for p in self.policy.parameters()}),
        }

    @torch.inference_mode()
    def predict(self, observation):
        batch = {"task": observation.task, "observation.state": torch.tensor(observation.state)}
        dest_keys = ("observation.images.front", "observation.images.wrist")
        for key, rgb in zip(dest_keys, observation.images, strict=True):
            image = torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
            if self.upright:
                image = torch.flip(image, dims=(0, 1))
            batch[key] = image.permute(2, 0, 1).contiguous().float().div_(255)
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


def cached_sensor(original, frame):
    def reuse(_):
        return frame

    reuse.__modality__ = original.__modality__
    return reuse


def run_custom_episode(env, contract, backend, prompt, target_obj, condition_tag, state, seed, horizon, stream):
    env.init_state_id = state
    raw, _ = env.reset(seed=seed)
    native = env._env.env
    relation, goal, destination = native.parsed_problem["goal_state"][0]
    if target_obj not in native.objects_dict:
        raise ValueError(f"{target_obj} missing from scene")
    first = adapt_observation(raw, prompt, seed, 0)
    initial = sha256(first.encode()).hexdigest()
    cameras = []
    if horizon > 1:
        for name in env.camera_name:
            sensor = native._observables[name]
            camera = sensor._sensor
            cameras.append((sensor, camera, cached_sensor(camera, raw["pixels"][env.camera_name_mapping[name]])))
    begin = perf_counter()
    calls = 0
    success = False
    canonical_success = False
    try:
        for step in range(contract["horizon"]):
            if step % horizon == 0:
                obs = first if step == 0 else adapt_observation(env._format_raw_obs(raw), prompt, seed, step)
                chunk = np.asarray(backend.predict(obs), dtype=np.float32)
                if chunk.shape != (50, 7) or not np.isfinite(chunk).all():
                    raise ValueError(f"Bad action chunk: shape={chunk.shape}")
                calls += 1
            action = chunk[step % horizon]
            need_frame = (step + 1) % horizon == 0
            for sensor, original, cached in cameras:
                sensor._sensor = original if need_frame else cached
            raw, _, done, _ = env._env.step(action)
            canonical_success = bool(env._env.check_success())
            success = canonical_success if target_obj == goal else bool(native._eval_predicate([relation, target_obj, destination]))
            stream.write(
                json.dumps({"step": step + 1, "action": action.tolist(), "success": success, "canonical_success": canonical_success})
                + "\n"
            )
            if success or done:
                break
    finally:
        for sensor, original, _ in cameras:
            sensor._sensor = original
    inside = [obj for obj in native.objects_dict if obj != "basket_1" and native._eval_predicate([relation, obj, destination])]
    return {
        "prompt": prompt,
        "condition": condition_tag,
        "target": target_obj,
        "state": state,
        "seed": seed,
        "horizon": horizon,
        "scene_task": env.task_id,
        "steps": step + 1,
        "calls": calls,
        "success": success,
        "canonical_success": canonical_success,
        "inside": inside,
        "seconds": perf_counter() - begin,
        "initial_sha256": initial,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/alt-checkpoints/smolvla-libero-plus"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--suite", choices=("smoke", "scene2", "scene0", "freeform", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upright", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    eval_mod = runpy.run_path("artifacts/libero-audit/evaluate.py")
    backend = SmolVLALiberoPlusBackend(args.assets, args.horizon, upright=args.upright)
    args.output.mkdir(parents=True, exist_ok=True)
    print("BACKEND:", json.dumps(backend.info), flush=True)

    if args.suite == "smoke":
        env, contract = make_env("libero_object", task_id=0, init_state=0)
        try:
            settings = SimpleNamespace(seed=args.seed, scene_task=0, horizon=args.horizon, render_on_query=True, arm=args.label)
            with (args.output / "smoke-task00-state00-actions.jsonl").open("w", encoding="utf-8") as stream:
                row = eval_mod["episode"](env, contract, backend, settings, 0, 0, stream)
            print("SMOKE:", json.dumps({k: row[k] for k in ("task", "target", "state", "success", "steps", "inside", "seconds")}), flush=True)
        finally:
            env.close()
        return

    if args.suite in ("scene2", "all"):
        s2_dir = args.output / "scene2"
        s2_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in (0, 2, 4):
            env, contract = make_env("libero_object", task_id=2, init_state=state)
            try:
                for p_idx, (target_obj, prompt, tag) in enumerate(SCENE2_PROMPTS):
                    name = f"p{p_idx:02d}-state{state:02d}"
                    dest = s2_dir / f"{name}.json"
                    if dest.exists():
                        rows.append(json.loads(dest.read_text(encoding="utf-8")))
                        continue
                    with (s2_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                        row = run_custom_episode(
                            env, contract, backend, prompt, target_obj, tag, state, args.seed + state, args.horizon, stream
                        )
                    row["label"] = args.label
                    row["prompt_idx"] = p_idx
                    dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                    rows.append(row)
                    print("S2:", json.dumps({k: row[k] for k in ("prompt_idx", "condition", "target", "state", "success", "canonical_success", "steps", "inside", "seconds")}), flush=True)
            finally:
                env.close()
        (s2_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if args.suite in ("scene0", "all"):
        s0_dir = args.output / "scene0"
        s0_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in (0, 2):
            env, contract = make_env("libero_object", task_id=0, init_state=state)
            try:
                for task in (0, 1, 2, 5, 6, 7):
                    name = f"task{task:02d}-state{state:02d}"
                    dest = s0_dir / f"{name}.json"
                    if dest.exists():
                        rows.append(json.loads(dest.read_text(encoding="utf-8")))
                        continue
                    settings = SimpleNamespace(seed=args.seed, scene_task=0, horizon=args.horizon, render_on_query=True, arm=args.label)
                    with (s0_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                        row = eval_mod["episode"](env, contract, backend, settings, state, task, stream)
                    dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                    rows.append(row)
                    print("S0:", json.dumps({k: row[k] for k in ("task", "target", "state", "success", "canonical_success", "steps", "inside", "seconds")}), flush=True)
            finally:
                env.close()
        (s0_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if args.suite in ("freeform", "all"):
        ff_dir = args.output / "scene2_freeform"
        ff_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in (0, 2, 4):
            env, contract = make_env("libero_object", task_id=2, init_state=state)
            try:
                for p_idx, (target_obj, prompt, tag) in enumerate(SCENE2_FREEFORM_PROMPTS):
                    name = f"ff{p_idx:02d}-state{state:02d}"
                    dest = ff_dir / f"{name}.json"
                    if dest.exists():
                        rows.append(json.loads(dest.read_text(encoding="utf-8")))
                        continue
                    with (ff_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                        row = run_custom_episode(
                            env, contract, backend, prompt, target_obj, tag, state, args.seed + state, args.horizon, stream
                        )
                    row["label"] = args.label
                    row["prompt_idx"] = p_idx
                    dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                    rows.append(row)
                    print("FF:", json.dumps({k: row[k] for k in ("prompt_idx", "condition", "target", "state", "success", "canonical_success", "steps", "inside", "seconds")}), flush=True)
            finally:
                env.close()
        (ff_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    lats = backend.chunk_latencies_ms
    stats = {
        "label": args.label,
        "info": backend.info,
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        "n_chunks": len(lats),
        "mean_chunk_ms": round(float(np.mean(lats)), 2) if lats else None,
        "p95_chunk_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
    }
    (args.output / "backend.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("STATS:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
