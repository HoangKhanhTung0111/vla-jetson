"""Paired closed-loop LIBERO evaluation for SmolVLA base vs merged LangGap LoRA."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open
import torch

from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import HORIZON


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


def merge_peft_lora_inplace(policy, adapter_dir: Path) -> dict:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("fan_in_fan_out"):
        raise ValueError(f"Unsupported LoRA config: {cfg}")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])

    pairs = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as f:
        for key in sorted(f.keys()):
            if key.endswith(".lora_A.weight"):
                prefix, side = key[: -len(".lora_A.weight")], "A"
            elif key.endswith(".lora_B.weight"):
                prefix, side = key[: -len(".lora_B.weight")], "B"
            else:
                raise ValueError(f"Unexpected adapter key: {key}")
            pairs.setdefault(prefix, {})[side] = f.get_tensor(key)

    params = dict(policy.named_parameters())
    merged = 0
    param_count = 0
    max_delta = 0.0
    with torch.no_grad():
        for prefix, ab in pairs.items():
            if set(ab.keys()) != {"A", "B"}:
                raise ValueError(f"Incomplete LoRA pair for {prefix}")
            # PEFT prefixes keys with "base_model.model."
            base_name = prefix.removeprefix("base_model.model.") + ".weight"
            if base_name not in params:
                raise KeyError(f"Base parameter not found for LoRA target: {base_name}")
            p = params[base_name]
            a = ab["A"].to(device=p.device, dtype=torch.float32)
            b = ab["B"].to(device=p.device, dtype=torch.float32)
            delta = scale * (b @ a)
            if p.shape != delta.shape or not torch.isfinite(delta).all():
                raise ValueError(f"Shape or finiteness error merging {base_name}: {p.shape} vs {delta.shape}")
            p.copy_((p.float() + delta).to(dtype=p.dtype))
            max_delta = max(max_delta, float(delta.abs().max().item()))
            param_count += int(ab["A"].numel() + ab["B"].numel())
            merged += 1

    # Verify saved adapter normalizer stats match frozen base SmolVLA stats.
    stat_diffs = {}
    pre_cands = sorted(adapter_dir.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    post_cands = sorted(adapter_dir.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    base_pre = Path("artifacts/phase5/assets/model/policy_preprocessor_step_5_normalizer_processor.safetensors")
    base_post = Path("artifacts/phase5/assets/model/policy_postprocessor_step_1_unnormalizer_processor.safetensors")
    if pre_cands and base_pre.exists():
        with safe_open(str(pre_cands[0]), framework="pt") as fa, safe_open(str(base_pre), framework="pt") as fb:
            for k in ("observation.state.mean", "observation.state.std"):
                if k in fa.keys() and k in fb.keys():
                    stat_diffs[k] = float((fa.get_tensor(k).float() - fb.get_tensor(k).float()).abs().max().item())
    if post_cands and base_post.exists():
        with safe_open(str(post_cands[0]), framework="pt") as fa, safe_open(str(base_post), framework="pt") as fb:
            for k in ("action.mean", "action.std"):
                if k in fa.keys() and k in fb.keys():
                    stat_diffs[k] = float((fa.get_tensor(k).float() - fb.get_tensor(k).float()).abs().max().item())
    if any(v > 1e-4 for v in stat_diffs.values()):
        raise RuntimeError(f"Adapter normalizer drifted from frozen base: {stat_diffs}")
    return {
        "adapter_dir": str(adapter_dir),
        "rank": int(cfg["r"]),
        "lora_alpha": float(cfg["lora_alpha"]),
        "scale": scale,
        "merged_layers": merged,
        "adapter_param_count": param_count,
        "max_delta_abs": max_delta,
        "normalizer_max_abs_diff": stat_diffs,
    }


def load_full_checkpoint_inplace(policy, ckpt_dir: Path) -> dict:
    weights_file = ckpt_dir / "model.safetensors"
    if not weights_file.exists():
        raise FileNotFoundError(f"Full checkpoint weights not found: {weights_file}")

    params = dict(policy.named_parameters())
    total_params = 0
    changed_params = 0
    max_delta = 0.0
    delta_by_group = {
        "vision_model": 0.0,
        "vlm_text_and_connector": 0.0,
        "lm_expert": 0.0,
        "other_heads": 0.0,
    }

    def _classify_key(key: str) -> str:
        if "vision_model" in key:
            return "vision_model"
        if "lm_expert" in key:
            return "lm_expert"
        if "vlm.model.text_model" in key or "vlm.model.connector" in key or "vlm.lm_head" in key:
            return "vlm_text_and_connector"
        return "other_heads"

    with safe_open(str(weights_file), framework="pt") as f:
        ckpt_keys = set(f.keys())
        param_keys = set(params.keys())
        missing = sorted(param_keys - ckpt_keys)
        unexpected = sorted(ckpt_keys - param_keys)
        if missing or unexpected:
            raise KeyError(
                f"Parameter key mismatch loading {weights_file}: "
                f"missing={missing[:5]} (n={len(missing)}), unexpected={unexpected[:5]} (n={len(unexpected)})"
            )
        with torch.no_grad():
            for key in sorted(param_keys):
                p = params[key]
                t = f.get_tensor(key)
                if p.shape != t.shape:
                    raise ValueError(f"Shape mismatch for {key}: base={p.shape} vs ckpt={t.shape}")
                t_f32 = t.to(device=p.device, dtype=torch.float32)
                if not torch.isfinite(t_f32).all().item():
                    raise ValueError(f"Non-finite values in checkpoint tensor: {key}")
                diff = float((t_f32 - p.float()).abs().max().item())
                grp = _classify_key(key)
                if diff > delta_by_group[grp]:
                    delta_by_group[grp] = diff
                if diff > max_delta:
                    max_delta = diff
                if diff > 0.0:
                    changed_params += int(t.numel())
                total_params += int(t.numel())
                p.copy_(t.to(device=p.device, dtype=p.dtype))

    # Verify saved checkpoint normalizer stats match frozen base SmolVLA stats.
    stat_diffs = {}
    pre_cands = sorted(ckpt_dir.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    post_cands = sorted(ckpt_dir.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    base_pre = Path("artifacts/phase5/assets/model/policy_preprocessor_step_5_normalizer_processor.safetensors")
    base_post = Path("artifacts/phase5/assets/model/policy_postprocessor_step_1_unnormalizer_processor.safetensors")
    if pre_cands and base_pre.exists():
        with safe_open(str(pre_cands[0]), framework="pt") as fa, safe_open(str(base_pre), framework="pt") as fb:
            for k in ("observation.state.mean", "observation.state.std"):
                if k in fa.keys() and k in fb.keys():
                    stat_diffs[k] = float((fa.get_tensor(k).float() - fb.get_tensor(k).float()).abs().max().item())
    if post_cands and base_post.exists():
        with safe_open(str(post_cands[0]), framework="pt") as fa, safe_open(str(base_post), framework="pt") as fb:
            for k in ("action.mean", "action.std"):
                if k in fa.keys() and k in fb.keys():
                    stat_diffs[k] = float((fa.get_tensor(k).float() - fb.get_tensor(k).float()).abs().max().item())
    if any(v > 1e-4 for v in stat_diffs.values()):
        raise RuntimeError(f"Checkpoint normalizer drifted from frozen base: {stat_diffs}")
    return {
        "checkpoint_dir": str(ckpt_dir),
        "total_param_count": total_params,
        "changed_param_count": changed_params,
        "max_delta_abs": max_delta,
        "delta_by_group": delta_by_group,
        "normalizer_max_abs_diff": stat_diffs,
    }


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
                    raise ValueError("Bad action chunk")
                calls += 1
            action = chunk[step % horizon]
            need_frame = (step + 1) % horizon == 0
            for sensor, original, cached in cameras:
                sensor._sensor = original if need_frame else cached
            raw, _, done, _ = env._env.step(action)
            canonical_success = bool(env._env.check_success())
            success = canonical_success if target_obj == goal else bool(native._eval_predicate([relation, target_obj, destination]))
            stream.write(json.dumps({"step": step + 1, "action": action.tolist(), "success": success, "canonical_success": canonical_success}) + "\n")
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
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--suite", choices=("scene2", "scene0", "both", "freeform", "all"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.adapter is not None and args.checkpoint is not None:
        parser.error("Provide only one of --adapter or --checkpoint, not both.")

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    eval_mod = runpy.run_path("artifacts/libero-audit/evaluate.py")
    backend = eval_mod["Reference"](args.assets, args.horizon)
    adapter_info = None
    checkpoint_info = None
    if args.adapter is not None:
        adapter_info = merge_peft_lora_inplace(backend.policy, args.adapter)
        print("MERGED_ADAPTER:", json.dumps(adapter_info), flush=True)
    elif args.checkpoint is not None:
        checkpoint_info = load_full_checkpoint_inplace(backend.policy, args.checkpoint)
        print("LOADED_CHECKPOINT:", json.dumps(checkpoint_info), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "backend.json").write_text(
        json.dumps(
            {"label": args.label, "base": backend.info, "adapter": adapter_info, "checkpoint": checkpoint_info},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.suite in ("scene2", "both", "all"):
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

    if args.suite in ("scene0", "both", "all"):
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


if __name__ == "__main__":
    main()
