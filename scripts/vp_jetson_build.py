"""Standalone Jetson Orin NX TensorRT 10.3 build pipeline for Visual-Prompted SmolVLA.

Does NOT modify Phase 1-9 files or smolvla_plus_* bundles.
Subcommands:
  - make-vp-inputs: draw realistic Visual Prompt rings + FIXED_VP_PROMPT onto Phase 6 inputs
  - build-bundle:   export vision_b2/prefix/expert ONNX, SmoothQuant W8A8 vision, build TRT 10.3,
                    and pack lean_weights.safetensors + lean_manifest.json for libsmolvla_trt.so
"""

import argparse
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from scripts.smolvla_plus_lean import (
    BUNDLE_FORMAT,
    EXPERT_HIDDEN_SIZE,
    HIDDEN_SIZE,
    LANGUAGE_LENGTH,
    MAX_PERIOD,
    MAX_STATE_DIM,
    MIN_PERIOD,
    NORM_EPS,
    PAD_TOKEN,
    PAD_TOKEN_ID,
    RESIZE_HW,
    bundle_storage,
)
from scripts.smolvla_plus_step2 import count_trt_int8, fixed_vision_positions_b2, quantize_deep_model
from scripts.vp_visual_prompt import FIXED_VP_PROMPT, draw_visual_prompt
from vla_jetson.libero_assets import read_inputs
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, PADDED_ACTION_DIM, SIZE, Observation
from vla_jetson.smolvla_assets import sha256 as file_sha256

# Deterministic table-area ring anchors (wire camera1 coords) matching Phase 0/2 LIBERO layouts.
RING_ANCHORS = (
    (118, 160), (147, 118), (158, 142), (189, 152), (113, 125), (190, 121),
    (132, 134), (168, 126), (140, 158), (176, 148), (124, 145), (162, 115),
)


def cmd_make_vp_inputs(args: argparse.Namespace) -> None:
    src_dir = args.inputs.resolve()
    dst_dir = args.output.resolve()
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    entries = json.loads((src_dir / "inputs.json").read_text(encoding="utf-8"))
    new_entries = []
    for idx, entry in enumerate(entries):
        raw_bytes = (src_dir / entry["path"]).read_bytes()
        obs = Observation.decode(raw_bytes)
        u, v = RING_ANCHORS[idx % len(RING_ANCHORS)]
        cam1 = np.frombuffer(obs.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)
        cam1_m = draw_visual_prompt(cam1, u, v)
        if args.wrist_marker:
            cam2 = np.frombuffer(obs.images[1], dtype=np.uint8).reshape(SIZE, SIZE, 3)
            # Calibrate SmoothQuant W8A8 on dual-camera magenta/green rings across both batch=2 views.
            u2, v2 = (96 + (idx * 17) % 64, 108 + (idx * 13) % 52)
            cam2_out = draw_visual_prompt(cam2, u2, v2, ring_radius=12, ring_thickness=2, dot_radius=3).tobytes()
        else:
            cam2_out = obs.images[1]
        vp_obs = Observation(obs.step, FIXED_VP_PROMPT, obs.state, (cam1_m.tobytes(), cam2_out), obs.noise)
        encoded = vp_obs.encode()
        out_rel = entry["path"]
        out_path = dst_dir / out_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(encoded)
        new_entries.append(
            entry
            | {
                "sha256": sha256(encoded).hexdigest(),
                "task": FIXED_VP_PROMPT,
                "vp_uv_wire": [u, v],
            }
        )

    (dst_dir / "inputs.json").write_text(json.dumps(new_entries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"vp_inputs_dir": str(dst_dir), "count": len(new_entries), "fixed_prompt": FIXED_VP_PROMPT}), flush=True)


def _load_vp_policy(model_dir: Path, backbone_dir: Path, denoising_steps: int = 5):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    # Handle Jetson venvs where torch (built for NumPy 1.x) runs alongside NumPy 2.x.
    try:
        _ = torch.tensor([0.0]).numpy()
    except RuntimeError:
        import lerobot.processor.normalize_processor as _norm_mod

        def _safe_from_tensor_to_numpy(x):
            if isinstance(x, torch.Tensor):
                return x.item() if x.numel() == 1 else x.detach().cpu().tolist()
            return x

        _norm_mod.from_tensor_to_numpy = _safe_from_tensor_to_numpy

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    config = PreTrainedConfig.from_pretrained(model_dir, local_files_only=True)
    config.vlm_model_name = str(backbone_dir.resolve())
    config.load_vlm_weights = False
    config.num_steps = denoising_steps
    config.device = "cuda"

    policy = SmolVLAPolicy.from_pretrained(
        model_dir, config=config, local_files_only=True, strict=True
    ).to(device="cuda", dtype=torch.float16).eval()
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(model_dir),
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(backbone_dir.resolve())}},
    )
    return policy, pre, post


def _prepare_batch(pre, obs: Observation):
    import torch

    raw = {"task": obs.task, "observation.state": torch.tensor(obs.state, dtype=torch.float32)}
    for key, rgb in zip(("observation.images.camera1", "observation.images.camera2"), obs.images, strict=True):
        pixels = torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
        raw[key] = pixels.permute(2, 0, 1).contiguous().float().div_(255)
    batch = pre(raw)
    noise = torch.frombuffer(bytearray(obs.noise), dtype=torch.float32).reshape(
        1, HORIZON, PADDED_ACTION_DIM
    ).to("cuda")
    return batch, noise


def cmd_build_bundle(args: argparse.Namespace) -> None:
    import onnx
    import torch
    from torch import nn
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from scripts.build_phase6 import build as trt_build
    from vla_jetson.libero_trt import Flow, cache_names, expert_geometry, pad_language, prefix_geometry, tensorrt

    t_all = perf_counter()
    model_dir = args.model_dir.resolve()
    backbone_dir = args.backbone_dir.resolve()
    inputs_dir = args.inputs.resolve()
    work_dir = args.work_dir.resolve()
    out_dir = args.output.resolve()
    onnx_dir = work_dir / "onnx"
    plans_dir = work_dir / "plans"
    for d in (onnx_dir, plans_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    weights_path = model_dir / "model.safetensors"
    weights_sha = file_sha256(weights_path)
    print(f"=== [1/5] Loading VP-SmolVLA FP16 (sha={weights_sha[:12]}) ===", flush=True)
    policy, pre, post = _load_vp_policy(model_dir, backbone_dir, denoising_steps=5)

    # 1) PyTorch FP16 5-step validation reference for exact TRT drift verification.
    val_entries = list(read_inputs(inputs_dir, "validation"))
    cal_entries = list(read_inputs(inputs_dir, "calibration"))
    ref_rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for meta, obs in val_entries:
            batch, noise = _prepare_batch(pre, obs)
            policy.reset()
            chunk = policy.predict_action_chunk(batch, noise=noise)
            actions = post(chunk).detach().cpu()[0].tolist()
            ref_rows.append(meta | {"actions": actions})
    ref_path = work_dir / "torch_ref_s5.json"
    ref_path.write_text(json.dumps({"weights_sha256": weights_sha, "denoising_steps": 5, "measurements": ref_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(ref_rows)} FP16 5-step reference validation chunks -> {ref_path.name}", flush=True)

    # 2) Per-channel activation calibration on marked VP calibration inputs.
    print(f"=== [2/5] Calibrating SmoothQuant across {len(cal_entries)} VP inputs ===", flush=True)
    maxima, ch_maxima = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        flow = Flow(policy)
        with ExitStack() as stack:
            for name, module in flow.flow.named_modules():
                if not isinstance(module, nn.Linear) or module.in_features < 64:
                    continue
                if "vision_model" not in name and "text_model" not in name:
                    continue

                def observe(_module, inputs, key=name):
                    x = inputs[0].float().abs()
                    m = x.amax()
                    maxima[key] = torch.maximum(maxima[key], m) if key in maxima else m
                    cm = x.reshape(-1, x.shape[-1]).amax(dim=0)
                    ch_maxima[key] = torch.maximum(ch_maxima[key], cm) if key in ch_maxima else cm

                stack.callback(module.register_forward_pre_hook(observe).remove)
            for _meta, obs in cal_entries:
                batch, noise = _prepare_batch(pre, obs)
                images, masks = policy.prepare_images(batch)
                state = policy.prepare_state(batch)
                flow(images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state, noise=noise)

    absmax_map = {k: float(v.item()) for k, v in maxima.items()}
    ch_absmax_map = {k: [float(x) for x in v.cpu().tolist()] for k, v in ch_maxima.items()}
    (work_dir / "calibration_ch.json").write_text(
        json.dumps({"weights_sha256": weights_sha, "activation_absmax": absmax_map, "channel_absmax": ch_absmax_map}) + "\n",
        encoding="utf-8",
    )

    # 3) Export vision_b2, prefix, expert ONNX.
    print("=== [3/5] Exporting vision_b2, prefix, expert ONNX ===", flush=True)
    obs0 = val_entries[0][1]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        batch0, noise0 = _prepare_batch(pre, obs0)
        images0, img_masks0 = policy.prepare_images(batch0)
        state0 = policy.prepare_state(batch0)
        tokens0, tok_masks0 = pad_language(batch0[OBS_LANGUAGE_TOKENS], batch0[OBS_LANGUAGE_ATTENTION_MASK])
        flow = Flow(policy)
        names = cache_names(flow.flow)

        # Vision batch=2
        vis_in = torch.cat((images0[0].half(), images0[1].half()), dim=0).contiguous()
        assert tuple(vis_in.shape) == (2, 3, *RESIZE_HW), vis_in.shape
        vis_onnx = onnx_dir / "vision_b2.onnx"
        with fixed_vision_positions_b2(flow.vision, vis_in):
            torch.onnx.export(
                flow.vision,
                (vis_in,),
                str(vis_onnx),
                opset_version=19,
                input_names=["pixels"],
                output_names=["image_embedding"],
                do_constant_folding=False,
                dynamo=False,
            )
        vis_spec = {"inputs": ["pixels"], "outputs": ["image_embedding"], "input_shapes": [list(vis_in.shape)], "checkpoint": weights_sha, "vision_batch": 2, "opset": 19}
        vis_onnx.with_suffix(".json").write_text(json.dumps(vis_spec, indent=2) + "\n", encoding="utf-8")

        # Prefix
        embeddings, padding, marker = flow.flow.embed_prefix(images0, img_masks0, tokens0, tok_masks0, state0)
        p_allowed, p_positions = prefix_geometry(padding, marker)
        pfx_args = (embeddings, p_allowed, p_positions)
        kv = flow.prefix(*pfx_args)
        pfx_onnx = onnx_dir / "prefix.onnx"
        torch.onnx.export(
            flow.prefix,
            pfx_args,
            str(pfx_onnx),
            opset_version=19,
            input_names=["embeddings", "allowed", "positions"],
            output_names=list(names),
            do_constant_folding=False,
            dynamo=False,
        )
        pfx_spec = {"inputs": ["embeddings", "allowed", "positions"], "outputs": list(names), "input_shapes": [list(x.shape) for x in pfx_args], "checkpoint": weights_sha, "opset": 19}
        pfx_onnx.with_suffix(".json").write_text(json.dumps(pfx_spec, indent=2) + "\n", encoding="utf-8")

        # Expert
        e_allowed, e_positions = expert_geometry(padding, noise0.shape[1])
        exp_args = (noise0, flow.times[0], e_allowed, e_positions, *kv)
        exp_onnx = onnx_dir / "expert.onnx"
        torch.onnx.export(
            flow.expert,
            exp_args,
            str(exp_onnx),
            opset_version=19,
            input_names=["latent", "time_embedding", "allowed", "positions", *names],
            output_names=["velocity"],
            do_constant_folding=False,
            dynamo=False,
        )
        exp_spec = {"inputs": ["latent", "time_embedding", "allowed", "positions", *names], "outputs": ["velocity"], "input_shapes": [list(x.shape) for x in exp_args], "checkpoint": weights_sha, "opset": 19}
        exp_onnx.with_suffix(".json").write_text(json.dumps(exp_spec, indent=2) + "\n", encoding="utf-8")

    del policy, flow
    torch.cuda.empty_cache()

    # 4) Quantize vision_b2 with SmoothQuant W8A8 (unless --fp16-vision).
    if args.fp16_vision:
        vis_build_onnx = vis_onnx
        vis_tag = "vision_b2_fp16"
    else:
        print("=== [4/5] Applying SmoothQuant W8A8 to vision_b2.onnx ===", flush=True)
        vm = onnx.load(str(vis_onnx))
        receipt = quantize_deep_model(vm, "smoothquant", absmax_map, ch_absmax_map, alpha=0.5)
        onnx.checker.check_model(vm)
        vis_build_onnx = onnx_dir / "vision_b2_w8_sq.onnx"
        onnx.save(vm, str(vis_build_onnx))
        vis_build_onnx.with_suffix(".json").write_text(
            json.dumps(vis_spec | {"qdq": {"mode": "smoothquant", "alpha": 0.5, "n_quantized": len(receipt["requested"]), "n_skipped": len(receipt["skipped"])}}, indent=2) + "\n",
            encoding="utf-8",
        )
        vis_tag = "vision_b2_w8_sq"
        print(f"vision_b2_w8_sq: quantized={len(receipt['requested'])} skipped={len(receipt['skipped'])}", flush=True)

    # 5) Build 3 TensorRT 10.3 engines & pack lean bundle.
    print("=== [5/5] Building TensorRT 10.3 engines and packing lean bundle ===", flush=True)
    trt = tensorrt()
    timings = plans_dir / "timings.cache"
    components = {}
    build_reports = {}
    for comp_name, src_onnx, plan_stem in (
        ("vision", vis_build_onnx, vis_tag),
        ("prefix", pfx_onnx, "prefix"),
        ("expert", exp_onnx, "expert"),
    ):
        plan_path = plans_dir / f"{plan_stem}.plan"
        spec = json.loads(src_onnx.with_suffix(".json").read_text(encoding="utf-8"))
        meas = trt_build(trt, src_onnx, plan_path, timings, args.workspace_mib)
        int8_stats = count_trt_int8(plan_path.with_suffix(".layers.json"))
        dst_plan = out_dir / f"{comp_name}.plan"
        shutil.copyfile(plan_path, dst_plan)
        actual_sha = file_sha256(dst_plan)
        components[comp_name] = {
            "file": dst_plan.name,
            "inputs": spec["inputs"],
            "outputs": spec["outputs"],
            "engine_sha256": actual_sha,
            "plan_bytes": dst_plan.stat().st_size,
            "device_memory_bytes": meas.get("device_memory_bytes"),
            "int8_stats": int8_stats,
        }
        build_reports[comp_name] = {
            "plan_mb": round(dst_plan.stat().st_size / 1e6, 2),
            "build_s": round(meas["build_seconds"], 1),
            "int8_stats": int8_stats,
        }
        print(f"BUILT {comp_name}: {build_reports[comp_name]}", flush=True)

    with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
        embed_tokens = sf.get_tensor("model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight").to(torch.float16).contiguous()
        state_proj_w = sf.get_tensor("model.state_proj.weight").to(torch.float16).contiguous()
        state_proj_b = sf.get_tensor("model.state_proj.bias").to(torch.float16).contiguous()
    stats = load_file(str(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"), device="cpu")
    lean_weights = {
        "embed_tokens": embed_tokens,
        "state_proj_weight": state_proj_w,
        "state_proj_bias": state_proj_b,
        "state_mean": stats["observation.state.mean"].to(torch.float32).contiguous(),
        "state_std": stats["observation.state.std"].to(torch.float32).contiguous(),
        "action_mean": stats["action.mean"].to(torch.float32).contiguous(),
        "action_std": stats["action.std"].to(torch.float32).contiguous(),
    }
    w_out = out_dir / "lean_weights.safetensors"
    save_file(lean_weights, str(w_out))
    tok_out = out_dir / "tokenizer.json"
    shutil.copyfile(backbone_dir / "tokenizer.json", tok_out)

    manifest = {
        "format": BUNDLE_FORMAT,
        "label": args.label,
        "vision_batch": 2,
        "source_model": "vp-v2-1200ep-s3000",
        "source_revision": "phase3-v2-s3000",
        "source_weights_sha256": weights_sha,
        "engine_runtime": "b2-vis-fp16" if args.fp16_vision else "b2-vis-sq",
        "tensorrt": trt.__version__,
        "weights_file": w_out.name,
        "weights_sha256": file_sha256(w_out),
        "weights_bytes": w_out.stat().st_size,
        "tokenizer_file": tok_out.name,
        "tokenizer_sha256": file_sha256(tok_out),
        "tokenizer_bytes": tok_out.stat().st_size,
        "hidden_size": HIDDEN_SIZE,
        "expert_hidden_size": EXPERT_HIDDEN_SIZE,
        "max_state_dim": MAX_STATE_DIM,
        "max_length": LANGUAGE_LENGTH,
        "pad_id": PAD_TOKEN_ID,
        "pad_token": PAD_TOKEN,
        "resize_hw": list(RESIZE_HW),
        "empty_cameras": 2,
        "norm_eps": NORM_EPS,
        "min_period": MIN_PERIOD,
        "max_period": MAX_PERIOD,
        "components": components,
    }
    (out_dir / "lean_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    storage = bundle_storage(out_dir, manifest)
    summary = {
        "label": args.label,
        "engine_runtime": manifest["engine_runtime"],
        "source_weights_sha256": weights_sha,
        "tensorrt": trt.__version__,
        "deployable_mb": round(storage["deployable_bytes"] / 1e6, 2),
        "engine_mb": round(storage["engine_bytes"] / 1e6, 2),
        "total_build_seconds": round(perf_counter() - t_all, 1),
        "components": build_reports,
        "torch_ref": str(ref_path),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("BUILD_BUNDLE_DONE:", json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make-vp-inputs")
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wrist-marker", action="store_true")
    p.set_defaults(func=cmd_make_vp_inputs)

    p = sub.add_parser("build-bundle")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--backbone-dir", type=Path, default=Path("artifacts/smolvla-plus/assets/backbone"))
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workspace-mib", type=int, default=512)
    p.add_argument("--label", default="vp-s3000-b2-vis-sq")
    p.add_argument("--fp16-vision", action="store_true")
    p.set_defaults(func=cmd_build_bundle)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
