"""Standalone Jetson TensorRT 10.3 optimization pipeline for lerobot/smolvla_libero_plus.

Supports: probe, export, calibrate, quantize, build, benchmark, serve.
Reuses vla_jetson primitives without mutating Phase 1-9 assets, code, or manifests.
"""

import argparse
from contextlib import ExitStack, nullcontext
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
from time import perf_counter_ns, sleep

from vla_jetson.benchmark_metrics import action_error, rail_energy, timing
from vla_jetson.libero_assets import read_inputs
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, PADDED_ACTION_DIM, SIZE, STATE_DIM, Observation, validate_prediction
from vla_jetson.smolvla_assets import sha256 as file_sha256
from vla_jetson.smolvla_runtime import checkpoint_storage, observe_dtypes
from vla_jetson.tegrastats import Sampler


PLUS_MODEL = "lerobot/smolvla_libero_plus"
PLUS_REVISION = "bb424c8a430f"
PLUS_WEIGHTS_SHA = "a67a056ab0761afa5f5efef8edd45065cef4494735231b7eeeb8328e71fcfb72"
PLUS_DEST_CAMERAS = ("observation.images.front", "observation.images.wrist")
MODEL_SUPPORT_FILES = (
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)


def elapsed_ms(start_ns):
    return (perf_counter_ns() - start_ns) / 1e6


def max_abs_error(predicted, target):
    return max(abs(a - b) for row_a, row_b in zip(predicted, target, strict=True)
               for a, b in zip(row_a, row_b, strict=True))


def check_power_mode(expected):
    if expected is None:
        return None
    power = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
    if power.splitlines()[-1] != str(expected):
        raise RuntimeError(f"Expected nvpmodel index {expected}, observed {power}")
    return power


def verify_plus_model(assets: Path):
    weights = assets / "model/model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing checkpoint weights: {weights}")
    actual = file_sha256(weights)
    if actual != PLUS_WEIGHTS_SHA:
        raise ValueError(f"Checkpoint SHA256 mismatch: expected {PLUS_WEIGHTS_SHA}, got {actual}")


def unique_bytes(paths):
    seen = {}
    for path in paths:
        stat = path.stat()
        seen.setdefault((stat.st_dev, stat.st_ino), stat.st_size)
    return sum(seen.values())


def storage_breakdown(assets: Path, engines_path: Path | None):
    checkpoint = assets / "model/model.safetensors"
    support = [assets / "model" / name for name in MODEL_SUPPORT_FILES if (assets / "model" / name).is_file()]
    support.extend(path for path in (assets / "backbone").iterdir() if path.is_file())
    engines = []
    manifests = []
    if engines_path is not None:
        manifest = json.loads(engines_path.read_text(encoding="utf-8"))
        if manifest["weights_sha256"] != PLUS_WEIGHTS_SHA or not manifest["components"]:
            raise ValueError("Engine manifest does not match smolvla_libero_plus")
        engines = [engines_path.parent / spec["file"] for spec in manifest["components"].values()]
        manifests.append(engines_path)
    return {
        "checkpoint_bytes": checkpoint.stat().st_size,
        "support_bytes": unique_bytes(support),
        "engine_bytes": unique_bytes(engines),
        "deployable_bytes": unique_bytes([checkpoint, *support, *engines, *manifests]),
    }


def make_cached_empty_flow_cls():
    from vla_jetson.libero_trt import Flow, expert_geometry, pad_language, prefix_geometry

    class CachedEmptyFlow(Flow):
        """Skip redundant Vision forwards on constant masked empty cameras (0.0 drift)."""

        def __init__(self, policy, engines=None):
            super().__init__(policy, engines)
            self._empty_embed_cache = {}

        def __call__(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
            if kwargs or noise is None:
                raise ValueError("The static TensorRT policy requires explicit noise and ordinary flow matching")
            core = self.flow.vlm_with_expert
            lang_tokens, lang_masks = pad_language(lang_tokens, lang_masks)
            vision = self.engines.get("vision")
            native_embed = core.embed_image
            empty_flags = [not bool(mask.any().item()) for mask in img_masks]
            counter = [0]

            def embed_with_cache(image):
                idx = counter[0]
                counter[0] += 1
                if idx < len(empty_flags) and empty_flags[idx]:
                    key = (idx, tuple(image.shape), str(image.dtype))
                    cached = self._empty_embed_cache.get(key)
                    if cached is not None:
                        return cached
                    out = vision(image.half().contiguous())[0] if vision else native_embed(image)
                    self._empty_embed_cache[key] = out.detach().clone()
                    return self._empty_embed_cache[key]
                return vision(image.half().contiguous())[0] if vision else native_embed(image)

            core.embed_image = embed_with_cache
            try:
                prefix, padding, marker = self.flow.embed_prefix(images, img_masks, lang_tokens, lang_masks, state)
            finally:
                core.embed_image = native_embed
            allowed, positions = prefix_geometry(padding, marker)
            cache = self.component("prefix", prefix, allowed, positions)
            allowed, positions = expert_geometry(padding, noise.shape[1])
            return self.integrator(noise, allowed, positions, *cache)

    return CachedEmptyFlow


class SmolVLAPlusPolicy:
    """FP16/TRT backend wrapper for lerobot/smolvla_libero_plus compatible with PolicyServer."""

    def __init__(
        self,
        assets: Path,
        *,
        tegrastats: bool = False,
        denoising_steps: int = 10,
        prune_empty_cameras: bool = False,
        load_on_cpu: bool = False,
    ):
        import torch
        from importlib import metadata
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors.torch import load_file

        assets = assets.resolve()
        verify_plus_model(assets)
        if not torch.cuda.is_available():
            raise RuntimeError("SmolVLA-Plus Jetson pipeline requires CUDA")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False

        config = PreTrainedConfig.from_pretrained(assets / "model", local_files_only=True)
        if not 1 <= denoising_steps <= 10:
            raise ValueError("Denoising steps must be in 1..10")
        config.vlm_model_name = str(assets / "backbone")
        config.load_vlm_weights = False
        config.num_steps = denoising_steps
        if prune_empty_cameras:
            for key in list(config.input_features):
                if "empty_camera_" in key:
                    del config.input_features[key]
            config.empty_cameras = 0
        config.device = "cpu" if load_on_cpu else "cuda"

        policy = SmolVLAPolicy.from_pretrained(
            assets / "model", config=config, local_files_only=True, strict=True
        ).to(device="cuda", dtype=torch.float16).eval()
        config.device = "cuda"

        raw_stats = load_file(assets / "model/policy_preprocessor_step_5_normalizer_processor.safetensors")
        stats = {}
        for name, width in (("observation.state", STATE_DIM), ("action", ACTION_DIM)):
            mean, std = raw_stats[name + ".mean"], raw_stats[name + ".std"]
            if (
                tuple(mean.shape) != (width,)
                or tuple(std.shape) != (width,)
                or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all()
                or not (std > 0).all()
            ):
                raise ValueError(f"Invalid stored normalization for {name}")
            stats[name] = {"mean": mean.tolist(), "std": std.tolist()}

        self.preprocess, self.postprocess = make_pre_post_processors(
            config,
            pretrained_path=str(assets / "model"),
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(assets / "backbone")},
                "normalizer_processor": {"stats": stats},
            },
            postprocessor_overrides={"unnormalizer_processor": {"stats": stats}},
        )
        self.torch = torch
        self.policy = policy
        self.config = config
        self.prune_empty_cameras = prune_empty_cameras
        self.use_tegrastats = tegrastats
        self.monitor = None
        self.sampler = None
        self.calls = 0
        self.probe_dtypes = None
        self.metadata = {
            "protocol": 1,
            "model": PLUS_MODEL,
            "revision": PLUS_REVISION,
            "weights_sha256": PLUS_WEIGHTS_SHA,
            "storage_dtypes": checkpoint_storage(assets / "model/model.safetensors"),
            "parameter_count": sum(param.numel() for param in policy.parameters()),
            "parameter_dtypes": sorted({str(param.dtype) for param in policy.parameters()}),
            "requested_precision": "fp16_autocast",
            "runtime": "torch-pruned" if prune_empty_cameras else "torch",
            "prune_empty_cameras": prune_empty_cameras,
            "empty_cameras": config.empty_cameras,
            "num_vlm_layers": config.num_vlm_layers,
            "expert_width_multiplier": config.expert_width_multiplier,
            "action_steps": config.n_action_steps,
            "denoising_steps": config.num_steps,
            "camera_shape": [3, SIZE, SIZE],
            "policy_resize": list(config.resize_imgs_with_padding),
            "gpu": torch.cuda.get_device_name(),
            "gpu_capability": list(torch.cuda.get_device_capability()),
            "cuda": torch.version.cuda,
            "python": os.sys.version.split()[0],
            "versions": {name: metadata.version(name) for name in ("lerobot", "torch", "transformers", "safetensors")},
        }
        if tegrastats:
            self.metadata["power_mode"] = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()

    def health(self):
        return self.metadata | {"observed_dtypes": self.probe_dtypes}

    def start_episode(self):
        if self.monitor is not None:
            raise ValueError("An episode is already being monitored")
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.sampler = Sampler(100).__enter__() if self.use_tegrastats else None
        self.calls = 0
        self.monitor = perf_counter_ns()
        return {"monitoring": True}

    def prepare(self, observation):
        torch = self.torch
        raw = {"task": observation.task, "observation.state": torch.tensor(observation.state, dtype=torch.float32)}
        for name, rgb in zip(PLUS_DEST_CAMERAS, observation.images, strict=True):
            pixels = torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
            raw[name] = pixels.permute(2, 0, 1).contiguous().float().div_(255)
        batch = self.preprocess(raw)
        noise = torch.frombuffer(bytearray(observation.noise), dtype=torch.float32).reshape(
            1, HORIZON, PADDED_ACTION_DIM
        ).to("cuda")
        return batch, noise

    def predict(self, observation):
        start = perf_counter_ns()
        torch = self.torch
        with torch.inference_mode():
            batch, noise = self.prepare(observation)
            self.policy.reset()
            torch.cuda.synchronize()
            model_start = perf_counter_ns()
            audit = observe_dtypes(torch, self.policy) if self.probe_dtypes is None else nullcontext()
            with audit as dtypes, torch.autocast("cuda", dtype=torch.float16):
                chunk = self.policy.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            inference_ms = elapsed_ms(model_start)
            post_start = perf_counter_ns()
            actions = self.postprocess(chunk).detach().cpu()
            if tuple(actions.shape) != (1, HORIZON, ACTION_DIM):
                raise ValueError(f"Invalid policy output shape {tuple(actions.shape)}")
            result = {
                "step": observation.step,
                "noise_sha256": sha256(observation.noise).hexdigest(),
                "actions": actions[0].tolist(),
                "inference_ms": inference_ms,
                "prepare_ms": (model_start - start) / 1e6,
                "post_ms": elapsed_ms(post_start),
            }
            if self.probe_dtypes is None:
                self.probe_dtypes = {
                    "raw_state": "torch.float32",
                    "noise": str(noise.dtype),
                    "model_output": str(chunk.dtype),
                    "execution_context": "torch.autocast(cuda,float16)",
                    "denormalized_output": str(actions.dtype),
                    "sampled_modules": dtypes,
                }
        validate_prediction(result, observation)
        self.calls += 1
        return result | {"server_ms": elapsed_ms(start)}

    def stop_episode(self):
        if self.monitor is None:
            raise ValueError("No active episode monitor")
        torch = self.torch
        end = perf_counter_ns()
        duration_ms = (end - self.monitor) / 1e6
        report = {
            "duration_ms": duration_ms,
            "prediction_calls": self.calls,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        if self.sampler is not None:
            self.sampler.__exit__(None, None, None)
            samples = self.sampler.window(self.monitor, end)
            report["tegrastats"] = samples
            if sum(row["vdd_in_mw"] is not None for row in samples) >= 2 and self.calls:
                report["board_energy_estimate"] = rail_energy(samples, duration_ms, self.calls)
        self.monitor = None
        return report


def install_plus(backend, manifest_path: Path, *, graph_expert: bool = False, cache_empty_cameras: bool = False):
    from vla_jetson.libero_trt import CapturedCall, Engine, Flow

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["weights_sha256"] != PLUS_WEIGHTS_SHA or not manifest["components"]:
        raise ValueError("The engines must be built from the verified smolvla_libero_plus checkpoint")
    engines = {
        name: Engine(manifest_path.parent / spec["file"], spec["inputs"], spec["outputs"], spec["engine_sha256"])
        for name, spec in manifest["components"].items()
    }
    flow_cls = make_cached_empty_flow_cls() if cache_empty_cameras else Flow
    flow = flow_cls(backend.policy, engines)
    runtime = manifest["runtime"]
    if cache_empty_cameras:
        runtime += "-cached-empty"
    if graph_expert:
        if "expert" not in engines:
            raise ValueError("Expert CUDA Graph capture requires a TensorRT expert engine")
        flow.integrator = CapturedCall(flow.integrate)
        runtime += "-graph-expert"
    backend.policy.model.sample_actions = flow
    backend.metadata.update(
        runtime=runtime,
        trt_components=list(engines),
        requested_precision=manifest["runtime"],
        cache_empty_cameras=cache_empty_cameras,
    )
    return engines


def inputs_for_plus(backend, observation, *, cache_empty_cameras: bool = False):
    from vla_jetson.libero_trt import Flow, expert_geometry, pad_language, prefix_geometry

    batch, noise = backend.prepare(observation)
    policy = backend.policy
    images, image_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    tokens, masks = pad_language(batch["observation.language.tokens"], batch["observation.language.attention_mask"])
    flow_cls = make_cached_empty_flow_cls() if cache_empty_cameras else Flow
    flow = flow_cls(policy)
    embeddings, padding, marker = flow.flow.embed_prefix(images, image_masks, tokens, masks, state)
    allowed, positions = prefix_geometry(padding, marker)
    prefix = (embeddings, allowed, positions)
    kv = flow.prefix(*prefix)
    allowed, positions = expert_geometry(padding, noise.shape[1])
    return flow, {
        "vision": (images[0].half(),),
        "prefix": prefix,
        "expert": (noise, flow.times[0], allowed, positions, *kv),
    }


def cmd_probe(args):
    import torch

    check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def run_variant(prune_empty: bool):
        backend = SmolVLAPlusPolicy(args.assets, denoising_steps=10, prune_empty_cameras=prune_empty)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            batch0, _ = backend.prepare(entries[0][1])
            imgs0, masks0 = backend.policy.prepare_images(batch0)
            state0 = backend.policy.prepare_state(batch0)
            from vla_jetson.libero_trt import pad_language
            tok0, msk0 = pad_language(batch0["observation.language.tokens"], batch0["observation.language.attention_mask"])
            emb0, pad0, _ = backend.policy.model.embed_prefix(imgs0, masks0, tok0, msk0, state0)
            prefix_len = int(emb0.shape[1])
            num_images = len(imgs0)
            empty_count = sum(1 for m in masks0 if not bool(m.any().item()))
        for _ in range(args.warmups):
            backend.predict(entries[0][1])
        rows = [backend.predict(obs) | meta for meta, obs in entries]
        del backend
        torch.cuda.empty_cache()
        return {
            "prune_empty_cameras": prune_empty,
            "num_images": num_images,
            "empty_images": empty_count,
            "prefix_length": prefix_len,
            "timing": timing([r["inference_ms"] for r in rows]),
            "rows": rows,
        }

    full = run_variant(False)
    pruned = run_variant(True)

    drifts = [action_error(p["actions"], f["actions"]) for p, f in zip(pruned["rows"], full["rows"], strict=True)]
    all_max = [max_abs_error(p["actions"], f["actions"]) for p, f in zip(pruned["rows"], full["rows"], strict=True)]
    first_drifts = [action_error(p["actions"][:1], f["actions"][:1]) for p, f in zip(pruned["rows"], full["rows"], strict=True)]
    all_mae = [d["mae"] for d in drifts]
    first_mae = [d["mae"] for d in first_drifts]

    # Also test cached empty-camera Vision equivalence against full eager.
    cache_check = None
    backend_c = SmolVLAPlusPolicy(args.assets, denoising_steps=10, prune_empty_cameras=False)
    cached_cls = make_cached_empty_flow_cls()
    backend_c.policy.model.sample_actions = cached_cls(backend_c.policy)
    for _ in range(args.warmups):
        backend_c.predict(entries[0][1])
    rows_c = [backend_c.predict(obs) | meta for meta, obs in entries]
    c_drifts = [action_error(c["actions"], f["actions"]) for c, f in zip(rows_c, full["rows"], strict=True)]
    c_max = [max_abs_error(c["actions"], f["actions"]) for c, f in zip(rows_c, full["rows"], strict=True)]
    cache_check = {
        "timing": timing([r["inference_ms"] for r in rows_c]),
        "chunk_mae_max": max(d["mae"] for d in c_drifts),
        "chunk_max_abs": max(c_max),
    }

    report = {
        "model": PLUS_MODEL,
        "revision": PLUS_REVISION,
        "weights_sha256": PLUS_WEIGHTS_SHA,
        "n_inputs": len(entries),
        "full": {k: v for k, v in full.items() if k != "rows"},
        "pruned": {k: v for k, v in pruned.items() if k != "rows"},
        "cached_empty": cache_check,
        "prune_vs_full": {
            "chunk_mae_mean": sum(all_mae) / len(all_mae),
            "chunk_mae_max": max(all_mae),
            "chunk_max_abs": max(all_max),
            "first_action_mae_mean": sum(first_mae) / len(first_mae),
            "adopt_pruned": max(all_max) <= 1e-3,
        },
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_export(args):
    import torch
    from scripts.export_phase6 import fixed_vision_positions
    from vla_jetson.libero_trt import cache_names

    args.output.mkdir(parents=True, exist_ok=True)
    backend = SmolVLAPlusPolicy(args.assets, denoising_steps=10, prune_empty_cameras=args.prune_empty_cameras)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        observation = Observation.decode(args.observation.read_bytes())
        flow, values = inputs_for_plus(backend, observation)
        names = cache_names(flow.flow)
        bindings = {
            "vision": (("pixels",), ("image_embedding",)),
            "prefix": (("embeddings", "allowed", "positions"), names),
            "expert": (("latent", "time_embedding", "allowed", "positions", *names), ("velocity",)),
        }
        for name in args.components:
            inputs, outputs = bindings[name]
            module = getattr(flow, name)
            path = args.output / f"{name}.onnx"
            print(f"Exporting {name}: {[tuple(value.shape) for value in values[name]]}", flush=True)
            specialization = fixed_vision_positions(module, values[name][0]) if name == "vision" else nullcontext()
            with specialization:
                torch.onnx.export(
                    module,
                    values[name],
                    str(path),
                    opset_version=19,
                    input_names=list(inputs),
                    output_names=list(outputs),
                    do_constant_folding=False,
                    dynamo=False,
                )
            spec = {
                "inputs": inputs,
                "outputs": outputs,
                "input_shapes": [tuple(x.shape) for x in values[name]],
                "checkpoint": PLUS_WEIGHTS_SHA,
                "prune_empty_cameras": args.prune_empty_cameras,
                "opset": 19,
            }
            (args.output / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


def cmd_calibrate(args):
    import torch
    from torch import nn
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from vla_jetson.libero_trt import Flow

    args.output.mkdir(parents=True, exist_ok=True)
    backend = SmolVLAPlusPolicy(args.assets, denoising_steps=10, prune_empty_cameras=args.prune_empty_cameras)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        maxima = {}
        flow = Flow(backend.policy)
        samples = []
        with ExitStack() as stack:
            for name, module in flow.flow.named_modules():
                if not isinstance(module, nn.Linear) or module.in_features < 64:
                    continue

                def observe(_module, inputs, key=name):
                    maximum = inputs[0].abs().amax()
                    maxima[key] = torch.maximum(maxima[key], maximum) if key in maxima else maximum

                stack.callback(module.register_forward_pre_hook(observe).remove)
            for entry, observation in read_inputs(args.inputs, "calibration"):
                batch, noise = backend.prepare(observation)
                images, masks = backend.policy.prepare_images(batch)
                state = backend.policy.prepare_state(batch)
                flow(images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state, noise=noise)
                samples.append(entry)
    calibration = {
        "weights_sha256": PLUS_WEIGHTS_SHA,
        "prune_empty_cameras": args.prune_empty_cameras,
        "samples": samples,
        "activation_absmax": {name: float(value) for name, value in maxima.items()},
    }
    (args.output / "calibration.json").write_text(json.dumps(calibration, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"Calibrated {len(maxima)} linear layers across {len(samples)} observations", flush=True)


def cmd_quantize(args):
    import onnx
    from scripts.quantize_phase6 import quantize_model

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration["weights_sha256"] != PLUS_WEIGHTS_SHA or not calibration["samples"]:
        raise ValueError("Missing disjoint calibration observations for smolvla_libero_plus")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.components:
        model = onnx.load(args.onnx / f"{name}.onnx")
        receipt = quantize_model(model, name, args.plan, calibration["activation_absmax"])
        onnx.checker.check_model(model)
        onnx.save(model, args.output / f"{name}.onnx")
        spec = json.loads((args.onnx / f"{name}.json").read_text(encoding="utf-8"))
        (args.output / f"{name}.json").write_text(json.dumps(spec | {"qdq": receipt}, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: requested {len(receipt['requested'])} native INT8 matrix multiplications", flush=True)


def cmd_build(args):
    from scripts.build_phase6 import build
    from vla_jetson.libero_trt import tensorrt

    trt = tensorrt()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "engines.json"
    report = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {
            "weights_sha256": PLUS_WEIGHTS_SHA,
            "runtime": args.runtime,
            "tensorrt": trt.__version__,
            "prune_empty_cameras": args.prune_empty_cameras,
            "components": {},
            "errors": {},
        }
    )
    if report["runtime"] != args.runtime:
        raise ValueError("Choose a fresh directory for a different runtime")
    for component in args.components:
        print(f"Building {component} for {args.runtime}", flush=True)
        try:
            spec = json.loads((args.onnx / f"{component}.json").read_text(encoding="utf-8"))
            if spec["checkpoint"] != PLUS_WEIGHTS_SHA:
                raise ValueError("The ONNX graph does not match smolvla_libero_plus")
            plan = args.output / f"{component}.plan"
            measurements = build(
                trt,
                args.onnx / f"{component}.onnx",
                plan,
                args.output / "timings.cache",
                args.workspace_mib,
            )
            report["components"][component] = spec | measurements | {"file": plan.name}
            report["errors"].pop(component, None)
        except (RuntimeError, OSError, ValueError) as error:
            report["components"].pop(component, None)
            report["errors"][component] = str(error)
            print(f"{component}: {error}", flush=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.fp16_fallback:
        control = json.loads(args.fp16_fallback.read_text(encoding="utf-8"))
        if control["weights_sha256"] != PLUS_WEIGHTS_SHA or control["runtime"] != "trt-fp16":
            raise ValueError("Fallback manifest must match smolvla_libero_plus trt-fp16")
        for component, spec in control["components"].items():
            if component not in report["components"]:
                relative = os.path.relpath(args.fp16_fallback.parent / spec["file"], args.output)
                report["components"][component] = spec | {"file": relative, "fp16_fallback": True}
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["components"] or (report["errors"] and not args.fp16_fallback):
        raise SystemExit(1)


def cmd_benchmark(args):
    from vla_jetson.libero_trt import Flow

    if args.repeat < 1 or args.warmups < 1:
        raise ValueError("A matched benchmark requires at least one warm-up and measured call")
    if args.cuda_graph_expert and not args.engines:
        raise ValueError("Expert graph capture requires a TensorRT manifest")
    entries = list(read_inputs(args.inputs, "validation"))
    baseline = {}
    if args.baseline:
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = {row["sha256"]: row["actions"] for row in saved["measurements"]}
        if set(baseline) != {meta["sha256"] for meta, _ in entries}:
            raise ValueError("Candidate and baseline observations must match exactly")
    power = check_power_mode(args.power_mode)
    args.output.mkdir(parents=True, exist_ok=False)

    with ExitStack() as cleanup:
        memory_stages = None
        if args.memory_stages:
            import torch
            from vla_jetson.phase65_memory import MemoryStages

            memory_stages = cleanup.enter_context(MemoryStages(torch))
            with memory_stages.stage("idle"):
                sleep(0.35)

        def stage(name):
            return memory_stages.stage(name) if memory_stages else nullcontext()

        with stage("checkpoint_load"):
            backend = SmolVLAPlusPolicy(
                args.assets,
                tegrastats=not args.memory_stages,
                denoising_steps=args.denoising_steps,
                prune_empty_cameras=args.prune_empty_cameras,
            )
        with stage("engine_load"):
            if args.engines:
                install_plus(
                    backend,
                    args.engines,
                    graph_expert=args.cuda_graph_expert,
                    cache_empty_cameras=args.cache_empty_cameras,
                )
            elif args.static_flow:
                flow_cls = make_cached_empty_flow_cls() if args.cache_empty_cameras else Flow
                backend.policy.model.sample_actions = flow_cls(backend.policy)
                backend.metadata["runtime"] = "torch-static" + ("-cached-empty" if args.cache_empty_cameras else "")
            elif args.cache_empty_cameras:
                flow_cls = make_cached_empty_flow_cls()
                backend.policy.model.sample_actions = flow_cls(backend.policy)
                backend.metadata["runtime"] += "-cached-empty"
        sample = entries[0][1]
        with stage("warmup"):
            for _ in range(args.warmups):
                backend.predict(sample)
        rows = []
        with stage("steady_state"):
            backend.start_episode()
            try:
                for repeat in range(args.repeat):
                    for meta, obs in entries:
                        row = backend.predict(obs) | meta | {"repeat": repeat}
                        if baseline:
                            row["chunk_drift"] = action_error(row["actions"], baseline[row["sha256"]]) | {
                                "max_abs": max_abs_error(row["actions"], baseline[row["sha256"]])
                            }
                            row["first_action_drift"] = action_error(row["actions"][:1], baseline[row["sha256"]][:1])
                        rows.append(row)
                        print(f"{row['sha256'][:12]} {row['inference_ms']:.2f} ms", flush=True)
            finally:
                resources = backend.stop_episode()

    report = {
        "backend": backend.health(),
        "warmups": args.warmups,
        "repeat": args.repeat,
        "storage": storage_breakdown(args.assets, args.engines),
        "measurements": rows,
        "inference": timing([row["inference_ms"] for row in rows]),
        "backend_call": timing([row["server_ms"] for row in rows]),
        "resources": resources,
    }
    if args.memory_stages:
        report["memory_stages"] = memory_stages.report()
        if power is not None:
            report["backend"]["power_mode"] = power
    if baseline:
        report["drift_summary"] = {
            "chunk_mae_mean": sum(r["chunk_drift"]["mae"] for r in rows) / len(rows),
            "chunk_mae_max": max(r["chunk_drift"]["mae"] for r in rows),
            "chunk_max_abs": max(r["chunk_drift"]["max_abs"] for r in rows),
            "first_action_mae_mean": sum(r["first_action_drift"]["mae"] for r in rows) / len(rows),
        }

    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "chunks.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ("sha256", "repeat", "inference_ms", "server_ms", "prepare_ms", "post_ms")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["measurements"])


def cmd_soak(args):
    import re
    from vla_jetson.benchmark_metrics import percentile
    from vla_jetson.libero_trt import Flow
    from vla_jetson.phase65_memory import process_memory

    if args.duration_seconds < 10 or args.warmups < 1:
        raise ValueError("Soak test requires duration >= 10s and warmups >= 1")
    power = check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    args.output.mkdir(parents=True, exist_ok=False)

    backend = SmolVLAPlusPolicy(
        args.assets,
        tegrastats=False,
        denoising_steps=args.denoising_steps,
        prune_empty_cameras=args.prune_empty_cameras,
    )
    if args.engines:
        install_plus(
            backend,
            args.engines,
            graph_expert=args.cuda_graph_expert,
            cache_empty_cameras=args.cache_empty_cameras,
        )
    elif args.cache_empty_cameras:
        flow_cls = make_cached_empty_flow_cls()
        backend.policy.model.sample_actions = flow_cls(backend.policy)
        backend.metadata["runtime"] += "-cached-empty"

    torch = backend.torch
    for _ in range(args.warmups):
        backend.predict(entries[0][1])
    torch.cuda.synchronize()

    chunks = []
    snapshots = []
    t_start_ns = perf_counter_ns()
    deadline_ns = t_start_ns + int(args.duration_seconds * 1e9)
    next_snap_s = 0.0
    idx = 0

    with Sampler(100) as sampler:
        while perf_counter_ns() < deadline_ns:
            now_s = (perf_counter_ns() - t_start_ns) / 1e9
            if now_s >= next_snap_s:
                pm = process_memory()
                snapshots.append({
                    "elapsed_s": round(now_s, 2),
                    "torch_allocated_mib": round(torch.cuda.memory_allocated() / 1048576, 2),
                    "torch_reserved_mib": round(torch.cuda.memory_reserved() / 1048576, 2),
                    "vm_rss_mib": round(pm.get("VmRSS", 0) / 1048576, 2),
                })
                next_snap_s += 30.0
            meta, obs = entries[idx % len(entries)]
            row = backend.predict(obs)
            el_s = (perf_counter_ns() - t_start_ns) / 1e9
            chunks.append({
                "idx": idx,
                "sha256": meta["sha256"][:12],
                "elapsed_s": round(el_s, 4),
                "inference_ms": row["inference_ms"],
                "server_ms": row["server_ms"],
            })
            idx += 1
        t_end_ns = perf_counter_ns()
        pm = process_memory()
        snapshots.append({
            "elapsed_s": round((t_end_ns - t_start_ns) / 1e9, 2),
            "torch_allocated_mib": round(torch.cuda.memory_allocated() / 1048576, 2),
            "torch_reserved_mib": round(torch.cuda.memory_reserved() / 1048576, 2),
            "vm_rss_mib": round(pm.get("VmRSS", 0) / 1048576, 2),
        })

    duration_ms = (t_end_ns - t_start_ns) / 1e6
    samples = sampler.window(t_start_ns, t_end_ns)

    def summarize_window(rows):
        if not rows:
            return None
        inf = [r["inference_ms"] for r in rows]
        return timing(inf) | {
            "count": len(inf),
            "p99_ms": percentile(inf, 0.99),
            "max_ms": max(inf),
            "min_ms": min(inf),
        }

    dur_s = duration_ms / 1000.0
    first = summarize_window([c for c in chunks if c["elapsed_s"] <= 60.0])
    mid_lo = max(0.0, dur_s / 2.0 - 30.0)
    mid_hi = min(dur_s, dur_s / 2.0 + 30.0)
    mid = summarize_window([c for c in chunks if mid_lo <= c["elapsed_s"] <= mid_hi])
    last = summarize_window([c for c in chunks if c["elapsed_s"] >= max(0.0, dur_s - 60.0)])

    gpu_temps = [s["gpu_temperature_c"] for s in samples if s["gpu_temperature_c"] is not None]
    cpu_temps = []
    for s in samples:
        m = re.search(r"\bcpu@(-?\d+(?:\.\d+)?)C", s.get("raw", ""), flags=re.I)
        if m:
            cpu_temps.append(float(m[1]))
    ram_first = [s["ram_used_mib"] for s in samples if s["ram_used_mib"] is not None and s["elapsed_ms"] <= 60_000]
    ram_last = [s["ram_used_mib"] for s in samples if s["ram_used_mib"] is not None and s["elapsed_ms"] >= max(0.0, duration_ms - 60_000)]
    vdd = [s["vdd_in_mw"] for s in samples if s["vdd_in_mw"] is not None]
    energy = rail_energy(samples, duration_ms, len(chunks)) if len(vdd) >= 2 and chunks else None

    report = {
        "backend": backend.health() | ({"power_mode": power} if power is not None else {}),
        "duration_s": round(dur_s, 3),
        "total_chunks": len(chunks),
        "overall": summarize_window(chunks),
        "windows": {
            "first_60s": first,
            "mid_60s": mid,
            "last_60s": last,
            "mean_drift_ms": round(last["mean_ms"] - first["mean_ms"], 4) if (first and last) else None,
            "p95_drift_ms": round(last["p95_ms"] - first["p95_ms"], 4) if (first and last) else None,
        },
        "thermals": {
            "gpu_temp_c": {"min": min(gpu_temps), "mean": round(sum(gpu_temps) / len(gpu_temps), 2), "max": max(gpu_temps)} if gpu_temps else None,
            "cpu_temp_c": {"min": min(cpu_temps), "mean": round(sum(cpu_temps) / len(cpu_temps), 2), "max": max(cpu_temps)} if cpu_temps else None,
            "tegrastats_samples": len(samples),
        },
        "power": {
            "vdd_in_mw": {"min": min(vdd), "mean": round(sum(vdd) / len(vdd), 1), "max": max(vdd)} if vdd else None,
            "board_energy_estimate": energy,
        },
        "memory": {
            "ram_first_60s_peak_mib": max(ram_first) if ram_first else None,
            "ram_last_60s_peak_mib": max(ram_last) if ram_last else None,
            "ram_delta_mib": (max(ram_last) - max(ram_first)) if (ram_first and ram_last) else None,
            "snapshots": snapshots,
        },
    }
    (args.output / "soak.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "soak_chunks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("idx", "sha256", "elapsed_s", "inference_ms", "server_ms"))
        writer.writeheader()
        writer.writerows(chunks)
    print(json.dumps({k: report[k] for k in ("duration_s", "total_chunks", "overall", "windows", "thermals", "power")}, indent=2))
    print("MEM:", json.dumps({k: v for k, v in report["memory"].items() if k != "snapshots"} | {"first_snap": snapshots[0], "last_snap": snapshots[-1]}))


def cmd_serve(args):
    from vla_jetson.libero_service import PolicyServer

    check_power_mode(args.power_mode)
    backend = SmolVLAPlusPolicy(
        args.assets,
        tegrastats=True,
        denoising_steps=args.denoising_steps,
        prune_empty_cameras=args.prune_empty_cameras,
    )
    if args.engines:
        install_plus(
            backend,
            args.engines,
            graph_expert=args.cuda_graph_expert,
            cache_empty_cameras=args.cache_empty_cameras,
        )
    elif args.cache_empty_cameras:
        flow_cls = make_cached_empty_flow_cls()
        backend.policy.model.sample_actions = flow_cls(backend.policy)
        backend.metadata["runtime"] += "-cached-empty"
    with PolicyServer(args.port, backend) as service:
        print(f"Ready on loopback port {service.server_port} runtime={backend.metadata['runtime']}", flush=True)
        service.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--power-mode", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("export")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--observation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prune-empty-cameras", action="store_true")
    p.add_argument("--components", choices=("vision", "prefix", "expert"), nargs="+", default=("vision", "prefix", "expert"))
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("calibrate")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prune-empty-cameras", action="store_true")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("quantize")
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", choices=("selective", "maximum"), default="selective")
    p.add_argument("--components", choices=("vision", "prefix", "expert"), nargs="+", default=("expert",))
    p.set_defaults(func=cmd_quantize)

    p = sub.add_parser("build")
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime", required=True)
    p.add_argument("--prune-empty-cameras", action="store_true")
    p.add_argument("--components", choices=("vision", "prefix", "expert"), nargs="+", default=("vision", "prefix", "expert"))
    p.add_argument("--workspace-mib", type=int, default=512)
    p.add_argument("--fp16-fallback", type=Path)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("benchmark")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--engines", type=Path)
    p.add_argument("--static-flow", action="store_true")
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--prune-empty-cameras", action="store_true")
    p.add_argument("--cache-empty-cameras", action="store_true")
    p.add_argument("--denoising-steps", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--memory-stages", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("soak")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--engines", type=Path)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--prune-empty-cameras", action="store_true")
    p.add_argument("--cache-empty-cameras", action="store_true")
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--duration-seconds", type=int, default=300)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_soak)

    p = sub.add_parser("serve")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--port", type=int, default=8746)
    p.add_argument("--engines", type=Path)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--prune-empty-cameras", action="store_true")
    p.add_argument("--cache-empty-cameras", action="store_true")
    p.add_argument("--denoising_steps", "--denoising-steps", dest="denoising_steps", type=int, default=10)
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
