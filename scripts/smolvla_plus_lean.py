"""Standalone Lean TensorRT 10.3 runtime for lerobot/smolvla_libero_plus.

Eliminates duplicate 906.7 MB model.safetensors weights and drops transformers/lerobot
imports completely at runtime. Subcommands: pack, verify, benchmark, serve.
"""

import argparse
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None
import shutil
import subprocess
import sys
from time import perf_counter, perf_counter_ns, sleep

from vla_jetson.benchmark_metrics import action_error, rail_energy, timing
from vla_jetson.libero_assets import read_inputs
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, PADDED_ACTION_DIM, SIZE, STATE_DIM, validate_prediction
from vla_jetson.smolvla_assets import sha256 as file_sha256
from vla_jetson.tegrastats import Sampler


SOURCE_MODEL = "lerobot/smolvla_libero_plus"
SOURCE_REVISION = "bb424c8a430f"
SOURCE_WEIGHTS_SHA = "a67a056ab0761afa5f5efef8edd45065cef4494735231b7eeeb8328e71fcfb72"
BUNDLE_FORMAT = "smolvla-plus-lean-trt-v1"
HIDDEN_SIZE = 960
EXPERT_HIDDEN_SIZE = 720
MAX_STATE_DIM = 32
LANGUAGE_LENGTH = 48
PAD_TOKEN_ID = 2
PAD_TOKEN = "<|im_end|>"
RESIZE_HW = (512, 512)
NORM_EPS = 1e-8
MIN_PERIOD = 0.004
MAX_PERIOD = 4.0
EMPTY_CAMERAS = 2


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


def resize_with_pad(img, width, height, pad_value=0):
    import torch.nn.functional as F

    cur_h, cur_w = img.shape[2:]
    ratio = max(cur_w / width, cur_h / height)
    resized_h = int(cur_h / ratio)
    resized_w = int(cur_w / ratio)
    resized = F.interpolate(img, size=(resized_h, resized_w), mode="bilinear", align_corners=False)
    pad_h = max(0, int(height - resized_h))
    pad_w = max(0, int(width - resized_w))
    return F.pad(resized, (pad_w, 0, pad_h, 0), value=pad_value)


def make_att_2d_masks(pad_masks, att_masks):
    import torch

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d & pad_2d


def prefix_geometry(padding, marker):
    import torch

    return make_att_2d_masks(padding, marker), padding.int().cumsum(dim=1, dtype=torch.int32) - 1


def expert_geometry(padding, length):
    import torch

    index = torch.arange(length, device=padding.device, dtype=torch.int32)
    left = padding[:, None, :].expand(-1, length, -1)
    causal = (index[None, :] <= index[:, None])[None, :, :].expand(padding.shape[0], -1, -1)
    positions = padding.int().sum(dim=-1, dtype=torch.int32)[:, None] + index[None, :]
    return torch.cat((left, causal), dim=2), positions


def create_time_embeddings(num_steps, dimension, min_period, max_period, device):
    import torch

    times = torch.tensor([1.0 - i / num_steps for i in range(num_steps)], dtype=torch.float32, device=device)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling = (1.0 / period) * 2.0 * math.pi
    sin_input = scaling[None, :] * times[:, None]
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return tuple(pos_emb.half().split(1))


def bundle_storage(bundle: Path, manifest: dict):
    files = {}
    total = 0
    for key in ("weights_file", "tokenizer_file"):
        name = manifest[key]
        size = (bundle / name).stat().st_size
        files[name] = size
        total += size
    engine_bytes = 0
    for spec in manifest["components"].values():
        name = spec["file"]
        size = (bundle / name).stat().st_size
        files[name] = size
        engine_bytes += size
        total += size
    manifest_bytes = (bundle / "lean_manifest.json").stat().st_size
    files["lean_manifest.json"] = manifest_bytes
    total += manifest_bytes
    return {
        "files": files,
        "non_trt_bytes": files[manifest["weights_file"]] + files[manifest["tokenizer_file"]] + manifest_bytes,
        "engine_bytes": engine_bytes,
        "deployable_bytes": total,
    }


class LeanSmolVLAPlusPolicy:
    """Zero-transformers, zero-lerobot TensorRT 10.3 policy runtime."""

    def __init__(self, bundle: Path, *, tegrastats: bool = False, denoising_steps: int = 5,
                 graph_expert: bool = True, embed_on_cuda: bool = False):
        t0 = perf_counter()
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from vla_jetson.libero_trt import CapturedCall, Engine

        if not torch.cuda.is_available():
            raise RuntimeError("Lean TRT runtime requires CUDA")
        if not 1 <= denoising_steps <= 10:
            raise ValueError("Denoising steps must be in 1..10")

        bundle = bundle.resolve()
        manifest_path = bundle / "lean_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != BUNDLE_FORMAT or manifest.get("source_weights_sha256") != SOURCE_WEIGHTS_SHA:
            raise ValueError("Incompatible lean bundle manifest")

        weights_path = bundle / manifest["weights_file"]
        tok_path = bundle / manifest["tokenizer_file"]
        if file_sha256(weights_path) != manifest["weights_sha256"]:
            raise ValueError("lean_weights.safetensors SHA-256 mismatch")
        if file_sha256(tok_path) != manifest["tokenizer_sha256"]:
            raise ValueError("tokenizer.json SHA-256 mismatch")

        self.torch = torch
        self.bundle = bundle
        self.manifest = manifest
        self.denoising_steps = denoising_steps
        self.graph_expert = graph_expert
        self.embed_on_cuda = embed_on_cuda
        self.use_tegrastats = tegrastats
        self.monitor = None
        self.sampler = None
        self.calls = 0

        # Minimal non-TRT tensors only (~94.7 MB).
        tensors = load_file(str(weights_path), device="cpu")
        embed_dev = "cuda" if embed_on_cuda else "cpu"
        self.embed_tokens = tensors["embed_tokens"].to(device=embed_dev, dtype=torch.float16).contiguous()
        self.state_proj_weight = tensors["state_proj_weight"].to(device="cuda", dtype=torch.float16).contiguous()
        self.state_proj_bias = tensors["state_proj_bias"].to(device="cuda", dtype=torch.float16).contiguous()
        self.state_mean = tensors["state_mean"].to(device="cpu", dtype=torch.float32)
        self.state_std_eps = tensors["state_std"].to(device="cpu", dtype=torch.float32) + manifest["norm_eps"]
        self.action_mean = tensors["action_mean"].to(device="cpu", dtype=torch.float32)
        self.action_std_eps = tensors["action_std"].to(device="cpu", dtype=torch.float32) + manifest["norm_eps"]
        self.weights_load_s = perf_counter() - t0

        t_tok = perf_counter()
        tokenizer = Tokenizer.from_file(str(tok_path))
        tokenizer.enable_truncation(max_length=manifest["max_length"])
        tokenizer.enable_padding(
            direction="right",
            pad_id=manifest["pad_id"],
            pad_token=manifest["pad_token"],
            length=manifest["max_length"],
        )
        self.tokenizer = tokenizer
        self.tok_load_s = perf_counter() - t_tok

        t_eng = perf_counter()
        self.engines = {
            name: Engine(bundle / spec["file"], spec["inputs"], spec["outputs"], spec["engine_sha256"])
            for name, spec in manifest["components"].items()
        }
        self.engine_load_s = perf_counter() - t_eng

        # Precompute constant embeddings and masks.
        self.emb_scale = torch.tensor(math.sqrt(manifest["hidden_size"]), dtype=torch.float16, device="cuda")
        self.emb_scale_f = math.sqrt(manifest["hidden_size"])
        self.times = create_time_embeddings(
            denoising_steps,
            manifest["expert_hidden_size"],
            manifest["min_period"],
            manifest["max_period"],
            torch.device("cuda"),
        )
        self.dt = -1.0 / len(self.times)
        empty_pixels = torch.full((1, 3, *RESIZE_HW), -1.0, dtype=torch.float16, device="cuda")
        with torch.inference_mode():
            empty_raw = self.engines["vision"](empty_pixels)[0]
            self.empty_cam_emb = (empty_raw * self.emb_scale).detach().clone()
        torch.cuda.synchronize()

        self.real_img_mask = torch.ones((1, self.empty_cam_emb.shape[1]), dtype=torch.bool, device="cuda")
        self.empty_img_mask = torch.zeros((1, self.empty_cam_emb.shape[1]), dtype=torch.bool, device="cuda")
        self.state_mask = torch.ones((1, 1), dtype=torch.bool, device="cuda")
        img_tokens_total = 4 * self.empty_cam_emb.shape[1]
        self.att_mask = torch.tensor(
            [[0] * (img_tokens_total + manifest["max_length"]) + [1]],
            dtype=torch.bool,
            device="cuda",
        )
        self.last_task = None
        self.last_lang_cache = None

        self.integrator = CapturedCall(self.integrate) if graph_expert else self.integrate
        self.cold_load_seconds = perf_counter() - t0
        self.runtime = f"{manifest['engine_runtime']}-lean" + ("-graph-expert" if graph_expert else "")

        self.metadata = {
            "protocol": 1,
            "model": SOURCE_MODEL,
            "revision": SOURCE_REVISION,
            "weights_sha256": SOURCE_WEIGHTS_SHA,
            "bundle_format": BUNDLE_FORMAT,
            "runtime": self.runtime,
            "requested_precision": manifest["engine_runtime"],
            "denoising_steps": denoising_steps,
            "graph_expert": graph_expert,
            "embed_on_cuda": embed_on_cuda,
            "trt_components": list(self.engines),
            "lerobot_imported": "lerobot" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
            "cold_load_seconds": round(self.cold_load_seconds, 3),
            "weights_load_seconds": round(self.weights_load_s, 3),
            "engine_load_seconds": round(self.engine_load_s, 3),
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "python": os.sys.version.split()[0],
        }
        if tegrastats:
            self.metadata["power_mode"] = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()

    def health(self):
        return self.metadata | {
            "lerobot_imported": "lerobot" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
        }

    def integrate(self, noise, allowed, positions, *cache):
        for time_emb in self.times:
            (velocity,) = self.engines["expert"](noise, time_emb, allowed, positions, *cache)
            noise = noise + self.dt * velocity
        return noise

    def _encode_task(self, task: str):
        if task == self.last_task and self.last_lang_cache is not None:
            return self.last_lang_cache
        torch = self.torch
        import torch.nn.functional as F

        text = task if task.endswith("\n") else task + "\n"
        enc = self.tokenizer.encode(text)
        ids = torch.tensor([enc.ids], dtype=torch.long, device=self.embed_tokens.device)
        mask = torch.tensor([enc.attention_mask], dtype=torch.bool, device="cuda")
        emb = (F.embedding(ids, self.embed_tokens).to("cuda") * self.emb_scale_f).contiguous()
        self.last_task = task
        self.last_lang_cache = (emb, mask)
        return self.last_lang_cache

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

    def predict(self, observation):
        start = perf_counter_ns()
        torch = self.torch
        import torch.nn.functional as F

        with torch.inference_mode():
            lang_emb, lang_mask = self._encode_task(observation.task)
            state_cpu = (torch.tensor(observation.state, dtype=torch.float32) - self.state_mean) / self.state_std_eps
            state_pad = torch.zeros((1, self.manifest["max_state_dim"]), dtype=torch.float16, device="cuda")
            state_pad[0, :STATE_DIM] = state_cpu.to(device="cuda", dtype=torch.float16)

            imgs = []
            for rgb in observation.images:
                pixels = torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
                img = pixels.permute(2, 0, 1).contiguous().float().div_(255).unsqueeze(0).to("cuda")
                img = resize_with_pad(img, *RESIZE_HW, pad_value=0) * 2.0 - 1.0
                imgs.append(img.half().contiguous())

            noise = torch.frombuffer(bytearray(observation.noise), dtype=torch.float32).reshape(
                1, HORIZON, PADDED_ACTION_DIM
            ).to("cuda")

            torch.cuda.synchronize()
            model_start = perf_counter_ns()

            vision = self.engines["vision"]
            emb0 = vision(imgs[0])[0] * self.emb_scale
            emb1 = vision(imgs[1])[0] * self.emb_scale
            state_emb = F.linear(state_pad, self.state_proj_weight, self.state_proj_bias).unsqueeze(1)

            prefix_emb = torch.cat((emb0, emb1, self.empty_cam_emb, self.empty_cam_emb, lang_emb, state_emb), dim=1)
            pad_masks = torch.cat(
                (self.real_img_mask, self.real_img_mask, self.empty_img_mask, self.empty_img_mask, lang_mask, self.state_mask),
                dim=1,
            )
            allowed, positions = prefix_geometry(pad_masks, self.att_mask)
            cache = self.engines["prefix"](prefix_emb, allowed, positions)
            exp_allowed, exp_positions = expert_geometry(pad_masks, noise.shape[1])
            chunk = self.integrator(noise, exp_allowed, exp_positions, *cache)

            torch.cuda.synchronize()
            inference_ms = elapsed_ms(model_start)
            post_start = perf_counter_ns()
            actions = chunk[0, :, :ACTION_DIM].detach().to(device="cpu", dtype=torch.float32)
            actions = actions * self.action_std_eps + self.action_mean
            result = {
                "step": observation.step,
                "noise_sha256": sha256(observation.noise).hexdigest(),
                "actions": actions.tolist(),
                "inference_ms": inference_ms,
                "prepare_ms": (model_start - start) / 1e6,
                "post_ms": elapsed_ms(post_start),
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

    def release(self):
        from vla_jetson.libero_trt import CapturedCall

        if isinstance(self.integrator, CapturedCall) and self.integrator.graph is not None:
            self.integrator.graph.reset()
        self.integrator = None
        for engine in self.engines.values():
            engine.context = None
            engine.engine = None
            engine.runtime = None
            engine.logger = None
        self.engines.clear()


def cmd_pack(args):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    assets = args.assets.resolve()
    model_path = assets / "model/model.safetensors"
    if file_sha256(model_path) != SOURCE_WEIGHTS_SHA:
        raise ValueError("Source model.safetensors SHA-256 mismatch")

    engines_path = args.engines.resolve()
    eng_manifest = json.loads(engines_path.read_text(encoding="utf-8"))
    if eng_manifest["weights_sha256"] != SOURCE_WEIGHTS_SHA:
        raise ValueError("Engine manifest SHA-256 mismatch")

    args.output.mkdir(parents=True, exist_ok=True)
    with safe_open(str(model_path), framework="pt", device="cpu") as sf:
        embed_tokens = sf.get_tensor("model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight").to(torch.float16).contiguous()
        state_proj_w = sf.get_tensor("model.state_proj.weight").to(torch.float16).contiguous()
        state_proj_b = sf.get_tensor("model.state_proj.bias").to(torch.float16).contiguous()

    stats = load_file(str(assets / "model/policy_preprocessor_step_5_normalizer_processor.safetensors"), device="cpu")
    lean_tensors = {
        "embed_tokens": embed_tokens,
        "state_proj_weight": state_proj_w,
        "state_proj_bias": state_proj_b,
        "state_mean": stats["observation.state.mean"].to(torch.float32).contiguous(),
        "state_std": stats["observation.state.std"].to(torch.float32).contiguous(),
        "action_mean": stats["action.mean"].to(torch.float32).contiguous(),
        "action_std": stats["action.std"].to(torch.float32).contiguous(),
    }
    weights_out = args.output / "lean_weights.safetensors"
    save_file(lean_tensors, str(weights_out))

    tok_src = assets / "backbone/tokenizer.json"
    tok_out = args.output / "tokenizer.json"
    shutil.copyfile(tok_src, tok_out)

    components = {}
    for name, spec in eng_manifest["components"].items():
        src = (engines_path.parent / spec["file"]).resolve()
        dst = args.output / f"{name}.plan"
        shutil.copyfile(src, dst)
        actual_sha = file_sha256(dst)
        if actual_sha != spec["engine_sha256"]:
            raise ValueError(f"Copied engine digest mismatch for {name}")
        components[name] = {
            "file": dst.name,
            "inputs": spec["inputs"],
            "outputs": spec["outputs"],
            "engine_sha256": actual_sha,
            "plan_bytes": dst.stat().st_size,
            "device_memory_bytes": spec.get("device_memory_bytes"),
        }

    manifest = {
        "format": BUNDLE_FORMAT,
        "source_model": SOURCE_MODEL,
        "source_revision": SOURCE_REVISION,
        "source_weights_sha256": SOURCE_WEIGHTS_SHA,
        "engine_runtime": eng_manifest["runtime"],
        "tensorrt": eng_manifest.get("tensorrt"),
        "weights_file": weights_out.name,
        "weights_sha256": file_sha256(weights_out),
        "weights_bytes": weights_out.stat().st_size,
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
        "empty_cameras": EMPTY_CAMERAS,
        "norm_eps": NORM_EPS,
        "min_period": MIN_PERIOD,
        "max_period": MAX_PERIOD,
        "components": components,
    }
    manifest_out = args.output / "lean_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    storage = bundle_storage(args.output, manifest)
    print(json.dumps({"bundle": str(args.output), "storage": storage}, indent=2))


def cmd_verify(args):
    check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    ref_data = json.loads(args.reference.read_text(encoding="utf-8"))
    ref_by_sha = {row["sha256"]: row["actions"] for row in ref_data["measurements"]}
    if set(ref_by_sha) != {meta["sha256"] for meta, _ in entries}:
        raise ValueError("Reference and validation observations mismatch")

    backend = LeanSmolVLAPlusPolicy(
        args.bundle,
        denoising_steps=args.denoising_steps,
        graph_expert=args.cuda_graph_expert,
        embed_on_cuda=args.embed_on_cuda,
    )
    for _ in range(args.warmups):
        backend.predict(entries[0][1])

    drifts = []
    first_drifts = []
    max_abs_list = []
    inf_ms = []
    for meta, obs in entries:
        row = backend.predict(obs)
        ref = ref_by_sha[meta["sha256"]]
        drifts.append(action_error(row["actions"], ref)["mae"])
        first_drifts.append(action_error(row["actions"][:1], ref[:1])["mae"])
        max_abs_list.append(max_abs_error(row["actions"], ref))
        inf_ms.append(row["inference_ms"])

    report = {
        "backend": backend.health(),
        "reference": str(args.reference),
        "n_inputs": len(entries),
        "inference": timing(inf_ms),
        "chunk_mae_mean": sum(drifts) / len(drifts),
        "chunk_mae_max": max(drifts),
        "chunk_max_abs": max(max_abs_list),
        "first_action_mae_max": max(first_drifts),
        "pass": max(max_abs_list) <= 1e-3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    backend.release()
    if not report["pass"]:
        raise SystemExit(1)


def cmd_benchmark(args):
    from contextlib import ExitStack
    from vla_jetson.phase65_memory import process_memory

    if args.repeat < 1 or args.warmups < 1:
        raise ValueError("Benchmark requires repeat >= 1 and warmups >= 1")
    power = check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    baseline = {}
    if args.baseline:
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = {row["sha256"]: row["actions"] for row in saved["measurements"]}
        if set(baseline) != {meta["sha256"] for meta, _ in entries}:
            raise ValueError("Candidate and baseline observations must match")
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
            backend = LeanSmolVLAPlusPolicy(
                args.bundle,
                tegrastats=not args.memory_stages,
                denoising_steps=args.denoising_steps,
                graph_expert=args.cuda_graph_expert,
                embed_on_cuda=args.embed_on_cuda,
            )
        with stage("engine_load"):
            pass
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
            finally:
                resources = backend.stop_episode()
        end_rss = process_memory()

    report = {
        "backend": backend.health() | ({"power_mode": power} if power is not None else {}),
        "warmups": args.warmups,
        "repeat": args.repeat,
        "storage": bundle_storage(args.bundle, backend.manifest),
        "measurements": rows,
        "inference": timing([r["inference_ms"] for r in rows]),
        "backend_call": timing([r["server_ms"] for r in rows]),
        "resources": resources,
        "end_process_memory": end_rss,
    }
    if args.memory_stages:
        report["memory_stages"] = memory_stages.report()
    if baseline:
        report["drift_summary"] = {
            "chunk_mae_mean": sum(r["chunk_drift"]["mae"] for r in rows) / len(rows),
            "chunk_mae_max": max(r["chunk_drift"]["mae"] for r in rows),
            "chunk_max_abs": max(r["chunk_drift"]["max_abs"] for r in rows),
            "first_action_mae_mean": sum(r["first_action_drift"]["mae"] for r in rows) / len(rows),
        }

    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "chunks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sha256", "repeat", "inference_ms", "server_ms", "prepare_ms", "post_ms"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "runtime": report["backend"]["runtime"],
        "cold_load_seconds": report["backend"]["cold_load_seconds"],
        "lerobot_imported": report["backend"]["lerobot_imported"],
        "transformers_imported": report["backend"]["transformers_imported"],
        "deployable_gb": round(report["storage"]["deployable_bytes"] / 1e9, 3),
        "inference": report["inference"],
        "energy": report["resources"].get("board_energy_estimate"),
        "cuda_peak_alloc_mib": round(report["resources"]["cuda_peak_allocated_bytes"] / 1048576, 1),
        "cuda_peak_res_mib": round(report["resources"]["cuda_peak_reserved_bytes"] / 1048576, 1),
        "vm_rss_mib": round(end_rss.get("VmRSS", 0) / 1048576, 1),
        "drift_summary": report.get("drift_summary"),
    }, indent=2))
    backend.release()


def cmd_serve(args):
    from vla_jetson.libero_service import PolicyServer

    check_power_mode(args.power_mode)
    backend = LeanSmolVLAPlusPolicy(
        args.bundle,
        tegrastats=True,
        denoising_steps=args.denoising_steps,
        graph_expert=args.cuda_graph_expert,
        embed_on_cuda=args.embed_on_cuda,
    )
    with PolicyServer(args.port, backend) as service:
        print(f"Ready on loopback port {service.server_port} runtime={backend.runtime} cold_load={backend.cold_load_seconds:.2f}s", flush=True)
        service.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--engines", type=Path, default=Path("artifacts/smolvla-plus/trt-selective/engines.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/smolvla-plus/lean-selective"))
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("verify")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/lean-selective"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--reference", type=Path, default=Path("artifacts/smolvla-plus/bench/trt-selective-graph-5/benchmark.json"))
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--embed-on-cuda", action="store_true")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--power-mode", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("benchmark")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/lean-selective"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--embed-on-cuda", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--memory-stages", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("serve")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/lean-selective"))
    p.add_argument("--port", type=int, default=8746)
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--embed-on-cuda", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
