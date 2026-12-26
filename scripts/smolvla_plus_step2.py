"""Step 2 deep optimization pipeline for lerobot/smolvla_libero_plus Lean TRT runtime.

Subcommands: profile, calibrate-ch, export-b2, quantize-deep, build, pack-b2, benchmark, serve.
Reuses vla_jetson and Lean runtime primitives without modifying Phase 1-9 or Step 1 files.
"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from time import perf_counter, perf_counter_ns, sleep
from unittest.mock import patch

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
    SOURCE_MODEL,
    SOURCE_REVISION,
    SOURCE_WEIGHTS_SHA,
    bundle_storage,
    check_power_mode,
    create_time_embeddings,
    elapsed_ms,
    expert_geometry,
    max_abs_error,
    prefix_geometry,
    resize_with_pad,
)
from vla_jetson.benchmark_metrics import action_error, rail_energy, timing
from vla_jetson.libero_assets import read_inputs
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, PADDED_ACTION_DIM, SIZE, STATE_DIM, Observation, validate_prediction
from vla_jetson.smolvla_assets import sha256 as file_sha256
from vla_jetson.tegrastats import Sampler


def count_trt_int8(layers_path: Path):
    data = json.loads(layers_path.read_text(encoding="utf-8"))
    layers = data.get("Layers", data)
    int8 = [layer for layer in layers if "int8" in json.dumps(layer).lower()]
    return {"total_layers": len(layers), "int8_layers": len(int8)}


class LeanB2SmolVLAPlusPolicy:
    """Standalone Lean TRT runtime supporting both vision_batch=1 and vision_batch=2."""

    def __init__(self, bundle: Path, *, tegrastats: bool = False, denoising_steps: int = 5,
                 graph_expert: bool = True):
        t0 = perf_counter()
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from vla_jetson.libero_trt import CapturedCall, Engine

        if not torch.cuda.is_available():
            raise RuntimeError("Step 2 Lean TRT runtime requires CUDA")
        if not 1 <= denoising_steps <= 10:
            raise ValueError("Denoising steps must be in 1..10")

        bundle = bundle.resolve()
        manifest = json.loads((bundle / "lean_manifest.json").read_text(encoding="utf-8"))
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
        self.vision_batch = int(manifest.get("vision_batch", 1))
        if self.vision_batch not in (1, 2):
            raise ValueError(f"Unsupported vision_batch: {self.vision_batch}")
        self.denoising_steps = denoising_steps
        self.graph_expert = graph_expert
        self.use_tegrastats = tegrastats
        self.monitor = None
        self.sampler = None
        self.calls = 0

        tensors = load_file(str(weights_path), device="cpu")
        self.embed_tokens = tensors["embed_tokens"].to(device="cpu", dtype=torch.float16).contiguous()
        self.state_proj_weight = tensors["state_proj_weight"].to(device="cuda", dtype=torch.float16).contiguous()
        self.state_proj_bias = tensors["state_proj_bias"].to(device="cuda", dtype=torch.float16).contiguous()
        self.state_mean = tensors["state_mean"].to(device="cpu", dtype=torch.float32)
        self.state_std_eps = tensors["state_std"].to(device="cpu", dtype=torch.float32) + manifest["norm_eps"]
        self.action_mean = tensors["action_mean"].to(device="cpu", dtype=torch.float32)
        self.action_std_eps = tensors["action_std"].to(device="cpu", dtype=torch.float32) + manifest["norm_eps"]
        self.weights_load_s = perf_counter() - t0

        tokenizer = Tokenizer.from_file(str(tok_path))
        tokenizer.enable_truncation(max_length=manifest["max_length"])
        tokenizer.enable_padding(
            direction="right",
            pad_id=manifest["pad_id"],
            pad_token=manifest["pad_token"],
            length=manifest["max_length"],
        )
        self.tokenizer = tokenizer

        t_eng = perf_counter()
        self.engines = {
            name: Engine(bundle / spec["file"], spec["inputs"], spec["outputs"], spec["engine_sha256"])
            for name, spec in manifest["components"].items()
        }
        self.engine_load_s = perf_counter() - t_eng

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
        empty_pixels = torch.full((self.vision_batch, 3, *RESIZE_HW), -1.0, dtype=torch.float16, device="cuda")
        with torch.inference_mode():
            empty_raw = self.engines["vision"](empty_pixels)[0][:1]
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
        label = manifest.get("label") or manifest["engine_runtime"]
        self.runtime = f"{label}-b{self.vision_batch}-lean" + ("-graph-expert" if graph_expert else "")

        self.metadata = {
            "protocol": 1,
            "model": SOURCE_MODEL,
            "revision": SOURCE_REVISION,
            "weights_sha256": SOURCE_WEIGHTS_SHA,
            "bundle_format": BUNDLE_FORMAT,
            "runtime": self.runtime,
            "vision_batch": self.vision_batch,
            "denoising_steps": denoising_steps,
            "graph_expert": graph_expert,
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
        ids = torch.tensor([enc.ids], dtype=torch.long, device="cpu")
        mask = torch.tensor([enc.attention_mask], dtype=torch.bool, device="cuda")
        emb = (F.embedding(ids, self.embed_tokens).to("cuda") * self.emb_scale_f).contiguous()
        self.last_task = task
        self.last_lang_cache = (emb, mask)
        return self.last_lang_cache

    def _prep_inputs(self, observation):
        torch = self.torch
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
        return imgs, lang_emb, lang_mask, state_pad, noise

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
            imgs, lang_emb, lang_mask, state_pad, noise = self._prep_inputs(observation)
            torch.cuda.synchronize()
            model_start = perf_counter_ns()

            vision = self.engines["vision"]
            if self.vision_batch == 2:
                both = vision(torch.cat((imgs[0], imgs[1]), dim=0).contiguous())[0]
                emb0 = both[0:1] * self.emb_scale
                emb1 = both[1:2] * self.emb_scale
            else:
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


def cmd_profile(args):
    import torch
    import torch.nn.functional as F

    check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    backend = LeanB2SmolVLAPlusPolicy(args.bundle, denoising_steps=args.denoising_steps, graph_expert=args.cuda_graph_expert)
    for _ in range(args.warmups):
        backend.predict(entries[0][1])

    stage_names = ("vision_cam0", "vision_cam1", "prefix_prep", "prefix_trt", "expert_graph_5st", "total_gpu")
    if backend.vision_batch == 2:
        stage_names = ("vision_b2", "prefix_prep", "prefix_trt", "expert_graph_5st", "total_gpu")
    buckets = {k: [] for k in stage_names}
    prep_cpu = []
    post_cpu = []

    with torch.inference_mode():
        for _ in range(args.repeat):
            for _, obs in entries:
                t0 = perf_counter_ns()
                imgs, lang_emb, lang_mask, state_pad, noise = backend._prep_inputs(obs)
                torch.cuda.synchronize()
                t1 = perf_counter_ns()
                prep_cpu.append((t1 - t0) / 1e6)

                ev = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for k in stage_names}
                ev["total_gpu"][0].record()
                vision = backend.engines["vision"]
                if backend.vision_batch == 2:
                    ev["vision_b2"][0].record()
                    both = vision(torch.cat((imgs[0], imgs[1]), dim=0).contiguous())[0]
                    emb0 = both[0:1] * backend.emb_scale
                    emb1 = both[1:2] * backend.emb_scale
                    ev["vision_b2"][1].record()
                else:
                    ev["vision_cam0"][0].record()
                    emb0 = vision(imgs[0])[0] * backend.emb_scale
                    ev["vision_cam0"][1].record()
                    ev["vision_cam1"][0].record()
                    emb1 = vision(imgs[1])[0] * backend.emb_scale
                    ev["vision_cam1"][1].record()

                ev["prefix_prep"][0].record()
                state_emb = F.linear(state_pad, backend.state_proj_weight, backend.state_proj_bias).unsqueeze(1)
                prefix_emb = torch.cat((emb0, emb1, backend.empty_cam_emb, backend.empty_cam_emb, lang_emb, state_emb), dim=1)
                pad_masks = torch.cat(
                    (backend.real_img_mask, backend.real_img_mask, backend.empty_img_mask, backend.empty_img_mask, lang_mask, backend.state_mask),
                    dim=1,
                )
                allowed, positions = prefix_geometry(pad_masks, backend.att_mask)
                ev["prefix_prep"][1].record()

                ev["prefix_trt"][0].record()
                cache = backend.engines["prefix"](prefix_emb, allowed, positions)
                ev["prefix_trt"][1].record()

                ev["expert_graph_5st"][0].record()
                exp_allowed, exp_positions = expert_geometry(pad_masks, noise.shape[1])
                chunk = backend.integrator(noise, exp_allowed, exp_positions, *cache)
                ev["expert_graph_5st"][1].record()
                ev["total_gpu"][1].record()

                torch.cuda.synchronize()
                t2 = perf_counter_ns()
                actions = chunk[0, :, :ACTION_DIM].detach().to(device="cpu", dtype=torch.float32)
                _ = actions * backend.action_std_eps + backend.action_mean
                post_cpu.append(elapsed_ms(t2))

                for k in stage_names:
                    buckets[k].append(ev[k][0].elapsed_time(ev[k][1]))

    total_mean = sum(buckets["total_gpu"]) / len(buckets["total_gpu"])
    summary = {
        "bundle": str(args.bundle),
        "runtime": backend.runtime,
        "vision_batch": backend.vision_batch,
        "n_chunks": len(buckets["total_gpu"]),
        "stages": {
            k: timing(v) | {"share_pct": round(100.0 * (sum(v) / len(v)) / total_mean, 1)}
            for k, v in buckets.items()
        },
        "prep_cpu": timing(prep_cpu),
        "post_cpu": timing(post_cpu),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    backend.release()


def cmd_calibrate_ch(args):
    import torch
    from torch import nn
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from scripts.smolvla_plus_trt import PLUS_WEIGHTS_SHA, SmolVLAPlusPolicy
    from vla_jetson.libero_trt import Flow

    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend = SmolVLAPlusPolicy(args.assets, denoising_steps=10)
    maxima = {}
    ch_maxima = {}
    samples = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        flow = Flow(backend.policy)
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
            for entry, observation in read_inputs(args.inputs, "calibration"):
                batch, noise = backend.prepare(observation)
                images, masks = backend.policy.prepare_images(batch)
                state = backend.policy.prepare_state(batch)
                flow(images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state, noise=noise)
                samples.append(entry)

    payload = {
        "weights_sha256": PLUS_WEIGHTS_SHA,
        "samples": samples,
        "activation_absmax": {k: float(v.item()) for k, v in maxima.items()},
        "channel_absmax": {k: [float(x) for x in v.cpu().tolist()] for k, v in ch_maxima.items()},
    }
    args.output.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Calibrated {len(maxima)} vision/prefix linear layers across {len(samples)} calibration samples", flush=True)


@contextmanager
def fixed_vision_positions_b2(module, example):
    embedding = module.flow.vlm_with_expert.get_vlm_model().vision_model.embeddings
    positions = []
    with embedding.position_embedding.register_forward_pre_hook(lambda _, args: positions.append(args[0].clone())):
        expected = module(example)
    (ids,) = positions

    def fixed(pixel_values, patch_attention_mask):
        patches = embedding.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        return patches + embedding.position_embedding(ids)

    with patch.object(embedding, "forward", fixed):
        torch_out = module(example)
        import torch
        torch.testing.assert_close(torch_out, expected, rtol=0, atol=0)
        yield


def cmd_export_b2(args):
    import torch
    from scripts.smolvla_plus_trt import PLUS_WEIGHTS_SHA, SmolVLAPlusPolicy
    from vla_jetson.libero_trt import Flow

    args.output.mkdir(parents=True, exist_ok=True)
    backend = SmolVLAPlusPolicy(args.assets, denoising_steps=10)
    obs = Observation.decode(args.observation.read_bytes())
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        batch, _ = backend.prepare(obs)
        images, _ = backend.policy.prepare_images(batch)
        example = torch.cat((images[0].half(), images[1].half()), dim=0).contiguous()
        assert tuple(example.shape) == (2, 3, *RESIZE_HW), example.shape
        flow = Flow(backend.policy)
        module = flow.vision
        path = args.output / "vision_b2.onnx"
        print(f"Exporting vision_b2: {tuple(example.shape)}", flush=True)
        with fixed_vision_positions_b2(module, example):
            torch.onnx.export(
                module,
                (example,),
                str(path),
                opset_version=19,
                input_names=["pixels"],
                output_names=["image_embedding"],
                do_constant_folding=False,
                dynamo=False,
            )
        spec = {
            "inputs": ["pixels"],
            "outputs": ["image_embedding"],
            "input_shapes": [list(example.shape)],
            "checkpoint": PLUS_WEIGHTS_SHA,
            "vision_batch": 2,
            "opset": 19,
        }
        (args.output / "vision_b2.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


def quantize_deep_model(model, mode, absmax_map, ch_absmax_map, *, threshold=50.0, alpha=0.5):
    import numpy as np
    from onnx import helper, numpy_helper
    from scripts.quantize_phase6 import per_output_rows, weight_source

    graph = model.graph
    producers = {output: node for node in graph.node for output in node.output}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    nodes, quantized, skipped = [], [], []
    fp16_tiny = float(np.finfo(np.float16).tiny)

    for node in graph.node:
        if node.op_type != "MatMul":
            nodes.append(node)
            continue
        source = weight_source(producers, initializers, node.input[1])
        if source is None:
            nodes.append(node)
            continue
        tensor, transposed, name = source
        sensitive = ("vision_model" not in name and "text_model" not in name) or "connector" in name or "embed_tokens" in name or "lm_head" in name
        if sensitive or min(tensor.dims) < 64 or not transposed or name not in absmax_map:
            skipped.append({"module": name, "reason": "policy/shape/missing"})
            nodes.append(node)
            continue
        amax = float(absmax_map[name])
        if not np.isfinite(amax) or amax <= 0:
            skipped.append({"module": name, "reason": "non-finite/zero"})
            nodes.append(node)
            continue

        if mode == "outlier-skip":
            if amax > threshold:
                skipped.append({"module": name, "reason": f"outlier absmax={amax:.2f} > {threshold}"})
                nodes.append(node)
                continue
            alias = f"step2_q{len(quantized):03}"
            codes, scales = per_output_rows(numpy_helper.to_array(tensor))
            a_scale = np.asarray(max(amax / 127.0, fp16_tiny), dtype=np.float16)
            consts = {
                "w8": codes.T.copy(),
                "wscale": scales,
                "wzero": np.zeros(scales.shape, dtype=np.int8),
                "ascale": a_scale,
                "azero": np.asarray(0, dtype=np.int8),
            }
            graph.initializer.extend(numpy_helper.from_array(v, f"{alias}_{k}") for k, v in consts.items())
            nodes.extend((
                helper.make_node("QuantizeLinear", [node.input[0], f"{alias}_ascale", f"{alias}_azero"],
                                 [f"{alias}_a_i8"], name=f"{alias}_aq"),
                helper.make_node("DequantizeLinear", [f"{alias}_a_i8", f"{alias}_ascale", f"{alias}_azero"],
                                 [f"{alias}_a_fp16"], name=f"{alias}_adq"),
                helper.make_node("DequantizeLinear", [f"{alias}_w8", f"{alias}_wscale", f"{alias}_wzero"],
                                 [f"{alias}_w_fp16"], name=f"{alias}_wdq", axis=1),
            ))
            node.input[0] = f"{alias}_a_fp16"
            node.input[1] = f"{alias}_w_fp16"
            nodes.append(node)
            quantized.append({"module": name, "mode": mode, "absmax": amax})
        else:
            # SmoothQuant: X_s = X * (1/s), W_s = W * s
            w_f32 = numpy_helper.to_array(tensor).astype(np.float32)  # [out, in]
            a_ch = np.asarray(ch_absmax_map[name], dtype=np.float32)
            w_ch = np.max(np.abs(w_f32), axis=0)
            if a_ch.shape != w_ch.shape:
                skipped.append({"module": name, "reason": "channel shape mismatch"})
                nodes.append(node)
                continue
            s_raw = np.power(np.maximum(a_ch, 1e-6), alpha) / np.power(np.maximum(w_ch, 1e-6), 1.0 - alpha)
            s = np.where(a_ch > 0, np.clip(s_raw, 1e-2, 1e2), 1.0).astype(np.float32)
            inv_s = (1.0 / s).astype(np.float16)
            w_smooth = w_f32 * s[None, :]
            a_smooth_max = float(np.max(a_ch / s))
            if not np.isfinite(a_smooth_max) or a_smooth_max <= 0:
                skipped.append({"module": name, "reason": "non-finite smoothed max"})
                nodes.append(node)
                continue

            alias = f"step2_sq{len(quantized):03}"
            codes, scales = per_output_rows(w_smooth)
            a_scale = np.asarray(max(a_smooth_max / 127.0, fp16_tiny), dtype=np.float16)
            consts = {
                "inv_s": inv_s,
                "w8": codes.T.copy(),
                "wscale": scales,
                "wzero": np.zeros(scales.shape, dtype=np.int8),
                "ascale": a_scale,
                "azero": np.asarray(0, dtype=np.int8),
            }
            graph.initializer.extend(numpy_helper.from_array(v, f"{alias}_{k}") for k, v in consts.items())
            nodes.extend((
                helper.make_node("Mul", [node.input[0], f"{alias}_inv_s"],
                                 [f"{alias}_a_smooth"], name=f"{alias}_smooth"),
                helper.make_node("QuantizeLinear", [f"{alias}_a_smooth", f"{alias}_ascale", f"{alias}_azero"],
                                 [f"{alias}_a_i8"], name=f"{alias}_aq"),
                helper.make_node("DequantizeLinear", [f"{alias}_a_i8", f"{alias}_ascale", f"{alias}_azero"],
                                 [f"{alias}_a_fp16"], name=f"{alias}_adq"),
                helper.make_node("DequantizeLinear", [f"{alias}_w8", f"{alias}_wscale", f"{alias}_wzero"],
                                 [f"{alias}_w_fp16"], name=f"{alias}_wdq", axis=1),
            ))
            node.input[0] = f"{alias}_a_fp16"
            node.input[1] = f"{alias}_w_fp16"
            nodes.append(node)
            quantized.append({"module": name, "mode": mode, "absmax_before": amax, "absmax_after": a_smooth_max})

    del graph.node[:]
    graph.node.extend(nodes)
    return {"requested": quantized, "skipped": skipped}


def cmd_quantize_deep(args):
    import onnx

    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    if cal["weights_sha256"] != SOURCE_WEIGHTS_SHA:
        raise ValueError("Calibration checkpoint mismatch")
    model = onnx.load(str(args.onnx))
    receipt = quantize_deep_model(
        model, args.mode, cal["activation_absmax"], cal["channel_absmax"],
        threshold=args.threshold, alpha=args.alpha,
    )
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    spec = json.loads(args.onnx.with_suffix(".json").read_text(encoding="utf-8"))
    spec["qdq"] = {"mode": args.mode, "threshold": args.threshold, "alpha": args.alpha,
                   "n_quantized": len(receipt["requested"]), "n_skipped": len(receipt["skipped"]),
                   "skipped": receipt["skipped"]}
    args.output.with_suffix(".json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"{args.onnx.name} [{args.mode}]: quantized={len(receipt['requested'])} skipped={len(receipt['skipped'])}", flush=True)


def cmd_build(args):
    from scripts.build_phase6 import build
    from vla_jetson.libero_trt import tensorrt

    trt = tensorrt()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.onnx.with_suffix(".json").read_text(encoding="utf-8"))
    if spec["checkpoint"] != SOURCE_WEIGHTS_SHA:
        raise ValueError("ONNX checkpoint mismatch")
    timings = args.output.parent / "timings.cache"
    print(f"Building {args.output.name} from {args.onnx.name}", flush=True)
    measurements = build(trt, args.onnx, args.output, timings, args.workspace_mib)
    int8_stats = count_trt_int8(args.output.with_suffix(".layers.json"))
    report = spec | measurements | {"file": args.output.name, "int8_stats": int8_stats}
    args.output.with_suffix(".meta.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"file": args.output.name, "plan_mb": round(measurements["plan_bytes"] / 1e6, 2),
                      "build_s": round(measurements["build_seconds"], 1), "int8": int8_stats}), flush=True)


def cmd_pack_b2(args):
    base_manifest = json.loads((args.base_bundle / "lean_manifest.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.base_bundle / base_manifest["weights_file"], args.output / base_manifest["weights_file"])
    shutil.copyfile(args.base_bundle / base_manifest["tokenizer_file"], args.output / base_manifest["tokenizer_file"])

    sources = {"vision": args.vision, "prefix": args.prefix, "expert": args.expert}
    components = {}
    for name, plan_path in sources.items():
        if plan_path is None:
            src = args.base_bundle / base_manifest["components"][name]["file"]
            spec = dict(base_manifest["components"][name])
        else:
            src = plan_path.resolve()
            meta = json.loads(src.with_suffix(".meta.json").read_text(encoding="utf-8"))
            spec = {
                "file": f"{name}.plan",
                "inputs": meta["inputs"],
                "outputs": meta["outputs"],
                "engine_sha256": meta["engine_sha256"],
                "plan_bytes": meta["plan_bytes"],
                "device_memory_bytes": meta.get("device_memory_bytes"),
                "int8_stats": meta.get("int8_stats"),
            }
        dst = args.output / f"{name}.plan"
        shutil.copyfile(src, dst)
        if file_sha256(dst) != spec["engine_sha256"]:
            raise ValueError(f"SHA mismatch copying {name}.plan")
        spec["file"] = dst.name
        components[name] = spec

    manifest = dict(base_manifest)
    manifest["label"] = args.label
    manifest["vision_batch"] = args.vision_batch
    manifest["components"] = components
    (args.output / "lean_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    st = bundle_storage(args.output, manifest)
    print(json.dumps({"label": args.label, "vision_batch": args.vision_batch, "deployable_mb": round(st["deployable_bytes"] / 1e6, 2),
                      "engine_mb": round(st["engine_bytes"] / 1e6, 2)}))


def cmd_benchmark(args):
    from vla_jetson.phase65_memory import process_memory

    power = check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    baseline = {}
    if args.baseline:
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = {row["sha256"]: row["actions"] for row in saved["measurements"]}
    ref_lean = {}
    if args.ref_lean:
        saved_l = json.loads(args.ref_lean.read_text(encoding="utf-8"))
        ref_lean = {row["sha256"]: row["actions"] for row in saved_l["measurements"]}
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
            backend = LeanB2SmolVLAPlusPolicy(
                args.bundle,
                tegrastats=not args.memory_stages,
                denoising_steps=args.denoising_steps,
                graph_expert=args.cuda_graph_expert,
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
                        if ref_lean:
                            row["lean_drift"] = action_error(row["actions"], ref_lean[row["sha256"]]) | {
                                "max_abs": max_abs_error(row["actions"], ref_lean[row["sha256"]])
                            }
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
        report["drift_vs_torch"] = {
            "chunk_mae_mean": sum(r["chunk_drift"]["mae"] for r in rows) / len(rows),
            "chunk_mae_max": max(r["chunk_drift"]["mae"] for r in rows),
            "chunk_max_abs": max(r["chunk_drift"]["max_abs"] for r in rows),
        }
    if ref_lean:
        report["drift_vs_lean"] = {
            "chunk_mae_mean": sum(r["lean_drift"]["mae"] for r in rows) / len(rows),
            "chunk_mae_max": max(r["lean_drift"]["mae"] for r in rows),
            "chunk_max_abs": max(r["lean_drift"]["max_abs"] for r in rows),
        }

    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "chunks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sha256", "repeat", "inference_ms", "server_ms", "prepare_ms", "post_ms"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "runtime": report["backend"]["runtime"],
        "deployable_mb": round(report["storage"]["deployable_bytes"] / 1e6, 2),
        "mean_ms": round(report["inference"]["mean_ms"], 2),
        "p95_ms": round(report["inference"]["p95_ms"], 2),
        "energy_j": round(report["resources"]["board_energy_estimate"]["estimated_joules_per_chunk"], 3) if report["resources"].get("board_energy_estimate") else None,
        "drift_vs_lean": report.get("drift_vs_lean"),
        "drift_vs_torch": report.get("drift_vs_torch"),
    }))
    backend.release()


def cmd_serve(args):
    from vla_jetson.libero_service import PolicyServer

    check_power_mode(args.power_mode)
    backend = LeanB2SmolVLAPlusPolicy(
        args.bundle,
        tegrastats=True,
        denoising_steps=args.denoising_steps,
        graph_expert=args.cuda_graph_expert,
    )
    with PolicyServer(args.port, backend) as service:
        print(f"Ready on loopback port {service.server_port} runtime={backend.runtime} cold_load={backend.cold_load_seconds:.2f}s", flush=True)
        service.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/lean-selective"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--power-mode", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("calibrate-ch")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_calibrate_ch)

    p = sub.add_parser("export-b2")
    p.add_argument("--assets", type=Path, default=Path("artifacts/smolvla-plus/assets"))
    p.add_argument("--observation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_export_b2)

    p = sub.add_parser("quantize-deep")
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("outlier-skip", "smoothquant"), required=True)
    p.add_argument("--threshold", type=float, default=50.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.set_defaults(func=cmd_quantize_deep)

    p = sub.add_parser("build")
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workspace-mib", type=int, default=512)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("pack-b2")
    p.add_argument("--base-bundle", type=Path, default=Path("artifacts/smolvla-plus/lean-selective"))
    p.add_argument("--vision", type=Path)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--expert", type=Path)
    p.add_argument("--vision-batch", type=int, default=2)
    p.add_argument("--label", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_pack_b2)

    p = sub.add_parser("benchmark")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--ref-lean", type=Path)
    p.add_argument("--memory-stages", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("serve")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--port", type=int, default=8746)
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--cuda-graph-expert", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
