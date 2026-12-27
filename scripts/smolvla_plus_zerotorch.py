"""Method A: Zero-Torch Python TensorRT 10.3 runtime for lerobot/smolvla_libero_plus.

Uses only: tensorrt, ctypes (libcudart.so), numpy, tokenizers, safetensors.numpy.
Zero imports of torch, lerobot, or transformers.
Subcommands: verify, benchmark, serve.
"""

import argparse
import csv
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, perf_counter_ns, sleep

import numpy as np

from vla_jetson.benchmark_metrics import action_error, rail_energy, timing
from vla_jetson.libero_assets import read_inputs
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, PADDED_ACTION_DIM, SIZE, STATE_DIM, validate_prediction
from vla_jetson.smolvla_assets import sha256 as file_sha256
from vla_jetson.tegrastats import Sampler


CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CUDA_MEMCPY_DEVICE_TO_DEVICE = 3


def elapsed_ms(start_ns):
    return (perf_counter_ns() - start_ns) / 1e6


def max_abs_error(pred, target):
    return float(np.max(np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(target, dtype=np.float32))))


def check_power_mode(expected):
    if expected is None:
        return None
    power = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
    if power.splitlines()[-1] != str(expected):
        raise RuntimeError(f"Expected nvpmodel index {expected}, observed {power}")
    return power


def process_memory():
    values = {}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key in {"VmRSS", "VmHWM", "VmSize"}:
                values[key] = int(value.split()[0]) * 1024
    return values


class CudaRT:
    """Minimal ctypes wrapper over libcudart.so (zero PyTorch)."""

    def __init__(self, lib_path="/usr/local/cuda/lib64/libcudart.so"):
        lib = ctypes.CDLL(lib_path)
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaMalloc.restype = ctypes.c_int
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaFree.restype = ctypes.c_int
        lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.cudaMemcpy.restype = ctypes.c_int
        lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        lib.cudaMemcpyAsync.restype = ctypes.c_int
        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaStreamCreate.restype = ctypes.c_int
        lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaStreamSynchronize.restype = ctypes.c_int
        lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaStreamDestroy.restype = ctypes.c_int
        self.lib = lib

    def check(self, code, msg):
        if code != 0:
            raise RuntimeError(f"CUDA error {code} during {msg}")

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), f"cudaMalloc({nbytes})")
        return int(ptr.value)

    def free(self, ptr: int):
        if ptr:
            self.lib.cudaFree(ctypes.c_void_p(ptr))

    def create_stream(self) -> int:
        stream = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        return int(stream.value)

    def sync_stream(self, stream: int):
        self.check(self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)), "cudaStreamSynchronize")

    def destroy_stream(self, stream: int):
        if stream:
            self.lib.cudaStreamDestroy(ctypes.c_void_p(stream))

    def memcpy_h2d_async(self, dst_ptr: int, arr: np.ndarray, stream: int):
        c = np.ascontiguousarray(arr)
        self.check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptr), c.ctypes.data_as(ctypes.c_void_p),
                c.nbytes, CUDA_MEMCPY_HOST_TO_DEVICE, ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync H2D",
        )

    def memcpy_d2h_async(self, arr: np.ndarray, src_ptr: int, stream: int):
        self.check(
            self.lib.cudaMemcpyAsync(
                arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(src_ptr),
                arr.nbytes, CUDA_MEMCPY_DEVICE_TO_HOST, ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync D2H",
        )

    def memcpy_d2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream: int):
        self.check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptr), ctypes.c_void_p(src_ptr),
                nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync D2D",
        )


def load_tensorrt():
    system = "/usr/lib/python3.10/dist-packages"
    if system not in sys.path:
        sys.path.append(system)
    import tensorrt as trt
    return trt


def trt_dtype_to_np(trt, dtype):
    return {
        trt.float16: np.float16,
        trt.float32: np.float32,
        trt.bool: np.bool_,
        trt.int32: np.int32,
        trt.int64: np.int64,
    }[dtype]


def precompute_bilinear_256_to_512():
    coords = (np.arange(512, dtype=np.float32) + 0.5) * (256.0 / 512.0) - 0.5
    coords = np.clip(coords, 0.0, 255.0)
    idx0 = np.floor(coords).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, 255)
    w = (coords - idx0).astype(np.float32)
    return idx0, idx1, w


def create_time_embeddings_np(num_steps: int, dimension: int, min_period: float, max_period: float):
    times = np.array([1.0 - i / num_steps for i in range(num_steps)], dtype=np.float64)
    fraction = np.linspace(0.0, 1.0, dimension // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling = (1.0 / period) * 2.0 * math.pi
    sin_input = scaling[None, :] * times[:, None]
    pos = np.concatenate([np.sin(sin_input), np.cos(sin_input)], axis=1).astype(np.float16)
    return [np.ascontiguousarray(pos[i:i + 1]) for i in range(num_steps)]


class ZeroTorchTRTBackend:
    """Zero-PyTorch TensorRT 10.3 policy runtime using ctypes libcudart."""

    def __init__(self, bundle: Path, *, tegrastats: bool = False, denoising_steps: int = 5):
        t0 = perf_counter()
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        trt = load_tensorrt()
        self.trt = trt
        self.cuda = CudaRT()
        self.stream = self.cuda.create_stream()
        self.allocs: list[int] = []
        self.denoising_steps = denoising_steps
        self.use_tegrastats = tegrastats
        self.monitor = None
        self.sampler = None
        self.calls = 0

        bundle = bundle.resolve()
        manifest = json.loads((bundle / "lean_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("vision_batch") != 2:
            raise ValueError("Zero-Torch runner targets vision_batch=2 bundle (b2-vis-sq)")
        self.manifest = manifest

        weights_path = bundle / manifest["weights_file"]
        tok_path = bundle / manifest["tokenizer_file"]
        if file_sha256(weights_path) != manifest["weights_sha256"]:
            raise ValueError("lean_weights.safetensors SHA-256 mismatch")
        if file_sha256(tok_path) != manifest["tokenizer_sha256"]:
            raise ValueError("tokenizer.json SHA-256 mismatch")

        tensors = load_file(str(weights_path))
        self.embed_tokens = tensors["embed_tokens"].astype(np.float16)
        self.state_proj_weight = tensors["state_proj_weight"].astype(np.float16)
        self.state_proj_bias = tensors["state_proj_bias"].astype(np.float16)
        self.state_mean = tensors["state_mean"].astype(np.float32)
        self.state_std_eps = tensors["state_std"].astype(np.float32) + manifest["norm_eps"]
        self.action_mean = tensors["action_mean"].astype(np.float32)
        self.action_std_eps = tensors["action_std"].astype(np.float32) + manifest["norm_eps"]
        self.weights_load_s = perf_counter() - t0

        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=manifest["max_length"])
        tok.enable_padding(direction="right", pad_id=manifest["pad_id"], pad_token=manifest["pad_token"], length=manifest["max_length"])
        self.tokenizer = tok

        t_eng = perf_counter()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime_trt = trt.Runtime(self.logger)
        self.engines = {}
        self.contexts = {}
        for name, spec in manifest["components"].items():
            payload = (bundle / spec["file"]).read_bytes()
            if sha256(payload).hexdigest() != spec["engine_sha256"]:
                raise ValueError(f"Engine SHA mismatch for {name}")
            eng = self.runtime_trt.deserialize_cuda_engine(payload)
            if eng is None:
                raise RuntimeError(f"Failed to deserialize {name}.plan")
            ctx = eng.create_execution_context()
            self.engines[name] = eng
            self.contexts[name] = ctx
        self.engine_load_s = perf_counter() - t_eng

        # Allocate static GPU buffers; share all 32 KV-cache buffers between prefix and expert.
        self.bufs: dict[str, int] = {}
        self.host_bufs: dict[str, np.ndarray] = {}

        def alloc_tensor(key: str, shape, dtype):
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            ptr = self.cuda.malloc(nbytes)
            self.allocs.append(ptr)
            self.bufs[key] = ptr
            return ptr

        # Vision buffers
        alloc_tensor("pixels", (2, 3, 512, 512), np.float16)
        alloc_tensor("vision_out", (2, 64, 960), np.float16)
        self.contexts["vision"].set_tensor_address("pixels", self.bufs["pixels"])
        self.contexts["vision"].set_tensor_address("image_embedding", self.bufs["vision_out"])

        # Prefix buffers
        alloc_tensor("prefix_emb", (1, 305, 960), np.float16)
        alloc_tensor("prefix_allowed", (1, 305, 305), np.bool_)
        alloc_tensor("prefix_pos", (1, 305), np.int32)
        self.contexts["prefix"].set_tensor_address("embeddings", self.bufs["prefix_emb"])
        self.contexts["prefix"].set_tensor_address("allowed", self.bufs["prefix_allowed"])
        self.contexts["prefix"].set_tensor_address("positions", self.bufs["prefix_pos"])

        # Shared 32 KV-cache buffers
        pfx_eng = self.engines["prefix"]
        for name in manifest["components"]["prefix"]["outputs"]:
            shape = tuple(pfx_eng.get_tensor_shape(name))
            dtype = trt_dtype_to_np(trt, pfx_eng.get_tensor_dtype(name))
            ptr = alloc_tensor(name, shape, dtype)
            self.contexts["prefix"].set_tensor_address(name, ptr)
            self.contexts["expert"].set_tensor_address(name, ptr)

        # Expert buffers (query exact engine dtypes so FP16/FP32 never mismatch)
        exp_eng = self.engines["expert"]
        self.exp_latent_dtype = trt_dtype_to_np(trt, exp_eng.get_tensor_dtype("latent"))
        self.exp_time_dtype = trt_dtype_to_np(trt, exp_eng.get_tensor_dtype("time_embedding"))
        self.exp_vel_dtype = trt_dtype_to_np(trt, exp_eng.get_tensor_dtype("velocity"))
        print(f"TRT IO dtypes: latent={self.exp_latent_dtype.__name__} time={self.exp_time_dtype.__name__} vel={self.exp_vel_dtype.__name__}", flush=True)
        alloc_tensor("latent", (1, 50, 32), self.exp_latent_dtype)
        alloc_tensor("time_emb", (1, 720), self.exp_time_dtype)
        alloc_tensor("exp_allowed", (1, 50, 355), np.bool_)
        alloc_tensor("exp_pos", (1, 50), np.int32)
        alloc_tensor("velocity", (1, 50, 32), self.exp_vel_dtype)
        self.contexts["expert"].set_tensor_address("latent", self.bufs["latent"])
        self.contexts["expert"].set_tensor_address("time_embedding", self.bufs["time_emb"])
        self.contexts["expert"].set_tensor_address("allowed", self.bufs["exp_allowed"])
        self.contexts["expert"].set_tensor_address("positions", self.bufs["exp_pos"])
        self.contexts["expert"].set_tensor_address("velocity", self.bufs["velocity"])

        self.host_bufs["vision_out"] = np.empty((2, 64, 960), dtype=np.float16)
        self.host_bufs["velocity"] = np.empty((1, 50, 32), dtype=self.exp_vel_dtype)
        self.host_bufs["prefix_emb"] = np.empty((1, 305, 960), dtype=np.float16)
        self.host_bufs["pixels"] = np.empty((2, 3, 512, 512), dtype=np.float16)

        # Precompute constants
        self.emb_scale = np.float16(math.sqrt(manifest["hidden_size"]))
        self.emb_scale_f = float(math.sqrt(manifest["hidden_size"]))
        self.b_idx0, self.b_idx1, self.b_w = precompute_bilinear_256_to_512()
        self.times = create_time_embeddings_np(denoising_steps, manifest["expert_hidden_size"], manifest["min_period"], manifest["max_period"])
        self.dt = np.float32(-1.0 / denoising_steps)

        # Precompute empty camera embedding once via vision.plan
        empty_in = np.full((2, 3, 512, 512), -1.0, dtype=np.float16)
        self.cuda.memcpy_h2d_async(self.bufs["pixels"], empty_in, self.stream)
        self.contexts["vision"].execute_async_v3(self.stream)
        self.cuda.memcpy_d2h_async(self.host_bufs["vision_out"], self.bufs["vision_out"], self.stream)
        self.cuda.sync_stream(self.stream)
        self.empty_cam_scaled = (self.host_bufs["vision_out"][0:1] * self.emb_scale).copy()
        self.host_bufs["prefix_emb"][0, 128:192] = self.empty_cam_scaled[0]
        self.host_bufs["prefix_emb"][0, 192:256] = self.empty_cam_scaled[0]

        self.att_mask = np.zeros((1, 305), dtype=np.int32)
        self.att_mask[0, 304] = 1
        self.causal_50 = (np.arange(50)[None, :] <= np.arange(50)[:, None])[None, :, :]
        self.last_task = None
        self.last_lang = None

        self.cold_load_seconds = perf_counter() - t0
        self.runtime = "b2-vis-sq-zerotorch-py"
        self.metadata = {
            "protocol": 1,
            "model": manifest["source_model"],
            "revision": manifest["source_revision"],
            "weights_sha256": manifest["source_weights_sha256"],
            "runtime": self.runtime,
            "denoising_steps": denoising_steps,
            "torch_imported": "torch" in sys.modules,
            "lerobot_imported": "lerobot" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
            "cold_load_seconds": round(self.cold_load_seconds, 3),
            "weights_load_seconds": round(self.weights_load_s, 3),
            "engine_load_seconds": round(self.engine_load_s, 3),
            "tensorrt": trt.__version__,
            "python": os.sys.version.split()[0],
        }
        if tegrastats:
            self.metadata["power_mode"] = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()

    def health(self):
        return self.metadata | {
            "torch_imported": "torch" in sys.modules,
            "lerobot_imported": "lerobot" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
        }

    def _encode_task(self, task: str):
        if task == self.last_task and self.last_lang is not None:
            return self.last_lang
        text = task if task.endswith("\n") else task + "\n"
        enc = self.tokenizer.encode(text)
        ids = np.asarray(enc.ids, dtype=np.int64)
        mask = np.asarray(enc.attention_mask, dtype=np.bool_)
        emb = (self.embed_tokens[ids].astype(np.float16) * self.emb_scale).astype(np.float16)
        self.last_task = task
        self.last_lang = (emb, mask)
        return self.last_lang

    def _resize_frame(self, rgb_bytes: bytes, dst_chw: np.ndarray):
        img = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(256, 256, 3).astype(np.float32) * (1.0 / 255.0)
        i0, i1, w = self.b_idx0, self.b_idx1, self.b_w
        # Separable bilinear: horizontal then vertical
        wx = w[None, :, None]
        wy = w[:, None, None]
        tmp = img[:, i0, :] * (1.0 - wx) + img[:, i1, :] * wx
        out = tmp[i0, :, :] * (1.0 - wy) + tmp[i1, :, :] * wy
        out = out * 2.0 - 1.0
        dst_chw[:] = np.transpose(out, (2, 0, 1)).astype(np.float16)

    def start_episode(self):
        if self.monitor is not None:
            raise ValueError("Already monitoring")
        self.sampler = Sampler(100).__enter__() if self.use_tegrastats else None
        self.calls = 0
        self.monitor = perf_counter_ns()
        return {"monitoring": True}

    def predict(self, observation):
        start = perf_counter_ns()
        lang_emb, lang_mask = self._encode_task(observation.task)
        pixels_h = self.host_bufs["pixels"]
        self._resize_frame(observation.images[0], pixels_h[0])
        self._resize_frame(observation.images[1], pixels_h[1])

        state_norm = (np.asarray(observation.state, dtype=np.float32) - self.state_mean) / self.state_std_eps
        state_pad = np.zeros((32,), dtype=np.float16)
        state_pad[:STATE_DIM] = state_norm.astype(np.float16)
        state_emb = (self.state_proj_weight @ state_pad + self.state_proj_bias).astype(np.float16)

        noise = np.frombuffer(bytearray(observation.noise), dtype=np.float32).reshape(1, HORIZON, PADDED_ACTION_DIM).copy()

        pad_masks = np.zeros((1, 305), dtype=np.bool_)
        pad_masks[0, 0:128] = True
        pad_masks[0, 256:304] = lang_mask
        pad_masks[0, 304] = True
        cumsum = np.cumsum(self.att_mask, axis=1)
        pfx_allowed = np.ascontiguousarray((cumsum[:, None, :] <= cumsum[:, :, None]) & (pad_masks[:, None, :] & pad_masks[:, :, None]))
        pfx_pos = np.ascontiguousarray(np.cumsum(pad_masks.astype(np.int32), axis=1, dtype=np.int32) - 1)
        exp_allowed = np.ascontiguousarray(np.concatenate([np.broadcast_to(pad_masks[:, None, :], (1, 50, 305)), self.causal_50], axis=2))
        exp_pos = np.ascontiguousarray((pad_masks.astype(np.int32).sum(axis=-1, keepdims=True) + np.arange(50, dtype=np.int32)[None, :]).astype(np.int32))

        self.cuda.sync_stream(self.stream)
        model_start = perf_counter_ns()

        # Vision batch=2
        self.cuda.memcpy_h2d_async(self.bufs["pixels"], pixels_h, self.stream)
        self.contexts["vision"].execute_async_v3(self.stream)
        self.cuda.memcpy_d2h_async(self.host_bufs["vision_out"], self.bufs["vision_out"], self.stream)
        self.cuda.sync_stream(self.stream)

        pfx_emb = self.host_bufs["prefix_emb"]
        pfx_emb[0, 0:64] = (self.host_bufs["vision_out"][0] * self.emb_scale).astype(np.float16)
        pfx_emb[0, 64:128] = (self.host_bufs["vision_out"][1] * self.emb_scale).astype(np.float16)
        pfx_emb[0, 256:304] = lang_emb
        pfx_emb[0, 304] = state_emb

        # Prefix (writes directly to shared 32 KV-cache buffers)
        self.cuda.memcpy_h2d_async(self.bufs["prefix_emb"], pfx_emb, self.stream)
        self.cuda.memcpy_h2d_async(self.bufs["prefix_allowed"], pfx_allowed, self.stream)
        self.cuda.memcpy_h2d_async(self.bufs["prefix_pos"], pfx_pos, self.stream)
        self.contexts["prefix"].execute_async_v3(self.stream)

        # Expert Euler loop
        self.cuda.memcpy_h2d_async(self.bufs["exp_allowed"], exp_allowed, self.stream)
        self.cuda.memcpy_h2d_async(self.bufs["exp_pos"], exp_pos, self.stream)
        latent = noise
        vel_h = self.host_bufs["velocity"]
        for time_emb in self.times:
            self.cuda.memcpy_h2d_async(self.bufs["latent"], latent.astype(self.exp_latent_dtype, copy=False), self.stream)
            self.cuda.memcpy_h2d_async(self.bufs["time_emb"], time_emb.astype(self.exp_time_dtype, copy=False), self.stream)
            self.contexts["expert"].execute_async_v3(self.stream)
            self.cuda.memcpy_d2h_async(vel_h, self.bufs["velocity"], self.stream)
            self.cuda.sync_stream(self.stream)
            latent = latent + self.dt * vel_h.astype(np.float32, copy=False)

        inference_ms = elapsed_ms(model_start)
        post_start = perf_counter_ns()
        actions = latent[0, :, :ACTION_DIM] * self.action_std_eps + self.action_mean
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
            raise ValueError("No active monitor")
        end = perf_counter_ns()
        duration_ms = (end - self.monitor) / 1e6
        report = {
            "duration_ms": duration_ms,
            "prediction_calls": self.calls,
            "process_memory": process_memory(),
        }
        if self.sampler is not None:
            self.sampler.__exit__(None, None, None)
            samples = self.sampler.window(self.monitor, end)
            report["tegrastats"] = samples
            if sum(r["vdd_in_mw"] is not None for r in samples) >= 2 and self.calls:
                report["board_energy_estimate"] = rail_energy(samples, duration_ms, self.calls)
        self.monitor = None
        return report

    def release(self):
        self.contexts.clear()
        self.engines.clear()
        for ptr in self.allocs:
            self.cuda.free(ptr)
        self.allocs.clear()
        self.cuda.destroy_stream(self.stream)
        self.stream = 0


def run_benchmark(args):
    power = check_power_mode(args.power_mode)
    entries = list(read_inputs(args.inputs, "validation"))
    ref_map = {}
    if args.reference and args.reference.exists():
        ref_map = {r["sha256"]: r["actions"] for r in json.loads(args.reference.read_text(encoding="utf-8"))["measurements"]}

    idle_ram = None
    if args.memory_stages:
        with Sampler(50) as s0:
            t0 = perf_counter_ns()
            sleep(0.4)
            t1 = perf_counter_ns()
        vals = [r["ram_used_mib"] for r in s0.window(t0, t1) if r["ram_used_mib"] is not None]
        idle_ram = max(vals) if vals else None

    backend = ZeroTorchTRTBackend(args.bundle, tegrastats=True, denoising_steps=args.denoising_steps)
    for _ in range(args.warmups):
        backend.predict(entries[0][1])

    rows = []
    backend.start_episode()
    try:
        for rep in range(args.repeat):
            for meta, obs in entries:
                row = backend.predict(obs) | meta | {"repeat": rep}
                if ref_map:
                    row["ref_drift"] = action_error(row["actions"], ref_map[row["sha256"]]) | {
                        "max_abs": max_abs_error(row["actions"], ref_map[row["sha256"]])
                    }
                rows.append(row)
    finally:
        resources = backend.stop_episode()

    ram_vals = [r["ram_used_mib"] for r in resources.get("tegrastats", []) if r["ram_used_mib"] is not None]
    steady_ram = max(ram_vals) if ram_vals else None
    report = {
        "backend": backend.health() | ({"power_mode": power} if power is not None else {}),
        "idle_ram_mib": idle_ram,
        "steady_ram_mib": steady_ram,
        "ram_delta_mib": (steady_ram - idle_ram) if (idle_ram is not None and steady_ram is not None) else None,
        "inference": timing([r["inference_ms"] for r in rows]),
        "backend_call": timing([r["server_ms"] for r in rows]),
        "prepare": timing([r["prepare_ms"] for r in rows]),
        "post": timing([r["post_ms"] for r in rows]),
        "resources": {k: v for k, v in resources.items() if k != "tegrastats"},
        "measurements": rows,
    }
    if ref_map:
        report["drift_vs_ref"] = {
            "chunk_mae_mean": sum(r["ref_drift"]["mae"] for r in rows) / len(rows),
            "chunk_mae_max": max(r["ref_drift"]["mae"] for r in rows),
            "chunk_max_abs": max(r["ref_drift"]["max_abs"] for r in rows),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pm = resources["process_memory"]
    print(json.dumps({
        "runtime": report["backend"]["runtime"],
        "torch_imported": report["backend"]["torch_imported"],
        "cold_load_s": report["backend"]["cold_load_seconds"],
        "inf_mean_ms": round(report["inference"]["mean_ms"], 2),
        "inf_p95_ms": round(report["inference"]["p95_ms"], 2),
        "server_mean_ms": round(report["backend_call"]["mean_ms"], 2),
        "prep_mean_ms": round(report["prepare"]["mean_ms"], 2),
        "energy_j": round(resources["board_energy_estimate"]["estimated_joules_per_chunk"], 3) if resources.get("board_energy_estimate") else None,
        "vm_rss_mib": round(pm.get("VmRSS", 0) / 1048576, 1),
        "vm_hwm_mib": round(pm.get("VmHWM", 0) / 1048576, 1),
        "idle_ram_mib": idle_ram,
        "steady_ram_mib": steady_ram,
        "ram_delta_mib": report["ram_delta_mib"],
        "drift_vs_ref": report.get("drift_vs_ref"),
    }, indent=2))
    backend.release()


def cmd_serve(args):
    from vla_jetson.libero_service import PolicyServer

    check_power_mode(args.power_mode)
    backend = ZeroTorchTRTBackend(args.bundle, tegrastats=True, denoising_steps=args.denoising_steps)
    with PolicyServer(args.port, backend) as service:
        print(f"Ready on loopback port {service.server_port} runtime={backend.runtime} torch={backend.metadata['torch_imported']} cold_load={backend.cold_load_seconds:.2f}s", flush=True)
        service.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("benchmark")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/step2/bundles/b2-vis-sq"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--reference", type=Path, default=Path("artifacts/smolvla-plus/step2/bench/b2-vis-sq/benchmark.json"))
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--memory-stages", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=run_benchmark)

    p = sub.add_parser("serve")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/step2/bundles/b2-vis-sq"))
    p.add_argument("--port", type=int, default=8746)
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
