"""Method B2: Thin Zero-Torch Python PolicyServer wrapping native C++/CUDA libsmolvla_trt.so.

Uses only: ctypes (libsmolvla_trt.so), numpy, tokenizers, stdlib HTTPServer.
Zero imports of torch, tensorrt, lerobot, or transformers.
Subcommands: dump-fixture, benchmark, serve.
"""

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns, sleep

import numpy as np

from vla_jetson.benchmark_metrics import action_error, rail_energy, timing
from vla_jetson.libero_assets import read_inputs
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, PADDED_ACTION_DIM, SIZE, STATE_DIM, validate_prediction
from vla_jetson.tegrastats import Sampler


def process_memory():
    values = {}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key in {"VmRSS", "VmHWM", "VmSize"}:
                values[key] = int(value.split()[0]) * 1024
    return values


def check_power_mode(expected):
    if expected is None:
        return None
    power = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
    if power.splitlines()[-1] != str(expected):
        raise RuntimeError(f"Expected nvpmodel index {expected}, observed {power}")
    return power


def max_abs_error(pred, target):
    return float(np.max(np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(target, dtype=np.float32))))


class CppTRTBackend:
    """Thin Zero-Torch PolicyServer backend calling libsmolvla_trt.so via ctypes."""

    def __init__(self, bundle: Path, lib_path: Path, *, tegrastats: bool = False, denoising_steps: int = 5, use_graph: bool = True):
        from tokenizers import Tokenizer

        bundle = bundle.resolve()
        manifest = json.loads((bundle / "lean_manifest.json").read_text(encoding="utf-8"))
        self.manifest = manifest
        self.use_tegrastats = tegrastats
        self.monitor = None
        self.sampler = None
        self.calls = 0

        tok = Tokenizer.from_file(str(bundle / manifest["tokenizer_file"]))
        tok.enable_truncation(max_length=manifest["max_length"])
        tok.enable_padding(direction="right", pad_id=manifest["pad_id"], pad_token=manifest["pad_token"], length=manifest["max_length"])
        self.tokenizer = tok

        lib = ctypes.CDLL(str(lib_path.resolve()))
        lib.smolvla_trt_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.smolvla_trt_create.restype = ctypes.c_void_p
        lib.smolvla_trt_predict.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.smolvla_trt_predict.restype = ctypes.c_int
        lib.smolvla_trt_destroy.argtypes = [ctypes.c_void_p]
        lib.smolvla_trt_destroy.restype = None
        self.lib = lib

        cold_s = ctypes.c_double(0.0)
        self.handle = lib.smolvla_trt_create(str(bundle).encode("utf-8"), denoising_steps, 1 if use_graph else 0, ctypes.byref(cold_s))
        if not self.handle:
            raise RuntimeError("smolvla_trt_create failed")
        self.cold_load_seconds = float(cold_s.value)
        self.out_buf = np.empty((HORIZON, ACTION_DIM), dtype=np.float32)
        self.last_task = None
        self.last_lang = None

        self.runtime = "b2-vis-sq-cpp-so"
        self.metadata = {
            "protocol": 1,
            "model": manifest["source_model"],
            "revision": manifest["source_revision"],
            "weights_sha256": manifest["source_weights_sha256"],
            "runtime": self.runtime,
            "denoising_steps": denoising_steps,
            "use_cuda_graph": use_graph,
            "torch_imported": "torch" in sys.modules,
            "tensorrt_py_imported": "tensorrt" in sys.modules,
            "lerobot_imported": "lerobot" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
            "cold_load_seconds": round(self.cold_load_seconds, 3),
            "python": os.sys.version.split()[0],
        }
        if tegrastats:
            self.metadata["power_mode"] = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()

    def health(self):
        return self.metadata | {
            "torch_imported": "torch" in sys.modules,
            "tensorrt_py_imported": "tensorrt" in sys.modules,
            "lerobot_imported": "lerobot" in sys.modules,
            "transformers_imported": "transformers" in sys.modules,
        }

    def _encode_task(self, task: str):
        if task == self.last_task and self.last_lang is not None:
            return self.last_lang
        text = task if task.endswith("\n") else task + "\n"
        enc = self.tokenizer.encode(text)
        ids = np.ascontiguousarray(enc.ids, dtype=np.int64)
        mask = np.ascontiguousarray(enc.attention_mask, dtype=np.uint8)
        self.last_task = task
        self.last_lang = (ids, mask)
        return self.last_lang

    def start_episode(self):
        if self.monitor is not None:
            raise ValueError("Already monitoring")
        self.sampler = Sampler(100).__enter__() if self.use_tegrastats else None
        self.calls = 0
        self.monitor = perf_counter_ns()
        return {"monitoring": True}

    def predict(self, observation):
        start = perf_counter_ns()
        ids, mask = self._encode_task(observation.task)
        state = np.ascontiguousarray(observation.state, dtype=np.float32)
        noise = np.frombuffer(observation.noise, dtype=np.float32)
        inf_ms = ctypes.c_double(0.0)
        tot_ms = ctypes.c_double(0.0)
        rc = self.lib.smolvla_trt_predict(
            self.handle,
            observation.images[0],
            observation.images[1],
            state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            noise.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(inf_ms),
            ctypes.byref(tot_ms),
        )
        if rc != 0:
            raise RuntimeError(f"smolvla_trt_predict failed rc={rc}")
        srv_ms = (perf_counter_ns() - start) / 1e6
        result = {
            "step": observation.step,
            "noise_sha256": sha256(observation.noise).hexdigest(),
            "actions": self.out_buf.tolist(),
            "inference_ms": float(inf_ms.value),
            "prepare_ms": max(0.0, float(tot_ms.value) - float(inf_ms.value)),
            "post_ms": max(0.0, srv_ms - float(tot_ms.value)),
        }
        validate_prediction(result, observation)
        self.calls += 1
        return result | {"server_ms": srv_ms}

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
        if getattr(self, "handle", None):
            self.lib.smolvla_trt_destroy(self.handle)
            self.handle = None


def cmd_dump_fixture(args):
    from tokenizers import Tokenizer

    manifest = json.loads((args.bundle / "lean_manifest.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(args.bundle / manifest["tokenizer_file"]))
    tok.enable_truncation(max_length=manifest["max_length"])
    tok.enable_padding(direction="right", pad_id=manifest["pad_id"], pad_token=manifest["pad_token"], length=manifest["max_length"])

    entries = list(read_inputs(args.inputs, "validation"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        f.write(struct.pack("<I", len(entries)))
        for _meta, obs in entries:
            text = obs.task if obs.task.endswith("\n") else obs.task + "\n"
            enc = tok.encode(text)
            f.write(obs.images[0])
            f.write(obs.images[1])
            f.write(np.ascontiguousarray(obs.state, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(enc.ids, dtype=np.int64).tobytes())
            f.write(np.ascontiguousarray(enc.attention_mask, dtype=np.uint8).tobytes())
            f.write(obs.noise)
    print(f"WROTE {args.output} ({args.output.stat().st_size} bytes, {len(entries)} items)")


def cmd_benchmark(args):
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

    backend = CppTRTBackend(args.bundle, args.lib, tegrastats=True, denoising_steps=args.denoising_steps)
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
        "tensorrt_py_imported": report["backend"]["tensorrt_py_imported"],
        "cold_load_s": report["backend"]["cold_load_seconds"],
        "inf_mean_ms": round(report["inference"]["mean_ms"], 2),
        "inf_p95_ms": round(report["inference"]["p95_ms"], 2),
        "server_mean_ms": round(report["backend_call"]["mean_ms"], 2),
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
    backend = CppTRTBackend(args.bundle, args.lib, tegrastats=True, denoising_steps=args.denoising_steps)
    with PolicyServer(args.port, backend) as service:
        print(f"Ready on loopback port {service.server_port} runtime={backend.runtime} torch={backend.metadata['torch_imported']} cold_load={backend.cold_load_seconds:.2f}s", flush=True)
        service.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dump-fixture")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/step2/bundles/b2-vis-sq"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--output", type=Path, default=Path("artifacts/smolvla-plus/cpp/validation_12.bin"))
    p.set_defaults(func=cmd_dump_fixture)

    p = sub.add_parser("benchmark")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/step2/bundles/b2-vis-sq"))
    p.add_argument("--lib", type=Path, default=Path("artifacts/smolvla-plus/cpp/libsmolvla_trt.so"))
    p.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    p.add_argument("--reference", type=Path, default=Path("artifacts/smolvla-plus/step2/bench/b2-vis-sq/benchmark.json"))
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--memory-stages", action="store_true")
    p.add_argument("--power-mode", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("serve")
    p.add_argument("--bundle", type=Path, default=Path("artifacts/smolvla-plus/step2/bundles/b2-vis-sq"))
    p.add_argument("--lib", type=Path, default=Path("artifacts/smolvla-plus/cpp/libsmolvla_trt.so"))
    p.add_argument("--port", type=int, default=8746)
    p.add_argument("--denoising-steps", type=int, default=5)
    p.add_argument("--power-mode", type=int, default=0)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
