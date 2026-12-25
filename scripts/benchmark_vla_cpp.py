"""Measure the Phase 6 runtimes and serve a temporary matched rollout arm."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns, sleep

from scripts.replay_vla_cpp import load_model, predict
from vla_jetson.benchmark_metrics import rail_energy, timing
from vla_jetson.libero_assets import MODEL, REVISION, WEIGHTS_SHA, read_inputs
from vla_jetson.libero_wire import validate_prediction
from vla_jetson.tegrastats import Sampler


class CppBackend:
    def __init__(self, args):
        import torch
        from transformers import AutoTokenizer

        torch.set_num_threads(1)
        self.tokenize = AutoTokenizer.from_pretrained(args.assets / "backbone", local_files_only=True)
        self.lib, self.model = load_model(args.library, args.gguf)
        self.monitor = None
        self.metadata = {
            "model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
            "runtime": "vla-cpp", "requested_precision": "bf16_weights", "action_steps": 1,
            "denoising_steps": 10, "power_mode": args.power_mode,
            "observed_dtypes": None,
        }

    def health(self):
        return self.metadata

    def close(self):
        self.lib.vla_model_free(self.model)

    def predict(self, observation):
        began = perf_counter_ns()
        timings = {}
        actions, _ = predict(self.lib, self.model, observation, self.tokenize, timings)
        result = {
            "step": observation.step, "actions": actions, **timings,
            "noise_sha256": sha256(observation.noise).hexdigest(),
            "server_ms": (perf_counter_ns() - began) / 1e6,
        }
        validate_prediction(result, observation)
        if self.monitor is not None:
            self.calls += 1
        return result

    def start_episode(self):
        if self.monitor is not None:
            raise ValueError("Episode already started")
        self.sampler = Sampler(100).__enter__()
        self.calls = 0
        self.monitor = perf_counter_ns()
        return {"monitoring": True}

    def stop_episode(self):
        if self.monitor is None:
            raise ValueError("Episode was not started")
        ended = perf_counter_ns()
        started, self.monitor = self.monitor, None
        self.sampler.__exit__(None, None, None)
        samples = self.sampler.window(started, ended)
        return {"tegrastats": samples, "calls": self.calls, "duration_ms": (ended - started) / 1e6}


def load_backend(args, cleanup):
    if args.runtime == "vla-cpp":
        backend = CppBackend(args)
        cleanup.callback(backend.close)
        return backend, args.gguf.stat().st_size

    from vla_jetson.libero_policy import FP16Policy

    backend = FP16Policy(args.assets, tegrastats=bool(args.port),
                         denoising_steps=5 if args.runtime == "speed-first" else 10,
                         load_on_cpu=True)
    weight_bytes = (args.assets / "model/model.safetensors").stat().st_size
    if args.runtime != "torch":
        from vla_jetson.libero_trt import install

        engine = "trt-selective" if args.runtime == "speed-first" else "trt-fp16"
        manifest = args.phase6 / engine / "engines.json"
        if args.port:
            backend.torch.cuda.empty_cache()
        engines = install(backend, manifest, graph_expert=args.runtime == "speed-first")
        if any(engine.context is None for engine in engines.values()):
            raise RuntimeError("TensorRT failed to allocate an execution context")
        files = {spec["file"] for spec in json.loads(manifest.read_text())["components"].values()}
        weight_bytes += sum((manifest.parent / name).stat().st_size for name in files)
    return backend, weight_bytes


def summarize_ram(samples):
    used = [sample["ram_used_mib"] for sample in samples if sample["ram_used_mib"] is not None]
    if not used:
        raise RuntimeError("Missing tegrastats RAM samples")
    return max(used)


def benchmark(args):
    entries = list(read_inputs(args.phase6 / "inputs", "validation"))
    if len(entries) != 12 or len({meta["sha256"] for meta, _ in entries}) != 12:
        raise ValueError("Expected 12 distinct Phase 6 validation inputs")
    with ExitStack() as cleanup:
        sampler = cleanup.enter_context(Sampler(100))
        idle = perf_counter_ns()
        sleep(0.6)
        load = perf_counter_ns()
        backend, size = load_backend(args, cleanup)
        for _ in range(2):
            backend.predict(entries[0][1])
        steady = perf_counter_ns()
        measurements = [
            backend.predict(obs) | meta | {"repeat": repeat}
            for repeat in range(args.repeat)
            for meta, obs in entries
        ]
        ended = perf_counter_ns()
        idle_samples = sampler.window(idle, load)
        load_samples = sampler.window(load, steady)
        steady_samples = sampler.window(steady, ended)
        report = {
            "runtime": args.runtime, "backend": backend.health(), "nvpmodel": args.power_mode,
            "weight_and_engine_bytes": size, "warmups": 2, "repeat": args.repeat,
            "inference": timing([r["inference_ms"] for r in measurements]),
            "backend_call": timing([r["server_ms"] for r in measurements]),
            "energy": rail_energy(steady_samples, (ended - steady) / 1e6, len(measurements)),
            "ram_peak_mib": {"idle": summarize_ram(idle_samples), "load_and_warmup": summarize_ram(load_samples),
                             "steady": summarize_ram(steady_samples)},
            "samples": {"idle": idle_samples, "load_and_warmup": load_samples, "steady": steady_samples},
            "measurements": measurements,
        }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("torch", "trt-fp16", "vla-cpp", "speed-first"))
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--phase6", type=Path, default=Path("artifacts/phase6"))
    parser.add_argument("--library", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.runtime == "vla-cpp" and (not args.library or not args.gguf):
        parser.error("vla-cpp requires --library and --gguf")
    if args.repeat < 1 or (args.output and args.output.exists()):
        parser.error("Use a positive repeat count and a new output path")
    args.power_mode = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
    if args.power_mode.splitlines()[-1] != "0":
        raise RuntimeError("Expected Jetson power mode index 0")
    if args.port:
        from vla_jetson.libero_service import PolicyServer

        with ExitStack() as cleanup:
            backend, _ = load_backend(args, cleanup)
            server = cleanup.enter_context(PolicyServer(args.port, backend))
            print(f"Ready on loopback port {server.server_port}", flush=True)
            server.serve_forever()
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
