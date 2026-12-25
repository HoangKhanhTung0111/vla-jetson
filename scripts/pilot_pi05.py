"""Run the LIBERO same-scene prompt pilot through a temporary C ABI service."""

import argparse
from contextlib import closing
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns, sleep
from types import SimpleNamespace

from scripts.replay_vla_cpp import load_model, predict
from vla_jetson.libero_wire import RemoteBackend, TunnelConnection, validate_prediction


class Pi05Backend:
    def __init__(self, args):
        import numpy as np
        import sentencepiece as spm
        import torch
        from gguf import GGUFReader

        torch.set_num_threads(1)
        self.np = np
        self.prompt_mode = getattr(args, "prompt_mode", "lerobot")
        self.state_pad32 = bool(getattr(args, "state_pad32", False))
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
        reader = GGUFReader(args.gguf)
        stats = {t.name: t.data.copy() for t in reader.tensors if t.name in ("state_q01", "state_q99")}
        self.low, self.high = stats["state_q01"], stats["state_q99"]
        if self.low.shape != (8,) or self.high.shape != (8,) or not np.all(self.high > self.low):
            raise ValueError("Invalid state quantiles in GGUF")
        if self.tokenizer.vocab_size() != 257152:
            raise ValueError("PaliGemma vocabulary does not match pi05 GGUF")
        del reader
        gc.collect()
        self.lib, self.model = load_model(args.library, args.gguf)

    def health(self):
        return {"runtime": "vla-cpp-pi05", "denoising_steps": 10, "prompt_mode": self.prompt_mode,
                "state_pad32": self.state_pad32}

    def predict(self, obs):
        began = perf_counter_ns()
        np = self.np
        task = obs.task.strip().replace("_", " ").replace("\n", " ")
        if self.prompt_mode == "openpi":
            prompt = f"{task}\n"
        else:
            scaled = 2 * (np.asarray(obs.state, dtype=np.float32) - self.low) / (self.high - self.low) - 1
            if self.state_pad32:
                scaled = np.pad(scaled, (0, 32 - scaled.shape[0]), mode="constant", constant_values=0.0)
            bins = np.digitize(scaled, np.linspace(-1, 1, 257)[:-1]) - 1
            state = " ".join(map(str, bins.tolist()))
            prompt = f"Task: {task}, State: {state};\nAction: "
        tokens = self.tokenizer.encode(prompt, add_bos=True)
        timings = {}
        actions, _ = predict(self.lib, self.model, obs, None, timings, image_size=224, token_ids=tokens[:200])
        result = {"step": obs.step, "actions": actions, **timings,
                  "noise_sha256": sha256(obs.noise).hexdigest(),
                  "server_ms": (perf_counter_ns() - began) / 1e6}
        validate_prediction(result, obs)
        return result

    def close(self):
        self.lib.vla_model_free(self.model)


class QualityClient(RemoteBackend):
    def predict(self, obs):
        return super().predict(obs)["actions"]


def serve(args):
    from vla_jetson.libero_service import PolicyServer

    with closing(Pi05Backend(args)) as backend, PolicyServer(args.port, backend) as server:
        print(f"Ready on loopback port {server.server_port}", flush=True)
        server.serve_forever()


def run(args):
    import runpy
    from vla_jetson.libero_rollout import make_env

    evaluate = runpy.run_path("artifacts/libero-audit/evaluate.py")["episode"]
    connection = TunnelConnection(args.ssh_executable, args.ssh_target, args.port)
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(QualityClient(connection)) as backend:
        identity = backend.health()
        if identity["runtime"] != args.runtime or identity["denoising_steps"] != 10:
            raise ValueError("Unexpected remote pilot backend")
        for state in args.states:
            env, contract = make_env("libero_object", task_id=0, init_state=state)
            try:
                for task in args.tasks:
                    name = f"task{task:02}-state{state:02}"
                    destination = args.output / f"{name}.json"
                    if destination.exists():
                        continue
                    settings = SimpleNamespace(seed=42, scene_task=0, horizon=args.horizon,
                                               render_on_query=True, arm=args.runtime)
                    with (args.output / f"{name}-actions.jsonl").open("w") as stream:
                        row = evaluate(env, contract, backend, settings, state, task, stream)
                    destination.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                    print(json.dumps(row), flush=True)
            finally:
                env.close()


def summarize_ram(samples):
    used = [sample["ram_used_mib"] for sample in samples if sample["ram_used_mib"] is not None]
    if not used:
        raise RuntimeError("Missing tegrastats RAM samples")
    return max(used)


def benchmark(args):
    from vla_jetson.benchmark_metrics import rail_energy, timing
    from vla_jetson.libero_assets import read_inputs
    from vla_jetson.tegrastats import Sampler

    if args.repeat < 1 or args.output.exists():
        raise ValueError("Use a positive repeat count and a new output path")
    power_mode = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
    if power_mode.splitlines()[-1] != "0":
        raise RuntimeError("Expected Jetson power mode index 0")
    entries = list(read_inputs(args.phase6 / "inputs", "validation"))
    if len(entries) != 12 or len({meta["sha256"] for meta, _ in entries}) != 12:
        raise ValueError("Expected 12 distinct Phase 6 validation inputs")
    with Sampler(100) as sampler:
        idle = perf_counter_ns()
        sleep(0.6)
        load = perf_counter_ns()
        with closing(Pi05Backend(args)) as backend:
            for _ in range(2):
                backend.predict(entries[0][1])
            steady = perf_counter_ns()
            measurements = [
                backend.predict(obs) | meta | {"repeat": repeat}
                for repeat in range(args.repeat)
                for meta, obs in entries
            ]
            ended = perf_counter_ns()
            health = backend.health()
        idle_samples = sampler.window(idle, load)
        load_samples = sampler.window(load, steady)
        steady_samples = sampler.window(steady, ended)
    report = {
        "runtime": "vla-cpp-pi05",
        "backend": health,
        "nvpmodel": power_mode,
        "weight_and_engine_bytes": args.gguf.stat().st_size,
        "warmups": 2,
        "repeat": args.repeat,
        "inference": timing([r["inference_ms"] for r in measurements]),
        "backend_call": timing([r["server_ms"] for r in measurements]),
        "energy": rail_energy(steady_samples, (ended - steady) / 1e6, len(measurements)),
        "ram_peak_mib": {
            "idle": summarize_ram(idle_samples),
            "load_and_warmup": summarize_ram(load_samples),
            "steady": summarize_ram(steady_samples),
        },
        "samples": {"idle": idle_samples, "load_and_warmup": load_samples, "steady": steady_samples},
        "measurements": measurements,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    server = modes.add_parser("serve")
    for name in ("library", "gguf", "tokenizer"):
        server.add_argument(name, type=Path)
    server.add_argument("--port", type=int, default=8749)
    server.add_argument("--prompt-mode", choices=("lerobot", "openpi"), default="lerobot")
    server.add_argument("--state-pad32", action="store_true")
    server.set_defaults(handler=serve)
    bench = modes.add_parser("benchmark")
    for name in ("library", "gguf", "tokenizer"):
        bench.add_argument(name, type=Path)
    bench.add_argument("--phase6", type=Path, default=Path("artifacts/phase6"))
    bench.add_argument("--repeat", type=int, default=3)
    bench.add_argument("--output", type=Path, required=True)
    bench.set_defaults(handler=benchmark)
    client = modes.add_parser("run")
    client.add_argument("--ssh-target", required=True)
    client.add_argument("--ssh-executable", default="ssh.exe")
    client.add_argument("--runtime", default="vla-cpp-pi05")
    client.add_argument("--port", type=int, default=8749)
    client.add_argument("--output", type=Path, required=True)
    client.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2, 5, 6, 7])
    client.add_argument("--states", nargs="+", type=int, default=[0, 2])
    client.add_argument("--horizon", type=int, default=10)
    client.set_defaults(handler=run)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
