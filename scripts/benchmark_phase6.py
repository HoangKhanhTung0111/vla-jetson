"""Benchmark matched LIBERO chunks on Jetson and optionally profile one additional chunk."""

import argparse
from contextlib import ExitStack, nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import sleep

from scripts.export_phase6 import read_inputs
from vla_jetson.benchmark_metrics import action_error, timing
from vla_jetson.libero_policy import FP16Policy
from vla_jetson.libero_wire import Observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inputs", type=Path)
    group.add_argument("--observation", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--engines", type=Path)
    parser.add_argument("--static-flow", action="store_true")
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument("--cuda-graph", action="store_true")
    graph.add_argument("--cuda-graph-expert", action="store_true")
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--memory-stages", action="store_true", help="Separate NVTX/tegrastats memory pass")
    parser.add_argument("--power-mode", type=int, help="Require the given Jetson nvpmodel index")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmups < 1:
        parser.error("A matched benchmark requires at least one warm-up and measured call")
    if args.cuda_graph_expert and not args.engines:
        parser.error("Expert graph capture requires a TensorRT manifest")
    if args.observation:
        payload = args.observation.read_bytes()
        entries = [({"sha256": sha256(payload).hexdigest()}, Observation.decode(payload))]
    else:
        entries = list(read_inputs(args.inputs, "validation"))
    baseline = {}
    if args.baseline:
        saved = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = {row["sha256"]: row["actions"] for row in saved["measurements"]}
        if set(baseline) != {meta["sha256"] for meta, _ in entries}:
            raise ValueError("Candidate and baseline observations must match exactly")
    if args.power_mode is not None:
        power = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
        if power.splitlines()[-1] != str(args.power_mode):
            raise RuntimeError(f"Expected nvpmodel index {args.power_mode}, observed {power}")
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as cleanup:
        memory_stages = None
        if args.memory_stages:
            import torch
            from vla_jetson.phase65_memory import MemoryStages

            memory_stages = cleanup.enter_context(MemoryStages(torch))
            with memory_stages.stage("idle"):
                sleep(0.35)
        report = measure(args, entries, baseline, memory_stages)
    if args.memory_stages:
        report["memory_stages"] = memory_stages.report()
        if args.power_mode is not None:
            report["backend"]["power_mode"] = power
    save(args.output, report)


def measure(args, entries, baseline, memory_stages):
    from vla_jetson.libero_trt import CapturedFlow, Flow, install

    def stage(name):
        return memory_stages.stage(name) if memory_stages else nullcontext()

    with stage("checkpoint_load"):
        backend = FP16Policy(args.assets, tegrastats=not args.memory_stages, denoising_steps=args.denoising_steps)
    with stage("engine_load"):
        if args.engines:
            install(backend, args.engines, graph_expert=args.cuda_graph_expert)
        elif args.static_flow or args.cuda_graph:
            backend.policy.model.sample_actions = Flow(backend.policy)
            backend.metadata["runtime"] = "torch-static"
        if args.cuda_graph:
            backend.policy.model.sample_actions = CapturedFlow(backend.policy.model.sample_actions)
            backend.metadata["runtime"] += "-graph"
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
                        row["chunk_drift"] = action_error(row["actions"], baseline[row["sha256"]])
                        row["first_action_drift"] = action_error(row["actions"][:1], baseline[row["sha256"]][:1])
                    rows.append(row)
                    print(f"{row['sha256'][:12]} {row['inference_ms']:.2f} ms", flush=True)
        finally:
            memory = backend.stop_episode()
    if args.trace:
        torch = backend.torch
        with torch.cuda.profiler.profile(), torch.cuda.nvtx.range("LIBERO_PHASE6_MATCHED_CHUNK"):
            audited = backend.predict(sample)
            torch.cuda.synchronize()
        if audited["actions"] != rows[0]["actions"]:
            raise ValueError("Tracing changed the warmed action prediction")
    return {"backend": backend.health(), "warmups": args.warmups, "repeat": args.repeat, "measurements": rows,
            "inference": timing([row["inference_ms"] for row in rows]),
            "backend_call": timing([row["server_ms"] for row in rows]), "resources": memory}


def save(output, report):
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "chunks.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ("sha256", "repeat", "inference_ms", "server_ms", "prepare_ms", "post_ms")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["measurements"])


if __name__ == "__main__":
    main()
