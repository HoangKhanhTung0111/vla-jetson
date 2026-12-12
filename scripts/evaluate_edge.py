"""Run a bounded matched two-profile LIBERO pilot through the gRPC edge."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.benchmark_edge import PROFILES
from scripts.evaluate_phase6 import ADDITIONAL_CASES
from vla_jetson import edge_pb2 as pb
from vla_jetson.edge_client import EdgeClient
from vla_jetson.libero_rollout import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--cases", type=int, choices=range(1, len(ADDITIONAL_CASES) + 1), default=2)
    parser.add_argument("--max-steps", type=int, default=280)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("Trial limit must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = ADDITIONAL_CASES[:args.cases]
    client = EdgeClient(f"127.0.0.1:{args.port}")
    rows, initial = [], {}
    try:
        for profile in args.profiles:
            number, _, runtime, steps = PROFILES[profile]
            client.select(number)
            for asynchronous in (False, True):
                mode = "prefetch-one-step" if asynchronous else "synchronous"
                schedule = ["--async-prefetch"] if asynchronous else []
                for suite, init, seed in cases:
                    run = args.output / profile / mode / f"{suite}-{init}-{seed}"
                    print(f"{profile} {mode} {suite} {seed}", flush=True)
                    subprocess.run([sys.executable, "-m", "vla_jetson.libero_rollout", "--mode", "grpc",
                                    "--suite", suite, "--task-id", "0", "--init-state", str(init),
                                    "--seed", str(seed), "--expect-denoising-steps", str(steps),
                                    "--expect-runtime", runtime, "--port", str(args.port), "--execute-actions", "4",
                                    "--max-steps", str(args.max_steps), "--expect-power-mode", "0",
                                    "--output", str(run), *schedule], check=True)
                    episode = json.loads((run / "episode.json").read_text(encoding="utf-8"))
                    digest = episode["initial_observation_sha256"]
                    if initial.setdefault((suite, init, seed), digest) != digest:
                        raise ValueError("Matched case did not reuse the initial observation and noise")
                    rows.append({"profile": profile, "path": run.relative_to(args.output).as_posix(), **episode})
                    write_json(args.output / "episodes.json", rows)
    finally:
        try:
            client.select(pb.UNLOADED)
        finally:
            client.close()


if __name__ == "__main__":
    main()
