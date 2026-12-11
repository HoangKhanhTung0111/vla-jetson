"""Run the fixed LIBERO evaluation and horizon pilot against an already started Jetson service."""

import argparse
from pathlib import Path
import subprocess
import sys


EVAL_CASES = (("libero_object", 0, 43), ("libero_object", 1, 44), ("libero_spatial", 0, 42))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-target", required=True)
    parser.add_argument("--ssh-executable", default="ssh.exe")
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--port", type=int, default=8745)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon-pilot", action="store_true")
    args = parser.parse_args()
    if args.horizon_pilot:
        cases = [(*EVAL_CASES[0], horizon, 80) for horizon in (1, 4, 10)]
    else:
        cases = [(*case, 4, 280) for case in EVAL_CASES]
    for suite, init, seed, horizon, limit in cases:
        run = args.output / f"{suite}-{init}-{seed}-h{horizon}"
        print(f"{args.runtime}: {run.name}", flush=True)
        subprocess.run([sys.executable, "-m", "vla_jetson.libero_rollout", "--mode", "remote",
                        "--suite", suite, "--task-id", "0", "--init-state", str(init), "--seed", str(seed),
                        "--ssh-target", args.ssh_target, "--ssh-executable", args.ssh_executable,
                        "--expect-denoising-steps", str(args.denoising_steps),
                        "--expect-runtime", args.runtime, "--port", str(args.port), "--execute-actions", str(horizon),
                        "--max-steps", str(limit), "--output", str(run)], check=True)


if __name__ == "__main__":
    main()
