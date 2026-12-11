"""Run the fixed LIBERO evaluation and horizon pilot against an already started Jetson service."""

import argparse
from pathlib import Path
import subprocess
import sys


EVAL_CASES = (("libero_object", 0, 43), ("libero_object", 1, 44), ("libero_spatial", 0, 42))
ADDITIONAL_CASES = (("libero_object", 2, 6501), ("libero_spatial", 2, 6502),
                    ("libero_object", 3, 6503), ("libero_spatial", 3, 6504))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-target", required=True)
    parser.add_argument("--ssh-executable", default="ssh.exe")
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--port", type=int, default=8745)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--horizon-pilot", action="store_true")
    group.add_argument("--additional", action="store_true", help="Phase 6.5 held-out initial states and seeds")
    args = parser.parse_args()
    if args.horizon_pilot:
        cases = [(*EVAL_CASES[0], horizon, 80) for horizon in (1, 4, 10)]
    else:
        cases = [(*case, 4, 280) for case in (ADDITIONAL_CASES if args.additional else EVAL_CASES)]
    for suite, init, seed, horizon, limit in cases:
        run = args.output / f"{suite}-{init}-{seed}-h{horizon}"
        power = ["--expect-power-mode", "0"] if args.additional else []
        print(f"{args.runtime}: {run.name}", flush=True)
        subprocess.run([sys.executable, "-m", "vla_jetson.libero_rollout", "--mode", "remote",
                        "--suite", suite, "--task-id", "0", "--init-state", str(init), "--seed", str(seed),
                        "--ssh-target", args.ssh_target, "--ssh-executable", args.ssh_executable,
                        "--expect-denoising-steps", str(args.denoising_steps),
                        "--expect-runtime", args.runtime, "--port", str(args.port), "--execute-actions", str(horizon),
                        "--max-steps", str(limit), "--output", str(run), *power], check=True)


if __name__ == "__main__":
    main()
