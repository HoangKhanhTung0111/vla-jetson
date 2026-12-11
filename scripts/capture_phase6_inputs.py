"""Collect separate calibration and validation inputs from short live FP16 LIBERO rollouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


CASES = (
    ("calibration", "libero_object", 1, 3, 5101),
    ("calibration", "libero_spatial", 1, 4, 5102),
    ("calibration", "libero_goal", 0, 5, 5103),
    ("validation", "libero_object", 2, 6, 6101),
    ("validation", "libero_spatial", 2, 7, 6102),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = []
    for split, suite, task, init, seed in CASES:
        folder = Path(split) / f"{suite}-{task}-{init}-{seed}"
        episode = args.output / folder
        subprocess.run([sys.executable, "-m", "vla_jetson.libero_rollout", "--mode", "local",
                        "--suite", suite, "--task-id", str(task), "--init-state", str(init), "--seed", str(seed),
                        "--execute-actions", "4", "--max-steps", "24", "--capture-every", "4",
                        "--warmups", "1", "--output", str(episode)], check=True)
        for path in sorted((episode / "observations").glob("*.bin")):
            receipt.append({"path": path.relative_to(args.output).as_posix(), "split": split, "suite": suite,
                            "task": task, "init": init, "seed": seed, "step": int(path.stem),
                            "sha256": sha256(path.read_bytes()).hexdigest()})
    (args.output / "inputs.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
