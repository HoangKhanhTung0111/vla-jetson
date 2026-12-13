"""Publish the safe episode fields from a validated paired LIBERO-Object audit CSV."""

import argparse
import csv
from datetime import date
import json
from pathlib import Path

from vla_jetson.benchmark_data import CHECKPOINT, object_quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    with args.paired_csv.open(encoding="utf-8", newline="") as stream:
        rows = [{"task": int(row["task"]), "state": int(row["state"]), "seed": int(row["seed"]),
                 "initial_sha256": row["initial_sha256"], "prompt": row["prompt"],
                 "reference_steps": int(row["reference_steps"]), "speed_steps": int(row["speed_steps"]),
                 "reference_success": {"True": True, "False": False}[row["reference_success"]],
                 "speed_success": {"True": True, "False": False}[row["speed_success"]]} for row in csv.DictReader(stream)]
    receipt = {"checkpoint": CHECKPOINT, "run_date": args.date.isoformat(),
               "protocol": {"suite": "libero_object", "horizon": 10, "step_cap": 280, "seed_start": 42,
                            "init_states": list(range(10)), "control_hz": 20, "settle_steps": 10,
                            "reference": "Unoptimized PyTorch · RTX 4050 Laptop GPU",
                            "speed": "Speed-first · Jetson Orin NX 16GB"},
               "episodes": sorted(rows, key=lambda row: (row["task"], row["state"]))}
    object_quality(receipt)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
