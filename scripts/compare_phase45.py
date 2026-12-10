"""Audit split identity, freeze validation selection and report held-out outcomes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from scripts.compare_phase3 import load, predictions, snapshots
from vla_jetson.benchmark_metrics import action_error
from vla_jetson.phase45_data import splits
from vla_jetson.smolvla_assets import sha256


RUNS = {
    "fp16-start": ("fit/weighted", "fp16"), "fp16-end": ("fit/weighted", "fp16"),
    "weighted-target10": ("fit/weighted", "target10"), "vanilla-target10": ("fit/vanilla", "target10"),
    "weighted-hardware": ("fit/weighted", "hardware"), "vanilla-hardware": ("fit/vanilla", "hardware"),
    "sequential": ("sequential/weighted", "sequential"),
}
MATCHED_VANILLA = {"weighted-target10": "vanilla-target10", "weighted-hardware": "vanilla-hardware",
                   "sequential": "vanilla-target10"}
CONTROL = ("fp16-start", "fp16-end")
PARETO = ("archive_bytes", "mean_ms", "cuda_allocated_bytes", "demo_rmse", "drift_mae")


def frontier(rows, objectives=PARETO):
    def dominates(left, right):
        return all(left[key] <= right[key] for key in objectives) and any(left[key] < right[key] for key in objectives)

    return [row["variant"] for row in rows if not any(dominates(other, row) for other in rows)]


def summarize(root, split, labels, freeze):
    baseline = load(root, "fp16-start")
    comparison = predictions(baseline)
    rows, per_joint, ranked = [], [], {}
    for label in labels:
        result = load(root, label)
        if ((result["phase45"]["split"] != split or result["assets"]["dataset"]["episodes"] != list(splits()[split]))
                or any(result[key] != baseline[key] for key in ("settings", "source_sha256", "evaluation_sha256", "assets", "versions"))
                or snapshots(result, pair_noise=True) != snapshots(baseline, pair_noise=True)):
            raise ValueError(f"{split} settings or observations changed in {label}")
        if split == "heldout" and result["phase45"]["freeze_sha256"] != freeze:
            raise ValueError(f"{label} was evaluated with a different selection receipt")
        actual = predictions(result)
        if label in CONTROL and actual != comparison:
            raise ValueError("Bracketing FP16 predictions differ")
        if result["model"]["dtype_probe_drift"]["mae"] or result["phase3"]["probe_drift"]["mae"]:
            raise ValueError(f"Instrumentation changed the output in {label}")
        phase = result["phase4"]
        ranked[label] = {name: row["rank"] for name, row in phase["layers"].items()}
        drift = action_error(actual, comparison)
        quality = result["quality"]["policy"]
        metrics = result["timing"]["policy"]
        rows.append({"variant": label, "layers": len(ranked[label]), "parameters": phase["parameters"],
                     "archive_bytes": phase["archive"]["bytes"], "calibration_anchor_flops": phase["eligible_linear_flops"],
                     "mean_ms": metrics["mean_ms"], "p50_ms": metrics["p50_ms"], "p95_ms": metrics["p95_ms"],
                     "pipeline_mean_ms": result["timing"]["pipeline"]["mean_ms"], "chunks_per_second": metrics["chunks_per_second"],
                     "cuda_allocated_bytes": result["memory"]["cuda"]["peak_allocated_bytes"],
                     "cuda_reserved_bytes": result["memory"]["cuda"]["peak_reserved_bytes"],
                     "system_ram_mib": result["telemetry"]["ram_used_mib"]["peak"],
                     "mean_board_w": result["telemetry"]["vdd_in_mw"]["mean"] / 1000,
                     "gpu_peak_c": result["telemetry"]["gpu_temperature_c"]["peak"],
                     "estimated_joules": result["energy"]["estimated_joules_per_chunk"],
                     "demo_mae": quality["full_chunk"]["mae"], "demo_rmse": quality["full_chunk"]["rmse"],
                     "drift_mae": drift["mae"], "drift_rmse": drift["rmse"]})
        for i, joint in enumerate(result["settings"]["action_joint_order"]):
            paired = action_error([[step[i]] for step in actual], [[step[i]] for step in comparison])
            demo = quality["full_chunk_by_dimension"][joint]
            per_joint.append({"variant": label, "joint": joint, "demo_mae": demo["mae"], "demo_rmse": demo["rmse"],
                              "drift_mae": paired["mae"], "drift_rmse": paired["rmse"]})
    for weighted, vanilla in MATCHED_VANILLA.items():
        if weighted in ranked and vanilla in ranked and ranked[weighted] != ranked[vanilla]:
            raise ValueError(f"{weighted} and {vanilla} differ in layers or ranks")
    control = rows[0] | {"variant": "fp16", "mean_ms": mean(row["mean_ms"] for row in rows if row["variant"] in CONTROL)}
    rmse_bound = 1.05 * control["demo_rmse"]
    for row in [control, *rows]:
        row["archive_reduction"] = 1 - row["archive_bytes"] / control["archive_bytes"]
        row["quality_ratio"] = max(row["demo_rmse"] / rmse_bound, row["drift_mae"] / 2.73)
        row["passes_quality"] = row["quality_ratio"] <= 1
        row["meets_all_targets"] = row["passes_quality"] and row["archive_reduction"] >= 0.10 and row["mean_ms"] <= control["mean_ms"]
    variants = [row for row in rows if row["variant"] not in CONTROL]
    items = [control, *variants]
    return {"reference": control, "runs": rows, "quality_limits": {"drift_mae": 2.73, "demo_rmse_ratio": 1.05,
             "demo_rmse_absolute": rmse_bound}, "hold_state": baseline["quality"]["hold_current_state"]["full_chunk"],
            "pareto_objectives": PARETO, "pareto": frontier(items),
            "quality_filtered_pareto": frontier([row for row in items if row["passes_quality"]])}, per_joint


def freeze_choice(report, output, validation_file):
    weighted = [row for row in report["runs"] if row["variant"] in MATCHED_VANILLA]
    all_targets = [row for row in weighted if row["meets_all_targets"]]
    quality = [row for row in weighted if row["passes_quality"]]
    if all_targets or quality:
        chosen = min(all_targets or quality, key=lambda row: (-row["archive_reduction"], row["mean_ms"]))
        status = "all-targets" if all_targets else "quality-only"
    else:
        chosen = min(weighted, key=lambda row: (row["quality_ratio"], -row["archive_reduction"], row["mean_ms"]))
        status = "negative-confirmation"
    label = chosen["variant"]
    names = ("fp16-start", label, MATCHED_VANILLA[label], "fp16-end")
    planned = {}
    for name in names:
        path, plan = RUNS[name]
        planned[name] = {"bundle": path, "plan": plan, "bundle_sha256": sha256(output / path / "spectra.json")}
    return {"status": status, "selected": label, "validation_sha256": sha256(validation_file),
            "episodes": list(splits()["heldout"]), "heldout_runs": planned}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "heldout"), required=True)
    args = parser.parse_args()
    split = args.split
    root = args.root / split
    frozen = args.root / "freeze.json"
    if split == "heldout":
        receipt = json.loads(frozen.read_text(encoding="utf-8"))
        if receipt["validation_sha256"] != sha256(args.root / "validation/comparison.json"):
            raise ValueError("The frozen validation report changed")
        names = tuple(receipt["heldout_runs"])
    else:
        names = ("fp16-start", "weighted-target10", "vanilla-target10", "weighted-hardware", "vanilla-hardware",
                 "sequential", "fp16-end")
    report, dimensions = summarize(root, split, names, sha256(frozen) if split == "heldout" else None)
    comparison = root / "comparison.json"
    if split == "validation" and frozen.exists():
        raise FileExistsError("Holdout selection is already frozen")
    comparison.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for filename, rows in (("variants.csv", report["runs"]), ("per-dimension.csv", dimensions)):
        with (root / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if split == "validation":
        receipt = freeze_choice(report, args.root, comparison)
        with frozen.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(receipt["status"], receipt["selected"], flush=True)


if __name__ == "__main__":
    main()
