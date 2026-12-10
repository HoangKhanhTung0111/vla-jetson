"""Pair Phase 3.5 runs with the measured Phase 3 inputs and output controls."""

import argparse
import csv
import json
from pathlib import Path

from scripts.compare_phase3 import load, predictions, snapshots
from vla_jetson.benchmark_metrics import action_error

CASES = ("fp16-control", "expert-int4", "language-int8", "mixed-native", "stage-w8", "stage-w4")


def compare(root: Path, historical: Path) -> dict:
    baseline = load(root, "fp16-control")
    previous = load(historical, "fp16")
    identity = snapshots(previous, pair_noise=True)
    if snapshots(baseline, pair_noise=True) != identity or predictions(previous) != predictions(baseline):
        raise ValueError("Phase 3.5 FP16 did not replay the validated Phase 3 control")
    run_rows = []
    failed = {}
    for label in CASES:
        exit_code = int((root / f"{label}.exit").read_text())
        if exit_code:
            failed[label] = exit_code
            continue
        report = load(root, label)
        if snapshots(report, pair_noise=True) != identity:
            raise ValueError(f"Inputs or initial noise differ in {label}")
        for key in ("assets", "evaluation_sha256", "versions", "settings", "source_sha256"):
            if report[key] != baseline[key]:
                raise ValueError(f"Configuration differs in {label}: {key}")
        if report["model"]["dtype_probe_drift"]["mae"] != 0:
            raise ValueError(f"The dtype audit perturbed the output in {label}")
        phase = report.get("phase35", {})
        if label.startswith("stage-"):
            source = load(historical, {"stage-w8": "w8a16", "stage-w4": "w4a16"}[label])
            if (predictions(report) != predictions(source)
                    or report["phase3"]["archive"] != source["phase3"]["archive"]):
                raise ValueError(f"Staged archive changed the archived weights or outputs in {label}")
        drift = action_error(predictions(report), predictions(previous))
        run_rows.append({
            "variant": label, "archive_bytes": report["phase3"]["archive"]["bytes"],
            "policy_mean_ms": report["timing"]["policy"]["mean_ms"],
            "pipeline_mean_ms": report["timing"]["pipeline"]["mean_ms"],
            "policy_p95_ms": report["timing"]["policy"]["p95_ms"],
            "chunks_per_second": report["timing"]["policy"]["chunks_per_second"],
            "peak_cuda_allocated_bytes": report["memory"]["cuda"]["peak_allocated_bytes"],
            "peak_cuda_reserved_bytes": report["memory"]["cuda"]["peak_reserved_bytes"],
            "sampled_ram_mib": report["telemetry"]["ram_used_mib"]["peak"],
            "gpu_peak_temperature_c": report["telemetry"]["gpu_temperature_c"]["peak"],
            "estimated_j_per_chunk": report["energy"]["estimated_joules_per_chunk"],
            "demo_mae": report["quality"]["policy"]["full_chunk"]["mae"],
            "demo_rmse": report["quality"]["policy"]["full_chunk"]["rmse"],
            "drift_mae": drift["mae"], "drift_rmse": drift["rmse"],
            "staging_ms": phase.get("staging_ms"), "packed_cuda_parameters": phase.get("packed_parameters", 0),
        })
    control = run_rows[0]
    latency_candidates = [row for row in run_rows if row["drift_mae"] <= 0.5
                          and row["policy_mean_ms"] <= 1.05 * control["policy_mean_ms"]
                          and row["demo_rmse"] <= 1.05 * control["demo_rmse"]]
    memory_candidates = [row for row in run_rows if row["packed_cuda_parameters"]
                         and row["drift_mae"] <= 2.73 and row["demo_rmse"] <= 1.05 * control["demo_rmse"]]
    return {
        "results": run_rows, "failed": failed,
        "latency_policy": {"max_drift_mae": 0.5, "max_latency_ratio": 1.05, "max_demo_rmse_ratio": 1.05,
                           "selection": min(latency_candidates, key=lambda row: row["archive_bytes"])["variant"]},
        "packed_policy": {"max_drift_mae": 2.73, "max_demo_rmse_ratio": 1.05,
                          "selection": min(memory_candidates, key=lambda row: row["policy_mean_ms"])["variant"]
                          if memory_candidates else None},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.runs, args.historical)
    (args.runs / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.runs / "variants.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["results"][0]))
        writer.writeheader()
        writer.writerows(result["results"])


if __name__ == "__main__":
    main()
