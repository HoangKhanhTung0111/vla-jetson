"""Audit matched Phase 4 results and calculate rank, quality, and latency frontiers."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from scripts.compare_phase3 import load, predictions, snapshots
from vla_jetson.benchmark_metrics import action_error


CASES = ("fp16-start", "rank-75", "expert-75", "rank-25", "vision-75", "rank-90", "language-75",
         "rank-50", "energy-95", "selective-8", "fp16-end", "selective-8-reload", "selective-1")
MATCH = ("assets", "evaluation_sha256", "settings", "versions")


def policy_sources(report: dict) -> dict:
    # This prototype is only imported by the standalone TT probe.
    return {name: digest for name, digest in report["source_sha256"].items() if name != "tensor_train.py"}


def frontier(rows: list[dict]) -> list[str]:
    def dominates(a, b):
        return (a["archive_bytes"] <= b["archive_bytes"] and a["policy_mean_ms"] <= b["policy_mean_ms"]
                and (a["archive_bytes"] < b["archive_bytes"] or a["policy_mean_ms"] < b["policy_mean_ms"]))

    return [row["variant"] for row in sorted(rows, key=lambda item: -item["archive_bytes"])
            if not any(dominates(other, row) for other in rows)]


def compare(root: Path, historical: Path, spectra: dict) -> tuple[dict, list[dict]]:
    reference = load(historical, "fp16-control")
    baseline = load(root, "fp16-start")
    identity = snapshots(reference, pair_noise=True)
    expected = predictions(reference)
    for key in MATCH:
        if baseline[key] != reference[key]:
            raise ValueError(f"Configuration {key} differs from Phase 3.5")
    rows, failed, dimensions = [], {}, []
    for label in CASES:
        marker = root / f"{label}.exit"
        if label == "selective-1" and not marker.exists():
            continue
        code = int(marker.read_text())
        if code:
            failed[label] = code
            continue
        result = load(root, label)
        if (snapshots(result, pair_noise=True) != identity or any(result[key] != baseline[key] for key in MATCH)
                or policy_sources(result) != policy_sources(baseline)):
            raise ValueError(f"Phase 3.5 inputs or paired Phase 4 environment changed in {label}")
        predicted = predictions(result)
        if label in ("fp16-start", "fp16-end") and predicted != expected:
            raise ValueError(f"{label} did not reproduce Phase 3.5 FP16")
        if label == "selective-8-reload":
            original = load(root, "selective-8")
            if predicted != predictions(original) or result["phase4"]["layers"] != original["phase4"]["layers"]:
                raise ValueError("Reload changed the factorized policy")
        if result["model"]["dtype_probe_drift"]["mae"] or result["phase3"]["probe_drift"]["mae"]:
            raise ValueError(f"Output changed with instrumentation in {label}")
        quality = result["quality"]["policy"]
        drift = action_error(predicted, expected)
        phase = result["phase4"]
        anchor = phase["flop_reference"]
        if any(anchor[key] != result["trials"][0][key] for key in anchor):
            raise ValueError(f"The FLOP accounting used a different reference window in {label}")
        row = {"variant": label, "plan": phase["plan"], "replaced_layers": len(phase["layers"]),
               "parameters": phase["parameters"], "archive_bytes": phase["archive"]["bytes"],
               "linear_flops": phase["eligible_linear_flops"], "dense_linear_flops": phase["dense_eligible_linear_flops"],
               "policy_mean_ms": result["timing"]["policy"]["mean_ms"], "policy_p50_ms": result["timing"]["policy"]["p50_ms"],
               "policy_p95_ms": result["timing"]["policy"]["p95_ms"], "pipeline_mean_ms": result["timing"]["pipeline"]["mean_ms"],
               "chunks_per_second": result["timing"]["policy"]["chunks_per_second"],
               "cuda_allocated_bytes": result["memory"]["cuda"]["peak_allocated_bytes"],
               "cuda_reserved_bytes": result["memory"]["cuda"]["peak_reserved_bytes"],
               "system_ram_mib": result["telemetry"]["ram_used_mib"]["peak"],
               "input_power_w": result["telemetry"]["vdd_in_mw"]["mean"] / 1000,
               "gpu_peak_c": result["telemetry"]["gpu_temperature_c"]["peak"],
               "joules_per_chunk": result["energy"]["estimated_joules_per_chunk"],
               "demo_mae": quality["full_chunk"]["mae"], "demo_rmse": quality["full_chunk"]["rmse"],
               "drift_mae": drift["mae"], "drift_rmse": drift["rmse"]}
        rows.append(row)
        for index, joint in enumerate(result["settings"]["action_joint_order"]):
            errors = quality["full_chunk_by_dimension"][joint]
            difference = action_error([[step[index]] for step in predicted], [[step[index]] for step in expected])
            dimensions.append({"variant": label, "action_dimension": joint, "demo_mae": errors["mae"],
                               "demo_rmse": errors["rmse"], "drift_mae": difference["mae"], "drift_rmse": difference["rmse"]})
    controls = [row for row in rows if row["variant"] in ("fp16-start", "fp16-end")]
    if len(controls) != 2:
        raise ValueError("Both bracketing FP16 controls are required")
    control = controls[0] | {"variant": "fp16", "policy_mean_ms": mean(row["policy_mean_ms"] for row in controls)}
    limits = {"maximum_drift_mae": 2.73, "maximum_demo_rmse_ratio": 1.05}
    candidates = [control]
    for row in rows:
        row["passes_quality_limits"] = (row["drift_mae"] <= limits["maximum_drift_mae"]
                                        and row["demo_rmse"] <= limits["maximum_demo_rmse_ratio"] * control["demo_rmse"])
        if row not in controls and row["variant"] != "selective-8-reload":
            candidates.append(row)
    control["passes_quality_limits"] = True
    analysis = {}
    for component in ("vision", "language", "expert"):
        for population in ("all", "mlp"):
            entries = [row for row in spectra["layers"].values()
                       if row["component"] == component and (population == "all" or "factor_file" in row)]
            analysis[f"{component}-{population}"] = {"layers": len(entries),
                "median_rank_fraction_for_energy": {str(level): median(row["rank_for_energy"][str(level)] / min(row["shape"])
                                                                        for row in entries) for level in (50, 90, 95, 99)},
                "median_retained_at_budget": {str(value): median(row["budgets"][str(value)]["retained_energy"]
                                                                 for row in entries) for value in (25, 50, 75, 90)}}
    return {"cases": rows, "not_measured": failed, "reference": control, "quality_limits": limits,
            "pareto_unconstrained": frontier(candidates),
            "pareto_quality_filtered": frontier([row for row in candidates if row["passes_quality_limits"]]),
            "spectra_summary": analysis}, dimensions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    args = parser.parse_args()
    spectra = json.loads((args.runs / "bundle/spectra.json").read_text(encoding="utf-8"))
    results, dimensions = compare(args.runs, args.historical, spectra)
    (args.runs / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, rows in (("variants.csv", results["cases"]), ("per-dimension.csv", dimensions)):
        with (args.runs / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
