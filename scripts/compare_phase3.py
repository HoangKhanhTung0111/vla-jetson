"""Compare matched Phase 3 runs and emit portable summary and per-joint CSVs."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from vla_jetson.benchmark_metrics import action_error

RUNS = ("fp16", "w8a16", "w4a16", "fake-w4a16", "vision-w4a16", "language-w4a16",
        "expert-w4a16", "projections-w4a16", "selective", "w8a8-qdq")


def snapshots(report: dict, *, pair_noise: bool) -> list:
    keys = ("episode", "frame", "seed", "state", "target")
    if pair_noise:
        keys += ("noise_sha256",)
    return [tuple(row[key] for key in keys) for row in report["trials"]]


def predictions(report: dict) -> list:
    return [step for row in report["trials"] for step in row["prediction"]]


def load(root: Path, name: str) -> dict:
    return json.loads((root / name / "benchmark.json").read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(runs: Path, historical: Path, destination: Path) -> dict:
    baseline = load(runs, "fp16")
    previous_fp32, previous_fp16 = (load(historical, name) for name in ("1-fp32", "1-fp16"))
    for prior in (previous_fp32, previous_fp16):
        if snapshots(prior, pair_noise=False) != snapshots(baseline, pair_noise=False):
            raise ValueError("Phase 3 windows, targets or seeds differ from Phase 2.5")
        for key in ("assets", "evaluation_sha256", "versions"):
            if prior[key] != baseline[key]:
                raise ValueError(f"Baseline differs from Phase 2.5 in {key}")
        for key in prior["settings"].keys() - {"precision", "cuda_autocast_dtype"}:
            if prior["settings"][key] != baseline["settings"][key]:
                raise ValueError(f"Measurement setting differs from Phase 2.5: {key}")
    fp16_predictions = predictions(baseline)
    fp32_predictions = predictions(previous_fp32)
    if predictions(previous_fp16) != fp16_predictions:
        raise ValueError("Explicit-noise floating-point control failed to replay the Phase 2.5 FP16 outputs")
    original, reloaded = (load(runs, name) for name in ("smoke-w4", "reload-w4"))
    if snapshots(original, pair_noise=True) != snapshots(reloaded, pair_noise=True) or predictions(original) != predictions(reloaded):
        raise ValueError("Reloaded INT4 smoke outputs differ from the exported original")

    summary = {}
    variants, dimensions = [], []
    total = baseline["model"]["parameters"]
    for name in RUNS:
        run = load(runs, name)
        if snapshots(run, pair_noise=True) != snapshots(baseline, pair_noise=True):
            raise ValueError(f"Window or initial-noise mismatch in {name}")
        for key in ("assets", "evaluation_sha256", "versions", "settings", "source_sha256"):
            if run[key] != baseline[key]:
                raise ValueError(f"Model or measurement setting differs in {name}: {key}")
        details = run["phase3"]
        prep = details["preparation"]
        if (prep["plan"] if prep else "fp16") != name:
            raise ValueError(f"Wrong quantization plan in {name}")
        if details["probe_drift"]["mae"] != 0 or run["model"]["dtype_probe_drift"]["mae"] != 0:
            raise ValueError(f"Instrumented output differed from its measured result in {name}")
        affected = defaultdict(int)
        if prep:
            for layer in prep["layers"].values():
                affected[layer["component"]] += layer["weight_parameters"]
        unpack = defaultdict(lambda: {"cuda_span_ms": 0.0, "calls": 0})
        for record in details["materialization"]:
            item = unpack[record["reason"]]
            item["calls"] += 1
            item["cuda_span_ms"] += record["cuda_span_ms"]
        active = {record["layer"] for record in details["materialization"]}
        paired = predictions(run)
        delta_fp16 = action_error(paired, fp16_predictions)
        delta_fp32 = action_error(paired, fp32_predictions)
        quality = run["quality"]["policy"]
        row = {
            "variant": name, "archive_bytes": details["archive"]["bytes"],
            "packed_parameters": prep["packed_parameters"] if prep else 0,
            "quantized_parameters": prep["numerically_quantized_parameters"] if prep else 0,
            "packed_fraction": (prep["packed_parameters"] / total) if prep else 0,
            "materialized_parameters_on_probe": sum(prep["layers"][key]["weight_parameters"] for key in active),
            **run["timing"]["policy"], "pipeline_mean_ms": run["timing"]["pipeline"]["mean_ms"],
            "peak_ram_mib": run["telemetry"]["ram_used_mib"]["peak"],
            "peak_cuda_allocated_bytes": run["memory"]["cuda"]["peak_allocated_bytes"],
            "peak_cuda_reserved_bytes": run["memory"]["cuda"]["peak_reserved_bytes"],
            "mean_board_power_w": run["energy"]["estimated_board_joules"] / run["measured_window_seconds"],
            "peak_board_power_w": run["telemetry"]["vdd_in_mw"]["peak"] / 1000,
            "peak_gpu_c": run["telemetry"]["gpu_temperature_c"]["peak"],
            "estimated_j_per_chunk": run["energy"]["estimated_joules_per_chunk"],
            "first_mae": quality["first_action"]["mae"], "first_rmse": quality["first_action"]["rmse"],
            "full_mae": quality["full_chunk"]["mae"], "full_rmse": quality["full_chunk"]["rmse"],
            "drift_fp16_mae": delta_fp16["mae"], "drift_fp16_rmse": delta_fp16["rmse"],
            "drift_fp32_mae": delta_fp32["mae"], "drift_fp32_rmse": delta_fp32["rmse"],
            "dequant_span_ms_on_probe": sum(item["cuda_span_ms"] for item in unpack.values()),
        }
        variants.append(row)
        summary[name] = {**row, "quantized_parameters_by_component": dict(affected),
                         "materialization_by_reason": dict(unpack),
                         "drift_fp16": delta_fp16, "drift_fp32": delta_fp32,
                         "quality": run["quality"], "archive_sha256": details["archive"]["sha256"]}
        for scope in ("first_action", "full_chunk"):
            for joint, error in quality[f"{scope}_by_dimension"].items():
                dimensions.append({"variant": name, "scope": scope, "joint": joint, **error})
    references = {"historical_fp32": previous_fp32["quality"]["policy"],
                  "hold_state": baseline["quality"]["hold_current_state"]}
    for variant, scores in references.items():
        for scope in ("first_action", "full_chunk"):
            for joint, error in scores[f"{scope}_by_dimension"].items():
                dimensions.append({"variant": variant, "scope": scope, "joint": joint, **error})
    result = {"windows": len(baseline["trials"]), "reference_fp16_exact_replay": True, "archive_exact_replay": True,
              "reference_quality": references, "runs": summary}
    write_csv(destination / "variants.csv", variants)
    write_csv(destination / "per_dimension.csv", dimensions)
    (destination / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    compare(args.runs, args.historical, args.output)


if __name__ == "__main__":
    main()
