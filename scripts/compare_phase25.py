"""Verify trial parity and summarize the two Phase 2.5 precision sweeps."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from vla_jetson.benchmark_metrics import action_error, quality, timing

SWEEPS = (("fp32", "fp16", "bf16"), ("bf16", "fp16", "fp32"))


def trial_identity(report: dict) -> list:
    return [(row["episode"], row["frame"], row["seed"], row["state"], row["target"])
            for row in report["trials"]]


def invariant_configuration(report: dict) -> dict:
    allowed_changes = {"precision", "cuda_autocast_dtype"}
    return {
        "assets": report["assets"], "evaluation_sha256": report["evaluation_sha256"],
        "settings": {key: value for key, value in report["settings"].items() if key not in allowed_changes},
        "versions": report["versions"], "source_sha256": report["source_sha256"],
        "checkpoint_storage": report["model"]["storage_by_dtype"],
    }


def stage_summary(chunks: list[dict]) -> dict:
    totals = defaultdict(list)
    peaks = defaultdict(list)
    for chunk in chunks:
        per_chunk = defaultdict(float)
        for event in chunk["stages"]:
            key = event["stage"]
            per_chunk[key] += event["cuda_elapsed_ms"]
            peaks[key].append(event["peak_allocated_bytes"] - event["allocated_before_bytes"])
        for key, elapsed in per_chunk.items():
            totals[key].append(elapsed)
        totals["vision_within_prefix"].append(sum(chunk["vision_cuda_elapsed_ms"]))
    return {key: {"mean_cuda_elapsed_ms_per_chunk": mean(values),
                  "max_extra_allocated_bytes": max(peaks[key]) if peaks[key] else None}
            for key, values in totals.items()}


def compare(directory: Path) -> dict:
    reports = {}
    for index, sequence in enumerate(SWEEPS, start=1):
        for precision in sequence:
            key = f"{index}-{precision}"
            reports[key] = json.loads((directory / key / "benchmark.json").read_text(encoding="utf-8"))
    baseline = reports["1-fp32"]
    identity = trial_identity(baseline)
    invariant = invariant_configuration(baseline)
    for key, run in reports.items():
        if run["settings"]["precision"] != key.split("-", 1)[1]:
            raise ValueError(f"Run label and runtime precision disagree in {key}")
        if trial_identity(run) != identity or invariant_configuration(run) != invariant:
            raise ValueError(f"Configuration or evaluation sample differs in {key}")

    summaries = {}
    for precision in SWEEPS[0]:
        runs = [reports[f"{index}-{precision}"] for index in (1, 2)]
        trials = [row for run in runs for row in run["trials"]]
        reference = [row for index in (1, 2) for row in reports[f"{index}-fp32"]["trials"]]
        predictions = [step for row in trials for step in row["prediction"]]
        fp32_predictions = [step for row in reference for step in row["prediction"]]
        summaries[precision] = {
            "policy_timing": timing([row["policy_ms"] for row in trials]),
            "pipeline_timing": timing([row["pipeline_ms"] for row in trials]),
            "policy_mean_ms_each_run": [run["timing"]["policy"]["mean_ms"] for run in runs],
            "peak_ram_mib": max(run["telemetry"]["ram_used_mib"]["peak"] for run in runs),
            "peak_allocated_bytes": max(run["memory"]["cuda"]["peak_allocated_bytes"] for run in runs),
            "peak_reserved_bytes": max(run["memory"]["cuda"]["peak_reserved_bytes"] for run in runs),
            "mean_input_power_w": sum(run["energy"]["estimated_board_joules"] for run in runs)
            / sum(run["measured_window_seconds"] for run in runs),
            "peak_input_power_w": max(run["telemetry"]["vdd_in_mw"]["peak"] for run in runs) / 1000,
            "peak_gpu_temperature_c": max(run["telemetry"]["gpu_temperature_c"]["peak"] for run in runs),
            "estimated_joules_per_chunk": sum(run["energy"]["estimated_board_joules"] for run in runs) / len(trials),
            "worst_power_sample_gap_ms": max(run["energy"]["max_gap_ms"] for run in runs),
            "demonstration_error": quality(trials, baseline["settings"]["action_joint_order"]),
            "drift_from_paired_fp32": action_error(predictions, fp32_predictions),
            "phase_profile": stage_summary(runs[0]["profile"]),
        }
    return {"unique_windows": len(identity), "sweep_order": SWEEPS, "configuration": invariant, "precisions": summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.runs), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
