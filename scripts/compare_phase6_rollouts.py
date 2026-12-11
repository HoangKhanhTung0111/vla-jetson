"""Validate chunk reuse and summarize matched Jetson LIBERO episode groups."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from vla_jetson.benchmark_metrics import rail_energy, timing
from vla_jetson.libero_assets import WEIGHTS_SHA
from vla_jetson.libero_wire import Observation, initial_noise, validate_prediction


def inspect(folder):
    result = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    initial = (folder / "initial-observation.bin").read_bytes()
    telemetry = json.loads((folder / "policy-telemetry.json").read_text(encoding="utf-8"))
    if (not rows or len(rows) != result["steps"] or result["backend"]["weights_sha256"] != WEIGHTS_SHA
            or sha256(initial).hexdigest() != result["initial_observation_sha256"]):
        raise ValueError(f"{folder.name}: the episode is incomplete or its provenance differs")
    observation = Observation.decode(initial)
    if observation.step != 0 or observation.task != result["instruction"]:
        raise ValueError(f"{folder.name}: initial input does not match the logged task")
    validate_prediction(rows[0], observation)
    horizon = result["actions_per_chunk"]
    predictions = []
    for step, row in enumerate(rows):
        first = step - step % horizon
        if row["step"] != step or row["chunk_start"] != first or row["chunk_action_index"] != step - first:
            raise ValueError(f"{folder.name}: invalid action-chunk offset at step {step}")
        if step == first:
            if sha256(initial_noise(result["seed"], step)).hexdigest() != row["noise_sha256"]:
                raise ValueError(f"{folder.name}: incorrect initial action noise at step {step}")
            predictions.append(row)
        elif "actions" in row:
            raise ValueError(f"{folder.name}: unexpected model call at step {step}")
        action = predictions[-1]["actions"][step - first]
        if [max(-1, min(1, value)) for value in action] != row["executed_action"]:
            raise ValueError(f"{folder.name}: executed action differs from the bounded prediction")
    if (result["success"] != rows[-1]["success"] or any(row["success"] for row in rows[:-1])
            or len(predictions) != telemetry["prediction_calls"] or not (folder / "rollout.mp4").stat().st_size):
        raise ValueError(f"{folder.name}: inconsistent outcome, prediction count or video")
    if result["stop_reason"] == "step_limit" and len(rows) != result["trial_limit"]:
        raise ValueError(f"{folder.name}: saved trace did not reach the declared step limit")
    samples = telemetry["tegrastats"]
    board = rail_energy(samples, telemetry["duration_ms"], len(predictions))
    if board != telemetry.get("board_energy_estimate"):
        raise ValueError(f"{folder.name}: saved board energy does not replay")
    return {key: result[key] for key in ("suite", "task_id", "seed", "init_state", "trial_limit", "initial_observation_sha256",
                                         "actions_per_chunk", "success", "steps", "stop_reason", "simulated_seconds")} | {
        "runtime": result["backend"].get("runtime", "torch"),
        "denoising_steps": result["backend"]["denoising_steps"],
        "power_mode": result["backend"].get("power_mode"),
        "predictions": len(predictions), "inference": timing([row["inference_ms"] for row in predictions]),
        "service_seconds": telemetry["duration_ms"] / 1000,
        "step_hz_on_jetson_clock": 1000 * len(rows) / telemetry["duration_ms"],
        "client_seconds_raw": result["wall_seconds"],
        "board_energy_joules": board["estimated_board_joules"],
        "board_energy_joules_per_step": board["estimated_board_joules"] / len(rows),
        "mean_power_watts": mean(row["vdd_in_mw"] for row in samples if row["vdd_in_mw"] is not None) / 1000,
        "peak_ram_mib": max(row["ram_used_mib"] for row in samples if row["ram_used_mib"] is not None),
        "peak_gpu_c": max(row["gpu_temperature_c"] for row in samples if row["gpu_temperature_c"] is not None),
        "peak_cuda_allocated_bytes": telemetry["cuda_peak_allocated_bytes"],
        "peak_cuda_reserved_bytes": telemetry["cuda_peak_reserved_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fields = ("suite", "task_id", "seed", "init_state", "trial_limit", "initial_observation_sha256")
    cases = []
    for folders in args.case:
        rows = [inspect(folder) for folder in folders]
        if len({tuple(run[key] for key in fields) for run in rows}) != 1:
            raise ValueError("A comparison case must use the same initial observation and step cap")
        cases.append(rows)
    args.output.write_text(json.dumps({"cases": cases}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
