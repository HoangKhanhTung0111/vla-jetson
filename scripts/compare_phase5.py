"""Audit actual closed-loop traces and summarize matched LIBERO pilot runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from vla_jetson.benchmark_metrics import action_error, rail_energy, timing
from vla_jetson.libero_assets import REVISION, WEIGHTS_SHA
from vla_jetson.libero_wire import (ACTION_DIM, HORIZON, Observation, finite_values, initial_noise,
                                  validate_prediction)


def inspect(run: Path):
    result = json.loads((run / "episode.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    payload = (run / "initial-observation.bin").read_bytes()
    initial = Observation.decode(payload)
    if (result["initial_observation_sha256"] != sha256(payload).hexdigest() or initial.task != result["instruction"]
            or initial.step != 0 or len(steps) != result["steps"] or not steps
            or result["backend"]["revision"] != REVISION or result["backend"]["weights_sha256"] != WEIGHTS_SHA
            or result["actions_per_chunk"] != 1 or result["policy"]["prediction_calls"] != len(steps)):
        raise ValueError(f"Missing or inconsistent rollout data for {run.name}")
    for index, row in enumerate(steps):
        if (row["step"] != index or row["noise_sha256"] != sha256(initial_noise(result["seed"], index)).hexdigest()
                or len(row["actions"]) != HORIZON or not all(finite_values(action, ACTION_DIM) for action in row["actions"])
                or not finite_values(row["executed_action"], ACTION_DIM)
                or row["executed_action"] != [min(1, max(-1, x)) for x in row["actions"][0]]):
            raise ValueError(f"Unexpected noise, step or executed action in {run.name}, step {index}")
    validate_prediction(steps[0], initial)
    last = steps[-1]
    if result["success"] != last["success"] or any(row["success"] for row in steps[:-1]):
        raise ValueError("Success is inconsistent with simulator step results")
    if result["stop_reason"] == "step_limit" and len(steps) != result["trial_limit"]:
        raise ValueError("The trace ended before the declared simulator step limit")
    if (result["completion_wall_seconds"] is not None) != result["success"]:
        raise ValueError("Completion time must follow the simulator success result")
    for field, values in result["latencies"].items():
        if values != timing([row[field] for row in steps]):
            raise ValueError(f"Saved latency statistics did not replay for {field}")
    if run.joinpath("rollout.mp4").stat().st_size < 1000:
        raise ValueError("Missing rollout video")
    telemetry = json.loads((run / "policy-telemetry.json").read_text(encoding="utf-8"))
    if telemetry.get("tegrastats"):
        samples = telemetry["tegrastats"]
        actual = rail_energy(samples, telemetry["duration_ms"], len(steps))
        if actual != telemetry.get("board_energy_estimate"):
            raise ValueError("Jetson energy estimate differs from the sampled input rail")
        telemetry["tegrastats_summary"] = {
            "sample_count": len(samples),
            "peak_system_ram_mib": max(row["ram_used_mib"] for row in samples if row["ram_used_mib"] is not None),
            "mean_input_w": mean(row["vdd_in_mw"] for row in samples if row["vdd_in_mw"] is not None) / 1000,
            "peak_gpu_temperature_c": max(row["gpu_temperature_c"] for row in samples
                                          if row["gpu_temperature_c"] is not None),
        }
        del telemetry["tegrastats"]
    audited = result | {"policy": telemetry}
    if result["backend"]["mode"] == "remote":
        if "tegrastats_summary" not in telemetry:
            raise ValueError("Remote comparison requires the Jetson input-rail telemetry")
        original = mean(row["raw_request_bytes"] for row in steps)
        uploaded = mean(row["request_bytes"] for row in steps)
        audited["payload"] = {"mean_raw_request_bytes": original, "mean_request_bytes": uploaded,
                              "mean_response_bytes": mean(row["response_bytes"] for row in steps),
                              "request_byte_reduction": 1 - uploaded / original}
    return audited, steps[0]


def compare(local: Path, remote: Path):
    control, first_local = inspect(local)
    jetson, first_remote = inspect(remote)
    fields = ("suite", "task_id", "instruction", "seed", "init_state", "trial_limit", "warmups",
              "actions_per_chunk", "initial_observation_sha256", "simulator")
    if any(control[key] != jetson[key] for key in fields) or (
        control["backend"]["mode"], jetson["backend"]["mode"]
    ) != ("local", "remote"):
        raise ValueError("Local and Jetson rollouts did not start from the same experiment")
    contract = ("backbone_revision", "requested_precision", "normalization", "action_steps", "denoising_steps")
    if any(control["backend"][key] != jetson["backend"][key] for key in contract):
        raise ValueError("Local and Jetson policy metadata differ")
    return {"reference": control, "jetson": jetson,
            "first_chunk_cross_device_error": action_error(first_remote["actions"], first_local["actions"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("LOCAL", "JETSON"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = [compare(Path(local), Path(remote)) for local, remote in args.pair]
    success = {key: {"successes": sum(pair[key]["success"] for pair in pairs), "episodes": len(pairs),
                     "success_rate": mean(pair[key]["success"] for pair in pairs)} for key in ("reference", "jetson")}
    args.output.write_text(json.dumps({"paired_trials": pairs, "success": success}, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(success)


if __name__ == "__main__":
    main()
