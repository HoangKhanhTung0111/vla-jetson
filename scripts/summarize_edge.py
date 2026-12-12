"""Validate rollout traces and write a compact, public Phase 7 evidence summary."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from vla_jetson.libero_rollout import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def peak(samples, key):
    return max((row[key] for row in samples if row[key] is not None), default=None)


def packed_actions(actions):
    return b"".join(pack("<7f", *row) for row in actions)


def benchmark(root, reference):
    rows = {}
    session = read(root / "session.json")
    for profile in ("speed", "memory"):
        run = read(root / f"{profile}.json")
        resources = run["resources"]
        name = "selective-graph-five" if profile == "speed" else "torch"
        saved = read(reference / name / "benchmark.json")["measurements"]
        expected = {row["sha256"]: packed_actions(row["actions"]) for row in saved}
        if (not run["passes_frozen_quality_gate"] or run["worst_same_profile_max_abs"] > 1e-6
                or len(run["measurements"]) != 12 * session["repeats"]
                or {row["sha256"] for row in run["measurements"]} != expected.keys()
                or any(packed_actions(row["actions"]) != expected[row["sha256"]] for row in run["measurements"])):
            raise ValueError("Invalid offline replay comparison")
        rows[profile] = {key: run[key] for key in ("summary", "observed_serial_chunks_per_second",
                                                  "mean_torch_chunk_mae", "worst_torch_first_action_mae",
                                                  "worst_same_profile_max_abs", "passes_frozen_quality_gate")}
        rows[profile] |= {
            "backend": run["identity"]["edge_backend"],
            "switch_ms": run["switch"]["server_ms"],
            "load_or_switch_peak_board_ram_mib": peak(run["switch"]["tegrastats"], "ram_used_mib"),
            "steady_peak_board_ram_mib": peak(resources["tegrastats"], "ram_used_mib"),
            "peak_steady_gpu_temperature_c": peak(resources["tegrastats"], "gpu_temperature_c"),
            "steady_torch_allocated_bytes": resources["cuda_peak_allocated_bytes"],
            "steady_torch_reserved_bytes": resources["cuda_peak_reserved_bytes"],
            "worker_process_lifetime_peak_rss_bytes": resources["process_peak_rss_bytes"],
            "board_energy_estimate": resources["board_energy_estimate"],
            "measurements": len(run["measurements"]),
            "bitwise_fp32_match": True,
        }
    rows["session"] = {"warmups": session["warmups"], "repeats": session["repeats"],
                       "client_system": session["client_system"],
                       "final_unload_ms": session["final_unload"]["server_ms"],
                       "gateway_rss_after_unload_bytes": int(session["metrics"]["gateway_rss_bytes"])}
    return rows


def episodes(root, previous, cases):
    summaries = []
    identifiers = set()
    for episode in read(root / "episodes.json"):
        path = root / episode["path"]
        identity = (episode["profile"], episode["scheduler"], episode["suite"], episode["seed"])
        if identity in identifiers:
            raise ValueError("Repeated episode")
        identifiers.add(identity)
        digest = sha256((path / "initial-observation.bin").read_bytes()).hexdigest()
        if digest != episode["initial_observation_sha256"] or not (path / "rollout.mp4").stat().st_size:
            raise ValueError("Missing video or changed initial observation")
        sync = episode["scheduler"] == "synchronous"
        rows = [json.loads(line) for line in (path / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(rows) != episode["steps"] or bool(rows[-1]["success"]) != episode["success"]:
            raise ValueError("Episode summary and step trace differ")
        if any(row["step"] != index or row["chunk_action_index"] != index - row["chunk_start"]
               for index, row in enumerate(rows)):
            raise ValueError("A chunk action is not aligned to the current step")
        boundaries = rows[::episode["actions_per_chunk"]]
        if any(row["prediction_observation_step"] != row["step"] - (not sync and index > 0)
               for index, row in enumerate(boundaries)):
            raise ValueError("A replan observation is inconsistent with the scheduler")
        if episode["policy"]["prediction_calls"] != len(boundaries) + episode["discarded_terminal_prediction"]:
            raise ValueError("Unexpected prediction call count")
        reference_profile = "selective-graph-five" if episode["profile"] == "speed" else "torch"
        reference_case = f"{episode['suite']}-{episode['init_state']}-{episode['seed']}-h4"
        control = previous / reference_profile / reference_case
        if digest != read(control / "episode.json")["initial_observation_sha256"]:
            raise ValueError("Phase 6.5 and Phase 7 initial observations differ")
        prior = [json.loads(line) for line in (control / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        same_actions = len(rows) == len(prior) and all(a["executed_action"] == b["executed_action"]
                                                       for a, b in zip(rows, prior))
        duration = episode["policy"]["duration_ms"] / 1000
        telemetry = read(path / "policy-telemetry.json")
        summaries.append({key: episode[key] for key in ("profile", "scheduler", "suite", "seed", "init_state",
                                                       "initial_observation_sha256", "steps", "success",
                                                       "stop_reason", "latencies", "discarded_terminal_prediction",
                                                       "trial_limit", "actions_per_chunk")} | {
            "prediction_calls": telemetry["prediction_calls"], "matches_phase65_actions": same_actions,
            "backend": episode["backend"]["edge_backend"], "jetson_seconds": duration,
            "steps_per_second": episode["steps"] / duration,
            "board_joules_per_step": telemetry["board_energy_estimate"]["estimated_board_joules"] / episode["steps"],
            "peak_board_ram_mib": peak(telemetry["tegrastats"], "ram_used_mib"),
        })
    combinations = {(row["profile"], row["scheduler"]) for row in summaries}
    matched = {(row["suite"], row["seed"], row["init_state"]) for row in summaries}
    if len(summaries) != 4 * cases or len(combinations) != 4 or len(matched) != cases:
        raise ValueError("Expected the same cases for both profiles and schedulers")
    return summaries


def probes(directory):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        probe = read(path)
        rows[path.stem] = {key: probe[key] for key in ("client_system", "backend", "protobuf_request_bytes",
                                                      "summary")}
        rows[path.stem]["count"] = len(probe["measurements"])
    if len(rows) < 2 or len({row["protobuf_request_bytes"] for row in rows.values()}) != 1:
        raise ValueError("Transport probes are missing or used different payloads")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--cases", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--phase65-closed", type=Path, default=Path("artifacts/phase65/closed"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/phase65/timing/round-0"))
    parser.add_argument("--forward-replay", type=Path)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"offline": benchmark(args.benchmark, args.reference),
              "rollouts": episodes(args.episodes, args.phase65_closed, args.cases), "transport": probes(args.probes)}
    if args.forward_replay is not None:
        report["forward_replay"] = benchmark(args.forward_replay, args.reference)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
