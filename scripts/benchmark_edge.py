"""Replay Phase 6.5 validation inputs through the Phase 7 gRPC edge service."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import platform
from time import perf_counter_ns

from google.protobuf.json_format import MessageToDict

from vla_jetson import edge_pb2 as pb
from vla_jetson.benchmark_metrics import action_error, timing
from vla_jetson.edge_backend import observation_proto
from vla_jetson.edge_client import EdgeClient
from vla_jetson.libero_assets import MODEL, REVISION, WEIGHTS_SHA, read_inputs
from vla_jetson.libero_rollout import write_json
from vla_jetson.tegrastats import Sampler

PROFILES = {"speed": (pb.SPEED, "selective-graph-five", "trt-selective-graph-expert", 5),
            "memory": (pb.MEMORY, "torch", "torch", 10)}


def baseline(path, entries):
    saved = json.loads(path.read_text(encoding="utf-8"))
    actions = {row["sha256"]: row["actions"] for row in saved["measurements"]}
    if set(actions) != {meta["sha256"] for meta, _ in entries}:
        raise ValueError("Reference and replay observations differ")
    return actions


def timed_switch(client, profile, board_sampling):
    with Sampler(100) if board_sampling else nullcontext() as sampler:
        start = perf_counter_ns()
        status = client.select(profile)
        end = perf_counter_ns()
    samples = sampler.window(start, end) if sampler else []
    return {"profile": pb.Profile.Name(profile), "server_ms": status.switch_ms,
            "rtt_ms": (end - start) / 1e6, "ready": status.ready, "tegrastats": samples}


def measure(client, args, profile, entries, ref_torch):
    number, name, expected_runtime, steps = PROFILES[profile]
    switch = timed_switch(client, number, args.board_sampling)
    identity = client.health()
    if ((identity["model"], identity["revision"], identity["weights_sha256"], identity["denoising_steps"])
            != (MODEL, REVISION, WEIGHTS_SHA, steps) or identity.get("runtime", "torch") != expected_runtime
            or identity["power_mode"].splitlines()[-1] != str(args.power_mode)):
        raise ValueError("Loaded policy does not match the registered Phase 6.5 configuration")
    ref_same = baseline(args.reference / name / "benchmark.json", entries)
    for _ in range(args.warmups):
        client.predict(entries[0][1])

    # Probe uses the same request-sized protobuf with validation and no inference.
    probe = observation_proto(entries[0][1])
    probes = []
    for _ in range(args.probes):
        began = perf_counter_ns()
        reply = client.stub.Probe(probe, timeout=5)
        probes.append({"rtt_ms": (perf_counter_ns() - began) / 1e6, "edge_service_ms": reply.service_ms})

    rows = []
    client.start_episode()
    try:
        for repeat in range(args.repeats):
            for meta, observation in entries:
                row = client.predict(observation) | meta | {"repeat": repeat}
                actions = row["actions"]
                key = meta["sha256"]
                row["same_profile_mae"] = action_error(actions, ref_same[key])["mae"]
                row["same_profile_max_abs"] = max(abs(a - b) for x, y in zip(actions, ref_same[key], strict=True)
                                                  for a, b in zip(x, y, strict=True))
                row["torch_chunk_mae"] = action_error(actions, ref_torch[key])["mae"]
                row["torch_first_action_mae"] = action_error(actions[:1], ref_torch[key][:1])["mae"]
                row["service_minus_policy_ms"] = row["edge_service_ms"] - row["server_ms"]
                row["rtt_minus_service_ms"] = row["rtt_ms"] - row["edge_service_ms"]
                rows.append(row)
    finally:
        resources = client.stop_episode()
    summary = {key: timing([row[key] for row in rows]) for key in
               ("inference_ms", "server_ms", "edge_service_ms", "rtt_ms",
                "service_minus_policy_ms", "rtt_minus_service_ms")}
    report = {"identity": client.health(), "switch": switch, "measurements": rows,
              "probe": probes, "summary": summary, "resources": resources,
              "observed_serial_chunks_per_second": 1000 * len(rows) / resources["duration_ms"],
              "mean_torch_chunk_mae": sum(row["torch_chunk_mae"] for row in rows) / len(rows),
              "worst_torch_first_action_mae": max(row["torch_first_action_mae"] for row in rows),
              "worst_same_profile_max_abs": max(row["same_profile_max_abs"] for row in rows)}
    report["passes_frozen_quality_gate"] = (report["mean_torch_chunk_mae"] <= 0.04
                                            and report["worst_torch_first_action_mae"] <= 0.04)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--inputs", type=Path, default=Path("artifacts/phase6/inputs"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/phase65/timing/round-0"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--probes", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--power-mode", type=int, default=0)
    parser.add_argument("--board-sampling", action="store_true", help="Run on the Jetson for switch-stage samples")
    args = parser.parse_args()
    if min(args.repeats, args.probes, args.warmups) < 1:
        parser.error("Repeats, probes and warm-ups must be positive")
    entries = list(read_inputs(args.inputs, "validation"))
    reference = baseline(args.reference / "torch/benchmark.json", entries)
    args.output.mkdir(parents=True, exist_ok=False)
    client = EdgeClient(f"127.0.0.1:{args.port}")
    try:
        start = timed_switch(client, pb.UNLOADED, args.board_sampling)
        for profile in args.profiles:
            report = measure(client, args, profile, entries, reference)
            write_json(args.output / f"{profile}.json", report)
            fields = ("sha256", "repeat", "inference_ms", "server_ms", "edge_service_ms", "rtt_ms",
                      "rtt_minus_service_ms", "service_minus_policy_ms", "same_profile_max_abs",
                      "torch_chunk_mae", "torch_first_action_mae")
            with (args.output / f"{profile}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(report["measurements"])
            print(f"{profile}: {report['summary']['rtt_ms']['mean_ms']:.2f} ms RTT, "
                  f"max output change {report['worst_same_profile_max_abs']:.6g}", flush=True)
            if not report["passes_frozen_quality_gate"] or report["worst_same_profile_max_abs"] > 1e-6:
                raise ValueError("Backend migration changed matched predictions")
        stop = timed_switch(client, pb.UNLOADED, args.board_sampling)
        snapshot = client.stub.Metrics(pb.Empty(), timeout=5)
        metrics = MessageToDict(snapshot, preserving_proto_field_name=True)
        metrics["latest_episode_json"] = json.loads(snapshot.latest_episode_json)
        write_json(args.output / "session.json",
                   {"client_system": platform.platform(), "board_sampling": args.board_sampling,
                    "warmups": args.warmups, "repeats": args.repeats, "probes": args.probes,
                    "initial_unload": start, "final_unload": stop, "metrics": metrics})
    finally:
        client.close()


if __name__ == "__main__":
    main()
