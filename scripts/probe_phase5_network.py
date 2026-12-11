"""Measure health and optional fixed-observation round trips over SSH."""

import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path

from vla_jetson.benchmark_metrics import timing
from vla_jetson.libero_wire import Observation, RemoteBackend, TunnelConnection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8745)
    parser.add_argument("--ssh-target")
    parser.add_argument("--ssh-executable", default="ssh")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--observation", type=Path, help="Replay an encoded observation from a finished rollout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("Collect at least two measured round trips")
    connection = (TunnelConnection(args.ssh_executable, args.ssh_target, args.port) if args.ssh_target
                  else HTTPConnection("127.0.0.1", args.port, timeout=10))
    observation_bytes = args.observation.read_bytes() if args.observation else None
    observation = Observation.decode(observation_bytes) if observation_bytes is not None else None
    backend = RemoteBackend(connection)
    replay = None
    try:
        cold = backend.health()
        values = [backend.health()["health_rtt_ms"] for _ in range(args.samples)]
        if observation is not None:
            for _ in range(2):
                backend.predict(observation)
            fields = ("inference_ms", "server_ms", "encode_ms", "rtt_ms", "transport_estimate_ms",
                      "raw_request_bytes", "request_bytes", "response_bytes")
            rows = []
            for _ in range(args.samples):
                prediction = backend.predict(observation)
                rows.append({key: prediction[key] for key in fields})
            replay = {"observation_sha256": sha256(observation_bytes).hexdigest(), "warmups": 2, "samples": rows,
                      "latencies": {key: timing([row[key] for row in rows]) for key in fields if key.endswith("_ms")}}
    finally:
        backend.close()
    report = {"model": cold["model"], "revision": cold["revision"], "cold_rtt_ms": cold["health_rtt_ms"],
              "samples_ms": values, "warm_health_rtt": timing(values)}
    if replay is not None:
        report["fixed_observation_replay"] = replay
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
