"""Measure RPC round trips using an unchanged Phase 6 observation and no inference."""

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

from vla_jetson import edge_pb2 as pb
from vla_jetson.benchmark_metrics import timing
from vla_jetson.edge_backend import observation_proto
from vla_jetson.edge_client import EdgeClient
from vla_jetson.libero_rollout import write_json
from vla_jetson.libero_wire import Observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Count must be positive")
    frames = observation_proto(Observation.decode(args.observation.read_bytes()))
    client = EdgeClient(f"127.0.0.1:{args.port}")
    try:
        status = client.status()
        client.stub.Probe(frames, timeout=5)
        measurements = []
        for i in range(args.count):
            began = perf_counter_ns()
            client.stub.Health(pb.Empty(), timeout=5)
            health = (perf_counter_ns() - began) / 1e6
            began = perf_counter_ns()
            probe = client.stub.Probe(frames, timeout=5)
            rtt = (perf_counter_ns() - began) / 1e6
            measurements.append({"health_ms": health, "probe_ms": rtt, "probe_service_ms": probe.service_ms})
    finally:
        client.close()
    write_json(args.output, {"client_system": platform.platform(), "backend": status.backend,
                             "protobuf_request_bytes": frames.ByteSize(), "measurements": measurements,
                             "summary": {key: timing([row[key] for row in measurements])
                                         for key in measurements[0]}})


if __name__ == "__main__":
    main()
