"""Loopback gRPC gateway for the versioned LIBERO Jetson policies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
import signal
from threading import Event, Lock, Thread
from time import monotonic, perf_counter_ns

import grpc

from . import edge_pb2 as pb, edge_pb2_grpc as rpc
from .edge_backend import (HEALTH, MODEL_VERSION, PREDICT, START, STOP, TritonRuntime,
                           WorkerRuntime, observation_from_proto, prediction_dict)
from .edge_telemetry import GatewayTelemetry
from .libero_wire import MAX_REQUEST, json_bytes

PROFILES = {pb.SPEED: "speed", pb.MEMORY: "memory"}
GRPC_OPTIONS = (("grpc.max_receive_message_length", 16 << 20),
                ("grpc.max_send_message_length", 16 << 20))
SERVER_OPTIONS = (("grpc.max_receive_message_length", MAX_REQUEST + 1024), GRPC_OPTIONS[1])
LOGGER = logging.getLogger(__name__)


def memory_snapshot():
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"MemTotal", "MemAvailable"}:
            meminfo[key] = int(value.split()[0]) * 1024
    rss = int(Path("/proc/self/statm").read_text().split()[1])
    return {"gateway_rss_bytes": rss * os.sysconf("SC_PAGE_SIZE"),
            "board_available_bytes": meminfo["MemAvailable"],
            "board_used_bytes": meminfo["MemTotal"] - meminfo["MemAvailable"]}


class EdgeService(rpc.EdgeServicer):
    def __init__(self, runtime, *, lease_seconds=120, telemetry=False):
        self.runtime = runtime
        self.lock = Lock()
        self.state = (pb.UNLOADED, {})
        self.episode = ""
        self.lease_seconds = lease_seconds
        self.expires = 0
        self.last_sequence = 0
        self.latest = {}
        self.counters = pb.Counters()
        self.stats_lock = Lock()
        self.telemetry = GatewayTelemetry() if telemetry else None

    def _count(self, **increments):
        with self.stats_lock:
            for name, value in increments.items():
                setattr(self.counters, name, getattr(self.counters, name) + value)

    def _reject(self, context, code, detail):
        self._count(rejected=1)
        context.abort(code, detail)

    def _stop(self):
        readings = json.loads(self.runtime.call(STOP))
        self.latest = {key: value for key, value in readings.items() if key != "tegrastats"}
        samples = readings.get("tegrastats")
        if samples:
            self.latest["last_tegrastats_sample"] = samples[-1]
            self.latest["sampled_peak_board_ram_mib"] = max(
                (row["ram_used_mib"] for row in samples if row.get("ram_used_mib") is not None), default=None)
        self.episode = ""
        return readings

    @contextmanager
    def _exclusive(self, context):
        if not self.lock.acquire(blocking=False):
            self._reject(context, grpc.StatusCode.RESOURCE_EXHAUSTED, "Single inference slot is busy")
        try:
            if self.episode and monotonic() >= self.expires:
                self._stop()
                LOGGER.info("Expired abandoned episode lease")
            yield
        except grpc.RpcError:
            raise
        except Exception:
            # grpc.ServicerContext.abort raises an implementation-specific exception.
            if context.code() is not None:
                raise
            self._count(errors=1)
            LOGGER.exception("Backend request failed")
            self.state, self.episode = (pb.UNLOADED, {}), ""
            try:
                self.runtime.unload()
            except Exception:
                LOGGER.exception("Backend recovery could not unload the model")
            context.abort(grpc.StatusCode.UNAVAILABLE, "Policy backend failed, reload the profile")
        finally:
            self.lock.release()

    def _status(self, switch_ms=0):
        profile, identity = self.state
        return pb.Status(ready=profile != pb.UNLOADED, profile=profile, backend=self.runtime.name,
                         model_version=int(MODEL_VERSION) if profile else 0, switch_ms=switch_ms,
                         identity_json=json_bytes(identity))

    def Health(self, request, context):
        return self._status()

    def SelectProfile(self, request, context):
        desired = request.profile
        if desired != pb.UNLOADED and desired not in PROFILES:
            self._reject(context, grpc.StatusCode.INVALID_ARGUMENT, "Unknown profile")
        with self._exclusive(context):
            if self.episode:
                self._reject(context, grpc.StatusCode.FAILED_PRECONDITION, "Finish the active episode before switching")
            if self.state[0] == desired and desired != pb.UNLOADED:
                return self._status()
            began = perf_counter_ns()
            if self.telemetry:
                self.telemetry.switching(pb.Profile.Name(desired).lower())
            transition = None
            try:
                old = self.state[0]
                self.state = pb.UNLOADED, {}
                self.runtime.unload()
                unloaded = perf_counter_ns()
                if desired:
                    self.state = desired, self.runtime.load(PROFILES[desired])
                finished = perf_counter_ns()
                elapsed = (finished - began) / 1e6
                transition = {"profile": pb.Profile.Name(desired).lower(), "total_ms": elapsed,
                              "unload_ms": (unloaded - began) / 1e6 if old else None,
                              "load_ms": (finished - unloaded) / 1e6 if desired else None}
            finally:
                if self.telemetry:
                    self.telemetry.switched(transition)
            self._count(switches=1)
            LOGGER.info("Profile %s selected in %.1f ms via %s", desired, elapsed, self.runtime.name)
            return self._status(elapsed)

    def _require_ready(self, context):
        if self.state[0] == pb.UNLOADED:
            self._reject(context, grpc.StatusCode.FAILED_PRECONDITION, "No loaded model")

    def StartEpisode(self, request, context):
        with self._exclusive(context):
            self._require_ready(context)
            if self.episode:
                self._reject(context, grpc.StatusCode.FAILED_PRECONDITION, "Episode already active")
            self.runtime.call(START)
            self.episode = secrets.token_hex(16)
            self.last_sequence = 0
            self.expires = monotonic() + self.lease_seconds
            return pb.Episode(id=self.episode)

    def StopEpisode(self, request, context):
        with self._exclusive(context):
            if not self.episode or request.id != self.episode:
                self._reject(context, grpc.StatusCode.FAILED_PRECONDITION, "Invalid episode lease")
            return pb.Telemetry(json=json_bytes(self._stop()))

    def _validate(self, request, context):
        try:
            return observation_from_proto(request)
        except (ValueError, OverflowError) as exc:
            self._reject(context, grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    def Probe(self, request, context):
        began = perf_counter_ns()
        self._validate(request, context)
        return pb.ProbeReply(service_ms=(perf_counter_ns() - began) / 1e6)

    def Predict(self, request, context):
        if self.telemetry is None:
            return self._predict(request, context)
        profile = self.state[0]
        reply = None
        try:
            reply = self._predict(request, context)
            return reply
        finally:
            self.telemetry.prediction(profile, reply)

    def _predict(self, request, context):
        began = perf_counter_ns()
        observation = self._validate(request, context)
        with self._exclusive(context):
            self._require_ready(context)
            if self.episode != request.episode_id or (
                    self.episode and request.request_sequence <= self.last_sequence):
                self._reject(context, grpc.StatusCode.FAILED_PRECONDITION, "Wrong episode or non-increasing sequence")
            if not context.is_active():
                self._reject(context, grpc.StatusCode.DEADLINE_EXCEEDED, "Request expired before inference")
            reply = pb.ActionChunk.FromString(self.runtime.call(PREDICT, request.SerializeToString()))
            prediction_dict(reply, observation)
            if not self.state[1].get("observed_dtypes"):
                self.state = self.state[0], json.loads(self.runtime.call(HEALTH))
            if self.episode:
                self.last_sequence = request.request_sequence
                self.expires = monotonic() + self.lease_seconds
            reply.service_ms = (perf_counter_ns() - began) / 1e6
            self._count(predictions=1, service_seconds_sum=reply.service_ms / 1e3,
                        inference_seconds_sum=reply.inference_ms / 1e3)
            return reply

    def metrics(self):
        metrics = pb.Counters(**memory_snapshot(), profile=self.state[0], busy=self.lock.locked(),
                              latest_episode_json=json_bytes(self.latest))
        with self.stats_lock:
            metrics.MergeFrom(self.counters)
        return metrics

    def Metrics(self, request, context):
        return self.metrics()

    def dashboard_snapshot(self):
        profile, identity = self.state
        return self.telemetry.snapshot(profile) | {
            "profile": pb.Profile.Name(profile).lower(), "ready": bool(profile),
            "backend": self.runtime.name, "busy": self.lock.locked(), "episode_active": bool(self.episode),
            "admission_queue_depth": 0, "denoising_steps": identity.get("denoising_steps"),
            "last_episode_cuda_peak_reserved_bytes": self.latest.get("cuda_peak_reserved_bytes")}


def prometheus(service):
    values = service.metrics()
    gauges = {name: getattr(values, name) for name in
              ("gateway_rss_bytes", "board_used_bytes", "board_available_bytes", "busy", "profile")}
    previous = json.loads(values.latest_episode_json)
    for key in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes", "process_peak_rss_bytes"):
        if key in previous:
            gauges["last_episode_" + key] = previous[key]
    last_sample = previous.get("last_tegrastats_sample", {})
    for key in ("gpu_temperature_c", "vdd_in_mw", "ram_used_mib"):
        if last_sample.get(key) is not None:
            gauges["last_episode_" + key] = last_sample[key]
    counters = {name + "_total": getattr(values, name) for name in ("predictions", "rejected", "errors", "switches")}
    counters |= {"service_seconds_total": values.service_seconds_sum,
                 "inference_seconds_total": values.inference_seconds_sum}
    return "".join(f"# TYPE vla_edge_{key} {kind}\nvla_edge_{key} {int(value) if isinstance(value, bool) else value}\n"
                   for kind, group in (("gauge", gauges), ("counter", counters))
                   for key, value in group.items()).encode()


class MonitoringHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(2)
        super().setup()

    def do_GET(self):
        service = self.server.service
        if self.path == "/metrics":
            status, payload = 200, prometheus(service)
        elif self.path == "/telemetry" and service.telemetry:
            status, payload = 200, json_bytes(service.dashboard_snapshot())
        elif self.path == "/livez":
            status, payload = 200, b"live\n"
        elif self.path == "/readyz":
            status = 200 if service.Health(None, None).ready else 503
            payload = b"ready\n" if status == 200 else b"unloaded\n"
        else:
            status, payload = 404, b"not found\n"
        self.send_response(status)
        self.send_header("Content-Type", "application/json" if self.path == "/telemetry" else "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


def make_server(service, port):
    server = grpc.server(ThreadPoolExecutor(max_workers=4), maximum_concurrent_rpcs=8, options=SERVER_OPTIONS)
    rpc.add_EdgeServicer_to_server(service, server)
    actual = server.add_insecure_port(f"127.0.0.1:{port}")
    if not actual:
        raise RuntimeError("Could not bind gRPC loopback address")
    return server, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--metrics-port", type=int, default=8747, help="Loopback HTTP metrics and health port")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--engines", type=Path)
    parser.add_argument("--triton-port", type=int, help="Local Triton HTTP port (loopback, explicit model control)")
    parser.add_argument("--telemetry", action="store_true", help="Collect rolling dashboard request statistics")
    args = parser.parse_args()
    if args.triton_port is None and args.assets is None:
        parser.error("Pass --triton-port or provide --assets for the native worker")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    runtime = (TritonRuntime(args.triton_port) if args.triton_port is not None
               else WorkerRuntime(args.assets.resolve(), args.engines.resolve() if args.engines else None))
    service = EdgeService(runtime, telemetry=args.telemetry)
    server, port = make_server(service, args.port)
    monitor = HTTPServer(("127.0.0.1", args.metrics_port), MonitoringHandler)
    monitor.service = service
    done = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: done.set())
    server.start()
    Thread(target=monitor.serve_forever, daemon=True).start()
    LOGGER.info("Listening on loopback port %s with %s, metrics port %s",
                port, runtime.name, monitor.server_port)
    try:
        done.wait()
    finally:
        monitor.shutdown()
        monitor.server_close()
        server.stop(150).wait()
        try:
            if service.episode:
                service._stop()
        finally:
            runtime.unload()


if __name__ == "__main__":
    main()
