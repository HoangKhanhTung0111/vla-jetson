"""SSH-forwarded monitoring UI and model controls for the Jetson edge gateway."""

import argparse
from base64 import b64encode
from collections import deque
from contextlib import ExitStack, closing, nullcontext
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from math import isfinite
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import grpc

from . import edge_pb2 as pb
from .benchmark_data import benchmark_data
from .edge_client import EdgeClient
from .edge_telemetry import WINDOW, distribution
from .libero_wire import json_bytes
from .monitor_metrics import TegraMonitor, board_available, clock_mhz, cuda_reader, hardware, power_mode, triton_metrics
from .playground import Conflict, Playground, REPORT_LIMIT, read_bearer

LOG = logging.getLogger(__name__)
WEB = Path(__file__).with_name("dashboard_web")
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/playground.js": ("playground.js", "text/javascript"),
          "/playground.css": ("playground.css", "text/css"), "/benchmarks.html": ("benchmarks.html", "text/html"),
          "/benchmarks.css": ("benchmarks.css", "text/css"), "/benchmarks.js": ("benchmarks.js", "text/javascript")}
PROFILES = {"speed": pb.SPEED, "memory": pb.MEMORY, "unloaded": pb.UNLOADED}
PERIOD = 2.0
RETENTION = 24 * 3600
BODY_LIMIT = 16_384


def read_url(port, route):
    with urlopen(f"http://127.0.0.1:{port}{route}", timeout=.6) as reply:
        data = reply.read(262_145)
    if len(data) > 262_144:
        raise ValueError("Upstream metrics response exceeds limit")
    return data


class History:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("CREATE TABLE IF NOT EXISTS readings(stamp REAL PRIMARY KEY, payload TEXT NOT NULL)")

    def write(self, snapshot, prune):
        stamp = snapshot["time"]
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("INSERT OR REPLACE INTO readings VALUES (?, ?)", (stamp, json_bytes(snapshot)))
            if prune:
                database.execute("DELETE FROM readings WHERE stamp < ?", (stamp - RETENTION,))

    def read(self, minutes):
        window = minutes * 60
        start = time() - window
        bucket = max(PERIOD, window / 300)
        with closing(sqlite3.connect(self.path)) as database:
            rows = database.execute(
                """SELECT payload FROM readings WHERE stamp IN (
                    SELECT max(stamp) FROM readings WHERE stamp >= ? GROUP BY CAST((stamp - ?) / ? AS INTEGER)
                ) ORDER BY stamp""", (start, start, bucket))
            return [json.loads(row[0]) for row in rows]


def validate_rollout(body):
    if not isinstance(body, dict) or body.keys() != {"run", "progress", "timings"}:
        raise ValueError("Unexpected rollout event fields")
    if not isinstance(body["run"], str) or not re.fullmatch(r"[0-9a-f]{32}", body["run"]):
        raise ValueError("Invalid rollout identity")
    progress = body["progress"]
    if not isinstance(progress, dict) or progress.keys() != {"task", "step", "limit", "status"}:
        raise ValueError("Invalid rollout progress fields")
    if (not isinstance(progress["task"], str) or not 1 <= len(progress["task"]) <= 160
            or type(progress["step"]) is not int or type(progress["limit"]) is not int
            or not 0 <= progress["step"] <= progress["limit"] <= 10_000
            or progress["status"] not in ("running", "success", "ended", "interrupted")):
        raise ValueError("Invalid rollout progress")
    timings = body["timings"]
    if not isinstance(timings, list) or len(timings) > 128:
        raise ValueError("Invalid rollout timing batch")
    for pair in timings:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(type(value) in (int, float) and isfinite(value) and 0 <= value <= 300_000
                           for value in pair)):
            raise ValueError("Invalid client duration")
    return body


class RolloutFeed:
    def __init__(self):
        self.lock = Lock()
        self.samples = deque(maxlen=1024)
        self.run = self.progress = None

    def append(self, body):
        now = monotonic()
        with self.lock:
            if body["run"] != self.run:
                self.run = body["run"]
                self.samples.clear()
            self.progress = body["progress"] | {"observed_at": time()}
            self.samples.extend((now, rtt, service) for rtt, service in body["timings"])

    def snapshot(self):
        now = monotonic()
        with self.lock:
            progress = self.progress
            samples = [(rtt, service) for stamp, rtt, service in self.samples if now - stamp <= WINDOW]
        # Keep negative residuals out of the transport distribution, and expose their count.
        return {"progress": progress, "end_to_end_ms": distribution([rtt for rtt, _ in samples]),
                "transport_residual_ms": distribution([rtt-service for rtt, service in samples if rtt >= service]),
                "negative_residuals": sum(rtt < service for rtt, service in samples)}


class ProfileControl:
    def __init__(self, port):
        self.port = port
        self.lock = Lock()
        self.latest = None

    def submit(self, profile):
        if not self.lock.acquire(blocking=False):
            return False
        self.latest = {"target": profile, "state": "switching"}
        Thread(target=self._switch, args=(profile,), daemon=True).start()
        return True

    def _switch(self, profile):
        client = EdgeClient(f"127.0.0.1:{self.port}")
        try:
            response = client.select(PROFILES[profile])
            self.latest = {"target": profile, "state": "complete", "total_ms": response.switch_ms}
        except grpc.RpcError as error:
            self.latest = {"target": profile, "state": "failed", "reason": error.code().name}
        except Exception:
            LOG.exception("Profile selection failed")
            self.latest = {"target": profile, "state": "failed", "reason": "INTERNAL"}
        finally:
            client.close()
            self.lock.release()


class Collector:
    def __init__(self, history, feed, metrics_port, triton_http, triton_port, with_cuda):
        self.history, self.feed = history, feed
        self.metrics_port, self.triton_http, self.triton_port = metrics_port, triton_http, triton_port
        self.with_cuda = with_cuda
        self.stop = Event()
        self.thread = Thread(target=self._run, daemon=True)
        self.latest = None

    def _run(self):
        tegra, gpu, mode = TegraMonitor(), {}, None
        paths = list(Path("/sys/class/devfreq").glob("*gpu*/cur_freq"))
        with ExitStack() as cleanup:
            cleanup.callback(tegra.close)
            read_cuda = None
            if self.with_cuda:
                try:
                    read_cuda = cleanup.enter_context(cuda_reader())
                except (RuntimeError, OSError, AttributeError) as error:
                    LOG.warning("CUDA free memory unavailable: %s", error)
            iteration = 0
            while not self.stop.is_set():
                cycle = monotonic()
                try:
                    board = tegra.sample()
                except OSError:
                    board = hardware("")
                try:
                    board["ram_available_bytes"] = board_available()
                except OSError:
                    board["ram_available_bytes"] = None
                if board["gpu_mhz"] is None:
                    board["gpu_mhz"] = clock_mhz(paths)
                if iteration % 15 == 0:
                    try:
                        mode = power_mode()
                    except (OSError, subprocess.SubprocessError):
                        mode = None
                if read_cuda and iteration % 4 == 0:
                    try:
                        gpu = read_cuda() | {"cuda_sample_time": time()}
                    except RuntimeError:
                        gpu = {}
                gateway, triton = self._services()
                snapshot = {"time": time(), "board": board | gpu | {"power_mode": mode},
                            "gateway": gateway, "triton": triton, "rollout": self.feed.snapshot()}
                self.latest = snapshot
                try:
                    self.history.write(snapshot, prune=iteration % 30 == 0)
                except sqlite3.Error:
                    LOG.exception("Could not save a dashboard sample")
                iteration += 1
                self.stop.wait(max(0, PERIOD - (monotonic() - cycle)))

    def _services(self):
        try:
            gateway = json.loads(read_url(self.metrics_port, "/telemetry")) | {"live": True}
        except (OSError, ValueError):
            try:
                read_url(self.metrics_port, "/livez")
                gateway = {"live": True}
            except (OSError, ValueError):
                gateway = {"live": False}
        try:
            read_url(self.triton_http, "/v2/health/live")
            triton = {"live": True}
        except (OSError, ValueError):
            triton = {"live": False}
        if triton["live"]:
            try:
                triton |= triton_metrics(read_url(self.triton_port, "/metrics").decode())
            except (OSError, ValueError):
                pass
        return gateway, triton


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(4)
        super().setup()

    def log_message(self, *_):
        pass

    def _respond(self, status, data, content_type="application/json", challenge=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
        if status >= 400:
            self.send_header("Connection", "close")
        if challenge:
            self.send_header("WWW-Authenticate", 'Basic realm="Jetson dashboard"')
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status, data):
        self._respond(status, json_bytes(data))

    def _loopback_host(self):
        host = self.headers.get("Host", "")
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", host):
            self._json(403, {"error": "Loopback host required"})
            return False
        return True

    def _authorized(self):
        if not self._loopback_host():
            return False
        received = self.headers.get("Authorization", "").encode()
        if not compare_digest(received, self.server.authorization):
            self._respond(401, b'{"error":"Authentication required"}', challenge=True)
            return False
        return True

    def do_GET(self):
        if not self._authorized():
            return
        path = urlsplit(self.path)
        if path.path == "/api/snapshot":
            self._json(200, {"sample": self.server.collector.latest, "control": self.server.control.latest})
        elif path.path == "/api/history":
            minutes = parse_qs(path.query).get("minutes", ["15"])[0]
            if minutes not in {"15", "60", "360", "1440"}:
                self._json(400, {"error": "Invalid history window"})
                return
            self._json(200, self.server.history.read(int(minutes)))
        elif path.path in ("/api/playground", "/api/playground/frame"):
            playground = getattr(self.server, "playground", None)
            if not playground:
                self._json(404, {"error": "Playground is disabled"})
            elif path.path.endswith("/frame"):
                frame = playground.preview()
                if frame is None:
                    self._json(404, {"error": "No simulation frame is available"})
                else:
                    self._respond(200, frame, "image/jpeg")
            else:
                view = playground.view()
                snapshot = self.server.collector.latest or {}
                self._json(200, view | {"board": snapshot.get("board"), "gateway": snapshot.get("gateway")})
        elif path.path == "/benchmark-data.json":
            try:
                benchmarks = benchmark_data()
            except (OSError, ValueError, KeyError, TypeError):
                LOG.exception("Could not load the published benchmark receipt")
                self._json(503, {"error": "Benchmark data unavailable"})
            else:
                self._json(200, benchmarks)
        elif path.path in STATIC:
            filename, content = STATIC[path.path]
            self._respond(200, (WEB / filename).read_bytes(), content + "; charset=utf-8")
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/api/playground/runner":
            self._runner_exchange()
            return
        if not self._authorized():
            return
        origin = self.headers.get("Origin")
        if (self.headers.get("X-Edge-Request") != "1" or self.headers.get_content_type() != "application/json"
                or (origin is not None and origin != "http://" + self.headers["Host"])):
            self._json(403, {"error": "Same-origin JSON POST required"})
            return
        try:
            body = self._body(BODY_LIMIT)
            playground = getattr(self.server, "playground", None)
            if self.path == "/api/profile":
                if not isinstance(body, dict) or body.keys() != {"profile"} or body["profile"] not in PROFILES:
                    raise ValueError("Unknown model profile")
                with self.server.playground_commands if playground else nullcontext():
                    if playground and playground.busy():
                        raise Conflict("Finish the playground operation before switching profiles")
                    if not self.server.control.submit(body["profile"]):
                        raise Conflict("A switch is already running")
                self._json(202, {"state": "switching"})
            elif self.path == "/api/playground" and playground:
                with self.server.playground_commands:
                    if self.server.control.lock.locked():
                        raise Conflict("A profile switch is already running")
                    playground.command(body)
                self._json(202, {"state": "accepted"})
            elif self.path == "/api/rollout":
                self.server.collector.feed.append(validate_rollout(body))
                self._json(202, {"state": "recorded"})
            else:
                self._json(404, {"error": "Not found"})
        except (ValueError, OverflowError, TypeError, TimeoutError):
            self._json(400, {"error": "Invalid dashboard request"})
        except Conflict as error:
            self._json(409, {"error": str(error)})

    def _body(self, limit):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= limit:
            raise ValueError("Request size out of bounds")
        return json.loads(self.rfile.read(length))

    def _runner_exchange(self):
        if not self._loopback_host():
            return
        playground = getattr(self.server, "playground", None)
        if not playground:
            self._json(404, {"error": "Playground is disabled"})
            return
        presented = self.headers.get("Authorization", "").encode()
        if not compare_digest(presented, self.server.runner_authorization):
            self._json(401, {"error": "Runner authentication required"})
            return
        if self.headers.get("Origin") is not None or self.headers.get_content_type() != "application/json":
            self._json(403, {"error": "Expected a local runner request"})
            return
        try:
            self._json(200, {"job": playground.exchange(self._body(REPORT_LIMIT))})
        except (ValueError, OverflowError, TypeError, TimeoutError):
            self._json(400, {"error": "Invalid simulator report"})
        except Conflict as error:
            self._json(409, {"error": str(error)})


def authorization(token_file):
    token = token_file.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("A randomly generated dashboard token is required")
    return b"Basic " + b64encode(f"operator:{token}".encode())


def interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--port", default=8750, type=int)
    parser.add_argument("--gateway-port", default=8746, type=int)
    parser.add_argument("--gateway-metrics-port", default=8747, type=int)
    parser.add_argument("--triton-http-port", default=8800, type=int)
    parser.add_argument("--triton-metrics-port", default=8802, type=int)
    parser.add_argument("--cuda-memory", action="store_true", help="Sample CUDA free/total in a separate context")
    parser.add_argument("--playground-token-file", type=Path, help="Enable the private playground with a separate WSL runner token")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    history = History(args.database)
    collector = Collector(history, RolloutFeed(), args.gateway_metrics_port, args.triton_http_port,
                          args.triton_metrics_port, args.cuda_memory)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.authorization = authorization(args.token_file)
    server.history, server.collector = history, collector
    server.control = ProfileControl(args.gateway_port)
    if args.playground_token_file:
        server.runner_authorization = read_bearer(args.playground_token_file)
        server.playground = Playground(args.database)
        server.playground_commands = Lock()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    collector.thread.start()
    LOG.info("Dashboard listening on loopback port %s", server.server_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        collector.stop.set()
        server.server_close()
        collector.thread.join(timeout=5)


if __name__ == "__main__":
    main()
