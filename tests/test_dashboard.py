"""Exercise dashboard units and its loopback HTTP authentication boundary."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from vla_jetson.edge_telemetry import GatewayTelemetry
from vla_jetson.monitor_metrics import hardware, triton_metrics
from vla_jetson.playground import Playground

try:
    import grpc
except ImportError:
    grpc = None

if grpc:
    from vla_jetson.dashboard import Handler, History, RolloutFeed, authorization, validate_rollout


class MetricsTests(unittest.TestCase):
    def test_orin_utilization_missing_frequency_and_offline_cpu(self):
        row = hardware("RAM 6214/15656MB CPU [14%@1984,off,26%@1984] GR3D_FREQ 86%@[624,918] gpu@55.75C VDD_IN 8300mW/8100mW")
        self.assertEqual((row["cpu_pct"], row["cpu_online"], row["gpu_pct"], row["gpu_mhz"]), (20, 2, 86, 918))
        self.assertEqual((row["ram_used_mib"], row["vdd_in_mw"], row["gpu_temperature_c"]), (6214, 8300, 55.75))
        self.assertIsNone(hardware("GR3D_FREQ 0%")["gpu_mhz"])
        self.assertIsNone(hardware("")["cpu_pct"])

    def test_triton_pending_is_nullable_and_labels_are_scoped(self):
        body = ('nv_inference_pending_request_count{model="smolvla_speed",version="1"} 0\n'
                'nv_inference_pending_request_count{model="other",version="1"} 13\n'
                'nv_inference_request_failure{model="smolvla_memory",reason="internal"} 2\n'
                'nv_inference_request_failure{model="smolvla_memory",reason="other"} 3\n')
        self.assertEqual(triton_metrics(body), {"success": None, "failure": 5., "pending": 0., "queue_us": None})

    def test_gateway_tracks_only_active_profile_latencies(self):
        tracker = GatewayTelemetry()
        tracker.prediction(1, SimpleNamespace(inference_ms=10, service_ms=20))
        tracker.prediction(2, SimpleNamespace(inference_ms=30, service_ms=40))
        tracker.prediction(1, None)
        tracker.switching("speed")
        result = tracker.snapshot(1)
        self.assertAlmostEqual(result["error_rate_pct"], 100 / 3)
        self.assertEqual(result["switch_target"], "speed")
        self.assertEqual(result["model_latency_ms"], {"count": 1, "mean": 10, "p50": 10, "p95": 10, "p99": 10})
        tracker.switched({"total_ms": 2})
        self.assertEqual(tracker.snapshot(1)["last_switch"], {"total_ms": 2})


@unittest.skipUnless(grpc, "Dashboard API uses the optional edge gRPC dependencies")
class DashboardTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        key_file = self.directory / "token"
        key_file.write_text("a" * 40, encoding="utf-8")
        self.header = authorization(key_file).decode()

    def test_history_persists_and_prunes(self):
        db = History(self.directory / "metrics.sqlite")
        now = time()
        db.write({"time": now - 90_000, "gpu": 25}, prune=False)
        db.write({"time": now, "gpu": 82}, prune=True)
        newer = History(db.path)
        self.assertEqual(newer.read(1440), [{"time": now, "gpu": 82}])

    def test_rollout_feed_scopes_run_and_negative_residual(self):
        feed = RolloutFeed()
        sample = {"run": "1" * 32, "progress": {"task": "Block", "step": 2, "limit": 10, "status": "running"},
                  "timings": [[35, 12], [21, 22]]}
        feed.append(validate_rollout(sample))
        reading = feed.snapshot()
        self.assertEqual(reading["negative_residuals"], 1)
        self.assertEqual(reading["transport_residual_ms"]["mean"], 23)
        feed.append(validate_rollout(sample | {"run": "2" * 32, "timings": []}))
        self.assertIsNone(feed.snapshot()["end_to_end_ms"])
        with self.assertRaises(ValueError):
            validate_rollout(sample | {"timings": [[float("inf"), 2]]})

    def test_http_requires_auth_and_same_origin_for_management(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.authorization = self.header.encode()
        server.collector = SimpleNamespace(latest=None)
        server.control = Mock(latest=None)
        server.control.submit.return_value = True
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def request(method, path, headers=None, body=None):
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                try:
                    conn.request(method, path, body=body, headers=headers or {})
                    reply = conn.getresponse()
                    return reply.status, reply.read()
                finally:
                    conn.close()

            headers = {"Authorization": self.header}
            payload = json.dumps({"profile": "speed"})
            self.assertEqual(request("GET", "/api/snapshot")[0], 401)
            self.assertEqual(request("GET", "/api/snapshot", headers)[0], 200)
            self.assertEqual(request("GET", "/benchmarks.html")[0], 401)
            self.assertEqual(request("GET", "/benchmark-data.json")[0], 401)
            self.assertEqual(request("GET", "/benchmarks.html", headers)[0], 200)
            status, data = request("GET", "/benchmark-data.json", headers)
            self.assertEqual(status, 200)
            self.assertEqual(len(json.loads(data)["runtime"]), 4)
            self.assertEqual(request("POST", "/api/profile", headers, payload)[0], 403)
            headers |= {"Content-Type": "application/json", "X-Edge-Request": "1"}
            self.assertEqual(request("POST", "/api/profile", headers | {"Origin": "https://outside.example"},
                                     payload)[0], 403)
            self.assertEqual(request("POST", "/api/profile", headers | {"Host": "outside.example"}, payload)[0], 403)
            server.control.submit.assert_not_called()
            self.assertEqual(request("POST", "/api/profile", headers, payload)[0], 202)
            server.control.submit.assert_called_once_with("speed")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_playground_separates_runner_and_operator_roles(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        server.authorization = self.header.encode()
        server.runner_authorization = b"Bearer " + b"b" * 40
        server.playground = Playground(self.directory / "pg.sqlite")
        server.collector = SimpleNamespace(latest=None)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(method, route, key=None, origin=None):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            headers = {"Content-Type": "application/json", "X-Edge-Request": "1"}
            if key:
                headers["Authorization"] = key
            if origin:
                headers["Origin"] = origin
            try:
                connection.request(method, route, json.dumps({"worker": "a" * 32, "report": None}), headers)
                response = connection.getresponse()
                response.read()
                return response.status
            finally:
                connection.close()

        runner = server.runner_authorization.decode()
        self.assertEqual(request("GET", "/api/playground/frame"), 401)
        self.assertEqual(request("POST", "/api/playground/runner", self.header), 401)
        self.assertEqual(request("POST", "/api/playground/runner", runner, "http://localhost"), 403)
        self.assertEqual(request("GET", "/api/playground", runner), 401)
        self.assertEqual(request("POST", "/api/playground/runner", runner), 200)
        self.assertEqual(request("GET", "/api/playground", self.header), 200)
