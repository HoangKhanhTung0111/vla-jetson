"""Wire, admission, lifecycle and rollout scheduling tests with a tiny mock policy."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import grpc
    import google.protobuf
except ImportError:
    grpc = None

from vla_jetson.libero_rollout import ActionChunks
from vla_jetson.libero_wire import ACTION_DIM, HORIZON, IMAGE_BYTES, Observation, initial_noise

if grpc:
    from vla_jetson import edge_pb2 as pb
    from vla_jetson.edge_backend import (HEALTH, TritonPolicy, TritonRuntime, dispatch, isolate_policy_imports,
                                          observation_proto)
    from vla_jetson.edge_client import EdgeClient
    from vla_jetson.edge_service import EdgeService, make_server, prometheus


def frame(step=0):
    image = bytes(IMAGE_BYTES)
    return Observation(step, "Open the drawer", (0.125,) * 8, (image, image), initial_noise(42, step))


def prediction(obs):
    return {"step": obs.step, "noise_sha256": sha256(obs.noise).hexdigest(),
            "actions": [[float(obs.step), float(index)] + [0.] * (ACTION_DIM - 2) for index in range(HORIZON)],
            "inference_ms": 1, "prepare_ms": 2, "post_ms": 3, "server_ms": 6}


class StubPolicy:
    def health(self):
        return {"observed_dtypes": {"test": "float32"}}

    def predict(self, obs):
        return prediction(obs)

    def start_episode(self):
        return {}

    def stop_episode(self):
        return {"tegrastats": [{"ram_used_mib": 10}]}


class StubRuntime:
    name = "test"

    def __init__(self):
        self.active = None
        self.events = []
        self.entered, self.release = Event(), Event()
        self.delay = self.fail = False

    def load(self, profile):
        if self.active is not None:
            raise AssertionError("Two models were loaded")
        self.events.append(("load", profile))
        self.active = profile
        if self.fail:
            raise RuntimeError("Deliberate model load failure")
        return StubPolicy().health()

    def unload(self):
        if self.active is not None:
            self.events.append(("unload", self.active))
        self.active = None

    def call(self, operation, request=b""):
        if self.delay:
            self.entered.set()
            self.release.wait(5)
        return dispatch(StubPolicy(), operation, request)


@unittest.skipUnless(grpc and sys.platform.startswith("linux"), "Phase 7 server tests require Linux and gRPC")
class EdgeTests(unittest.TestCase):
    @contextmanager
    def service(self):
        runtime = StubRuntime()
        server, port = make_server(EdgeService(runtime), 0)
        server.start()
        client = EdgeClient(f"127.0.0.1:{port}")
        try:
            yield runtime, client
        finally:
            client.close()
            server.stop(0).wait()

    def status(self, code, operation):
        with self.assertRaises(grpc.RpcError) as raised:
            operation()
        self.assertEqual(raised.exception.code(), code)

    def test_model_switch_and_lease(self):
        with self.service() as (runtime, client):
            self.assertFalse(client.status().ready)
            self.status(grpc.StatusCode.FAILED_PRECONDITION, lambda: client.predict(frame()))
            client.select(pb.SPEED)
            client.start_episode()
            self.status(grpc.StatusCode.FAILED_PRECONDITION, lambda: client.select(pb.MEMORY))
            result = client.predict(frame(12))
            self.assertEqual(result["actions"], prediction(frame(12))["actions"])
            self.assertEqual(client.predict(frame(12))["step"], 12)
            self.status(grpc.StatusCode.FAILED_PRECONDITION, lambda: client.stub.Predict(
                observation_proto(frame(), client.episode.id, client.sequence), timeout=3))
            client.stop_episode()
            client.select(pb.MEMORY)
            client.select(pb.UNLOADED)
            self.assertEqual(runtime.events, [("load", "speed"), ("unload", "speed"),
                                              ("load", "memory"), ("unload", "memory")])
            metrics = client.stub.Metrics(pb.Empty(), timeout=3)
            self.assertEqual((metrics.predictions, metrics.rejected, metrics.switches), (2, 3, 3))
            self.assertEqual(json.loads(metrics.latest_episode_json)["sampled_peak_board_ram_mib"], 10)

    def test_invalid_requests(self):
        with self.service() as (_, client):
            client.select(pb.MEMORY)
            nonfinite, wrong_camera = observation_proto(frame()), observation_proto(frame())
            nonfinite.state[0] = float("nan")
            wrong_camera.agent_rgb = b"x"
            for invalid in (pb.ObservationRequest(), nonfinite, wrong_camera):
                self.status(grpc.StatusCode.INVALID_ARGUMENT, lambda: client.stub.Predict(invalid, timeout=3))
            self.status(grpc.StatusCode.INVALID_ARGUMENT, lambda: client.select(99))
            self.assertTrue(client.status().ready)

    def test_concurrency_and_deadline(self):
        with self.service() as (runtime, client):
            client.select(pb.SPEED)
            runtime.delay = True
            pending = client.stub.Predict.future(observation_proto(frame()), timeout=0.5)
            try:
                self.assertTrue(runtime.entered.wait(2))
                self.assertTrue(client.stub.Metrics(pb.Empty(), timeout=3).busy)
                self.status(grpc.StatusCode.RESOURCE_EXHAUSTED, lambda: client.predict(frame()))
                self.status(grpc.StatusCode.DEADLINE_EXCEEDED, pending.result)
            finally:
                runtime.release.set()

    def test_load_failure_leaves_no_ready_profile(self):
        with self.service() as (runtime, client):
            client.select(pb.MEMORY)
            runtime.fail = True
            with self.assertLogs("vla_jetson.edge_service", level="ERROR"):
                self.status(grpc.StatusCode.UNAVAILABLE, lambda: client.select(pb.SPEED))
            self.assertIsNone(runtime.active)
            self.assertFalse(client.status().ready)

    def test_prometheus_emits_scope_and_counter_types(self):
        service = EdgeService(StubRuntime())
        service.latest = {"cuda_peak_reserved_bytes": 256, "last_tegrastats_sample": {"vdd_in_mw": 4321}}
        output = prometheus(service).decode()
        self.assertIn("# TYPE vla_edge_predictions_total counter\n", output)
        self.assertIn("vla_edge_last_episode_cuda_peak_reserved_bytes 256\n", output)
        self.assertIn("vla_edge_last_episode_vdd_in_mw 4321\n", output)

    def test_triton_binary_request_and_explicit_switch(self):
        requests = []
        models = {}

        class FakeTriton(TritonRuntime):
            def _request(self, method, path, body=None, headers=None, **kwargs):
                requests.append((method, path))
                if path == "/v2/repository/index":
                    return 200, {}, json.dumps([{"name": model, "state": state} for model, state
                                                in models.items()]).encode()
                model = path.split("/models/")[1].split("/")[0]
                operation = path.rsplit("/", 1)[-1]
                if operation == "load":
                    models[model] = "READY"
                elif operation == "unload":
                    models[model] = "UNAVAILABLE"
                elif operation == "infer":
                    size = int(headers["Inference-Header-Content-Length"])
                    req = json.loads(body[:size])
                    assert req["inputs"][0]["shape"] == [1]
                    assert body[size:] == bytes([HEALTH])
                    data = b'{"ready":true}'
                    info = json.dumps({"outputs": [{"name": "REPLY", "datatype": "UINT8",
                                                   "shape": [len(data)],
                                                   "parameters": {"binary_data_size": len(data)}}]}).encode()
                    return 200, {"Inference-Header-Content-Length": str(len(info))}, info + data
                return 200, {}, b"{}"

        triton = FakeTriton(8800)
        self.assertEqual(triton.load("speed"), {"ready": True})
        with self.assertRaises(RuntimeError):
            triton.load("memory")
        triton.unload()
        self.assertEqual(triton.load("memory"), {"ready": True})
        self.assertIn(("POST", "/v2/repository/models/smolvla_speed/unload"), requests)
        self.assertIn(("POST", "/v2/models/smolvla_memory/versions/1/infer"), requests)

    def test_triton_stub_excludes_system_packages_and_applies_venv_paths(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            policy, system = root / "policy", root / "system"
            policy.mkdir()
            rerun = policy / "rerun_sdk"
            rerun.mkdir()
            (policy / "rerun.pth").write_text("rerun_sdk\n", encoding="utf-8")
            with (patch("site.getsitepackages", return_value=[str(system)]),
                  patch.object(sys, "path", [str(root), str(policy), str(system), str(system / "nested")])):
                isolate_policy_imports(policy)
                self.assertEqual(sys.path, [str(root), str(policy), str(rerun)])

    def test_triton_speed_keeps_tensorrt_out_of_the_stub(self):
        worker = Mock()
        worker.unload.side_effect = (0, -6)
        variables = {"VLA_PYTHON_SITE": "/env/lib/python3.10/site-packages", "VLA_PYTHON": "/env/bin/python",
                     "VLA_ASSETS": "/assets", "VLA_ENGINES": "/plans/engines.json"}
        with (patch.dict("os.environ", variables),
              patch.dict(sys.modules, {"numpy": Mock(), "triton_python_backend_utils": Mock()}),
              patch("vla_jetson.edge_backend.isolate_policy_imports"),
              patch("vla_jetson.edge_backend.multiprocessing.set_executable") as executable,
              patch("vla_jetson.edge_backend.WorkerRuntime", return_value=worker) as runtime,
              patch("vla_jetson.edge_backend.load_policy") as embedded):
            model = TritonPolicy()
            model.initialize({"model_name": "smolvla_speed"})
            executable.assert_called_once_with("/env/bin/python")
            runtime.assert_called_once_with(Path("/assets"), Path("/plans/engines.json"))
            worker.load.assert_called_once_with("speed")
            embedded.assert_not_called()
            model.finalize()
            with self.assertRaisesRegex(RuntimeError, "exited with status -6"):
                model.finalize()

    def test_speed_releases_graph_before_tensorrt_dependencies(self):
        try:
            from vla_jetson.libero_trt import CapturedCall, Flow
        except ImportError:
            self.skipTest("Requires the policy's PyTorch dependency")
        freed = []

        class Engine:
            def __setattr__(self, name, value):
                if value is None:
                    freed.append(name)

        captured = CapturedCall(None)
        captured.graph = SimpleNamespace(reset=lambda: freed.append("graph"))
        flow = Flow.__new__(Flow)
        flow.integrator = captured
        flow.engines = {"expert": Engine()}
        flow.release()
        self.assertEqual(freed, ["graph", "context", "engine", "runtime", "logger"])
        self.assertFalse(flow.engines)


class SchedulerTests(unittest.TestCase):
    def test_prefetch_skips_stale_action_and_drains_terminal_request(self):
        submitted = []

        class Future:
            def __init__(self, obs):
                self.observation = obs

            def result(self):
                return prediction(self.observation)

        class Backend:
            predict = staticmethod(prediction)

            def predict_async(self, obs):
                submitted.append(obs.step)
                return Future(obs)

        chunks = ActionChunks(Backend(), 4, True)
        rows = [chunks.action(frame(step), True)[:3] for step in range(8)]
        self.assertEqual(submitted, [3, 7])
        self.assertEqual([row[1:] for row in rows], [(i, 0) for i in range(4)] + [(i, 3) for i in range(1, 5)])
        self.assertTrue(chunks.drain())
        self.assertFalse(chunks.drain())
