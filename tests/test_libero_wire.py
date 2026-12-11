"""Transport and simulator-facing protocol tests with no simulator dependency."""

from hashlib import sha256
from http.client import HTTPConnection
from threading import Thread
import unittest
import zlib

from vla_jetson.libero_service import PolicyServer
from vla_jetson.libero_wire import (IMAGE_BYTES, MAX_REQUEST, Observation, RemoteBackend, decompress_payload,
                                   initial_noise, validate_prediction)


def example():
    return Observation(7, "place the bowl", tuple(float(i) for i in range(8)),
                       (bytes(IMAGE_BYTES), b"\xff" * IMAGE_BYTES), initial_noise(42, 7))


class DummyBackend:
    def health(self):
        return {"model": "stub"}

    def start_episode(self):
        return {"monitoring": True}

    def predict(self, obs):
        return {"step": obs.step, "noise_sha256": sha256(obs.noise).hexdigest(),
                "server_ms": 0, "actions": [[0.0] * 7 for _ in range(50)]}

    def stop_episode(self):
        return {"completed": True}


class WireTests(unittest.TestCase):
    def test_lossless_bytes_state_noise_and_orientation(self):
        request = example()
        self.assertEqual(Observation.decode(request.encode()), request)
        self.assertEqual(request.noise, initial_noise(42, 7))
        self.assertNotEqual(request.noise, initial_noise(42, 8))
        with self.assertRaises(ValueError):
            Observation.decode(request.encode()[:-1])
        with self.assertRaises(ValueError):
            Observation(7, "bowl", (0,) * 7 + (float("nan"),), request.images, request.noise)

    def test_prediction_rejects_mismatched_request_and_action_width(self):
        request = example()
        result = DummyBackend().predict(request)
        validate_prediction(result, request)
        with self.assertRaises(ValueError):
            validate_prediction(result | {"step": 8}, request)
        result["actions"][0].pop()
        with self.assertRaises(ValueError):
            validate_prediction(result, request)

    def test_lossless_compression_rejects_excess_output_and_trailing_data(self):
        request = example().encode()
        encoded = zlib.compress(request, level=1)
        self.assertEqual(decompress_payload(encoded), request)
        with self.assertRaises(ValueError):
            decompress_payload(encoded + b"junk")
        with self.assertRaises(ValueError):
            decompress_payload(zlib.compress(bytes(MAX_REQUEST + 1)))

    def test_http_connection_reuses_server_for_rollout_lifecycle(self):
        with PolicyServer(0, DummyBackend()) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = RemoteBackend(HTTPConnection("127.0.0.1", server.server_port, timeout=4))
            try:
                self.assertEqual(client.health()["model"], "stub")
                self.assertTrue(client.start_episode()["monitoring"])
                result = client.predict(example())
                self.assertEqual(len(result["actions"]), 50)
                self.assertGreater(result["raw_request_bytes"], 2 * IMAGE_BYTES)
                self.assertLess(result["request_bytes"], result["raw_request_bytes"])
                self.assertTrue(client.stop_episode()["completed"])
            finally:
                client.close()
                server.shutdown()
                thread.join()

    def test_stop_recovers_when_previous_request_was_interrupted(self):
        with PolicyServer(0, DummyBackend()) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
            client = RemoteBackend(connection)
            try:
                client.start_episode()
                connection.putrequest("POST", "/v1/predict")
                self.assertTrue(client.stop_episode()["completed"])
            finally:
                client.close()
                server.shutdown()
                thread.join()
