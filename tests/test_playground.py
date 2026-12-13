"""Regression tests for the private playground command and runner boundary."""

from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vla_jetson.playground import Conflict, Playground


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.db = Path(temporary.name) / "pg.sqlite"
        self.broker = Playground(self.db)
        self.worker = "a" * 32

    def exchange(self, report=None, worker=None):
        return self.broker.exchange({"worker": worker or self.worker, "report": report})

    def command(self, operation, profile="speed"):
        self.broker.command({"command": operation, "task": "object", "profile": profile})
        return self.exchange()

    @staticmethod
    def report(job, state, **values):
        return {"id": job["id"], "state": state, "step": 0, "model_ms": None, "rtt_ms": None,
                "frame": None, "result": None} | values

    def test_provision_one_worker_and_allowlisted_task(self):
        with self.assertRaises(Conflict):
            self.command("start")
        self.exchange()
        with self.assertRaises(Conflict):
            self.exchange(worker="b" * 32)
        with self.assertRaises(ValueError):
            self.broker.command({"command": "start", "task": "../some-script", "profile": "speed"})
        job = self.command("reset")
        jpeg = b"\xff\xd8test\xff\xd9"
        with self.assertRaises(ValueError):
            self.exchange(self.report(job, "ready", frame=b64encode(b"<script>").decode()))
        self.assertIsNone(self.exchange(self.report(job, "ready", frame=b64encode(jpeg).decode())))
        self.assertEqual(self.broker.preview(), jpeg)
        self.assertEqual(self.broker.view()["job"]["step"], 0)

    def test_stop_and_stale_report_do_not_replace_results(self):
        self.exchange()
        job = self.command("start")
        self.exchange(self.report(job, "running", step=9, model_ms=155.0))
        with self.assertRaises(Conflict):
            self.command("reset")
        self.broker.command({"command": "stop"})
        self.assertTrue(self.exchange(self.report(job, "running", step=10))["stop"])
        self.assertIsNone(self.exchange(self.report(job, "stopped", step=10)))
        reset = self.command("reset")
        self.assertNotEqual(reset["id"], job["id"])
        self.exchange(self.report(job, "completed", step=9))
        self.assertEqual(self.broker.view()["results"]["object"], {})
        self.assertEqual(self.broker.view()["job"]["id"], reset["id"])

    def test_persist_only_completed_episode_with_valid_identity(self):
        self.exchange()
        job = self.command("start", "memory")
        result = {"initial_observation_sha256": "0" * 64, "success": True, "steps": 137,
                  "wall_seconds": 80.5, "model_ms": 1490.0, "rtt_ms": 1610.0}
        with self.assertRaises(ValueError):
            self.exchange(self.report(job, "completed", step=136, result=result))
        self.assertIsNone(self.exchange(self.report(job, "completed", step=137, result=result)))
        self.assertEqual(Playground(self.db).view()["results"]["object"]["memory"], result)
