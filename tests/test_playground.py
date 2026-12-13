"""Regression tests for the private playground command and runner boundary."""

from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vla_jetson.playground import CASES, Conflict, Playground, normalize_instruction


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

    def test_all_stock_object_tasks_are_selectable_without_a_prompt_override(self):
        stock = ("alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup", "tomato sauce",
                 "butter", "milk", "chocolate pudding", "orange juice")
        tasks = {key: case for key, case in CASES.items() if case.suite == "libero_object"}
        self.assertEqual([case.task_id for case in tasks.values()], list(range(10)))
        self.assertEqual(next(iter(tasks)), "object")
        self.exchange()
        for key, name in zip(tasks, stock, strict=True):
            with self.subTest(task=key):
                self.assertEqual(self.broker.view()["tasks"][key]["instruction"],
                                 f"pick up the {name} and place it in the basket")
                self.broker.command({"command": "start", "task": key, "profile": "speed"})
                job = self.exchange()
                self.assertEqual(job["task"], key)
                self.assertNotIn("instruction", job)
                self.assertIsNone(self.exchange(self.report(job, "stopped")))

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

    def test_custom_instruction_reaches_runner_and_preserves_preset_comparison(self):
        self.exchange()
        official = self.command("start")
        self.assertNotIn("instruction", official)
        baseline = {"initial_observation_sha256": "0" * 64, "success": True, "steps": 151,
                    "wall_seconds": 28.8, "model_ms": 147.7, "rtt_ms": 500.0}
        self.exchange(self.report(official, "completed", step=151, result=baseline))
        self.broker.command({"command": "start", "task": "object", "profile": "speed", "instruction": "  Lift the soup can.  "})
        custom = self.exchange()
        self.assertEqual(custom["instruction"], "Lift the soup can.")
        trial = baseline | {"initial_observation_sha256": "1" * 64, "success": False, "steps": 280}
        self.exchange(self.report(custom, "completed", step=280, result=trial))
        self.assertEqual(self.broker.view()["job"]["result"], trial)
        self.assertEqual(Playground(self.db).view()["results"]["object"]["speed"], baseline)

    def test_instruction_boundary_and_token_rejection(self):
        self.assertIsNone(normalize_instruction("    "))
        for invalid in (True, "first\nsecond", "🚀" * 129):
            with self.subTest(invalid=str(invalid)[:15]), self.assertRaises(ValueError):
                normalize_instruction(invalid)
        self.exchange()
        with self.assertRaises(ValueError):
            self.broker.command({"command": "reset", "task": "object", "profile": "speed", "instruction": "Lift"})
        self.broker.command({"command": "start", "task": "object", "profile": "speed", "instruction": "Lift"})
        custom = self.exchange()
        self.assertIsNone(self.exchange(self.report(custom, "instruction_too_long")))
        self.assertEqual(self.broker.view()["job"]["state"], "instruction_too_long")
        self.assertFalse(self.broker.busy())
