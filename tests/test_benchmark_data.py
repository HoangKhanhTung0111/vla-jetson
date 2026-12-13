from copy import deepcopy
import json
import unittest

from vla_jetson.benchmark_data import DATA, benchmark_data, object_quality


class BenchmarkDataTests(unittest.TestCase):
    def test_published_receipts_keep_runtime_and_quality_trials_separate(self):
        data = benchmark_data()
        self.assertEqual(data["object_quality"]["totals"],
                         {"reference_successes": 91, "speed_successes": 94, "episodes": 100})
        self.assertEqual(len(data["object_quality"]["rows"]), 10)
        self.assertTrue(all(row["task_episodes"] == 4 and row["gpu_active_bytes"] > 0 for row in data["runtime"]))

    def test_quality_rejects_duplicate_states_mismatched_instructions_and_checkpoint_changes(self):
        receipt = json.loads((DATA / "libero-object-100.json").read_text(encoding="utf-8"))
        for change in ("duplicate", "instruction", "checkpoint"):
            with self.subTest(change=change):
                changed = deepcopy(receipt)
                if change == "duplicate":
                    changed["episodes"][1] = changed["episodes"][0]
                elif change == "instruction":
                    changed["episodes"][0]["prompt"] = "pick up something else"
                else:
                    changed["checkpoint"]["revision"] = "different"
                with self.assertRaises(ValueError):
                    object_quality(changed)
