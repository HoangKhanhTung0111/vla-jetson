"""Portable CPU-only unit tests for SmolVLA-Plus lean runtime, async control, and OOD helpers."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.eval_async_control import summarize_mode
from scripts.eval_ood_robustness import CONDITIONS, perturb_rgb, summarize_ood
from scripts.smolvla_plus_lean import bundle_storage, max_abs_error
from vla_jetson.libero_wire import SIZE


class TestSmolVLAPlusHelpers(unittest.TestCase):
    def test_max_abs_error(self):
        self.assertEqual(max_abs_error([[0.0, 1.0], [2.0, -3.0]], [[0.0, 1.0], [2.0, -3.0]]), 0.0)
        self.assertAlmostEqual(max_abs_error([[0.0, 1.25], [2.0, -3.5]], [[0.0, 1.0], [2.0, -3.0]]), 0.5)

    def test_bundle_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lean_weights.safetensors").write_bytes(b"w" * 100)
            (root / "tokenizer.json").write_bytes(b"t" * 50)
            (root / "vision.plan").write_bytes(b"v" * 200)
            (root / "prefix.plan").write_bytes(b"p" * 300)
            (root / "expert.plan").write_bytes(b"e" * 150)
            manifest = {
                "weights_file": "lean_weights.safetensors",
                "tokenizer_file": "tokenizer.json",
                "components": {
                    "vision": {"file": "vision.plan"},
                    "prefix": {"file": "prefix.plan"},
                    "expert": {"file": "expert.plan"},
                },
            }
            m_bytes = json.dumps(manifest).encode("utf-8")
            (root / "lean_manifest.json").write_bytes(m_bytes)
            st = bundle_storage(root, manifest)
            self.assertEqual(st["engine_bytes"], 650)
            self.assertEqual(st["non_trt_bytes"], 150 + len(m_bytes))
            self.assertEqual(st["deployable_bytes"], 800 + len(m_bytes))

    def test_summarize_mode_rt20_and_smoothness(self):
        eps = [
            {
                "suite": "libero_object",
                "success": True,
                "steps": 20,
                "boundary_jumps": [0.20, 0.10],
                "interior_steps": [0.05, 0.05, 0.05],
                "jerks": [0.04, 0.06],
                "replan_server_ms": [95.0, 105.0],
                "replan_inf_ms": [90.0, 100.0],
                "client_wait_ms": [12.0, 18.0],
                "rt20_stalls_ms": [0.0, 5.0],
                "rt20_misses": 1,
            }
        ]
        summary = summarize_mode(eps)
        self.assertEqual(summary["success"], 1)
        self.assertEqual(summary["total"], 1)
        self.assertAlmostEqual(summary["boundary_jump_l2_mean"], 0.15, places=5)
        self.assertAlmostEqual(summary["interior_step_l2_mean"], 0.05, places=5)
        self.assertAlmostEqual(summary["boundary_jump_ratio"], 3.0, places=3)
        self.assertAlmostEqual(summary["jerk_l2_mean"], 0.05, places=5)
        self.assertEqual(summary["rt20_deadline_misses"], 1)
        self.assertAlmostEqual(summary["rt20_deadline_miss_pct"], 50.0, places=2)
        self.assertAlmostEqual(summary["rt20_stall_ms_mean"], 2.5, places=2)
        self.assertAlmostEqual(summary["rt20_stall_ms_max"], 5.0, places=2)

    def test_perturb_rgb_conditions_and_determinism(self):
        base = np.full((SIZE, SIZE, 3), 100, dtype=np.uint8)
        base[0, 0] = [200, 10, 50]
        raw = base.tobytes()
        expected_len = SIZE * SIZE * 3

        self.assertEqual(perturb_rgb(raw, "clean", 42, 0, 0), raw)

        dark = np.frombuffer(perturb_rgb(raw, "dark_0.65"), dtype=np.uint8).reshape(SIZE, SIZE, 3)
        self.assertEqual(dark.size, expected_len)
        self.assertEqual(int(dark[10, 10, 0]), 65)

        bright = np.frombuffer(perturb_rgb(raw, "bright_1.35"), dtype=np.uint8).reshape(SIZE, SIZE, 3)
        self.assertEqual(int(bright[10, 10, 0]), 135)
        self.assertEqual(int(bright[0, 0, 0]), 255)  # clipped at 255

        n1 = perturb_rgb(raw, "noise_s10", seed=7, step=3, cam_idx=1)
        n2 = perturb_rgb(raw, "noise_s10", seed=7, step=3, cam_idx=1)
        n3 = perturb_rgb(raw, "noise_s10", seed=7, step=4, cam_idx=1)
        self.assertEqual(n1, n2)
        self.assertNotEqual(n1, n3)

        shifted = np.frombuffer(perturb_rgb(raw, "shift_8px"), dtype=np.uint8).reshape(SIZE, SIZE, 3)
        self.assertTrue(np.array_equal(shifted[8, 8], base[0, 0]))
        self.assertTrue(np.array_equal(shifted[0, 0], base[0, 0]))  # edge-padded

        with self.assertRaises(ValueError):
            perturb_rgb(raw, "unknown_condition")

    def test_summarize_ood(self):
        eps = [
            {"condition": "clean", "suite": "libero_object", "success": True, "steps": 100},
            {"condition": "dark_0.65", "suite": "libero_object", "success": False, "steps": 280},
        ]
        res = summarize_ood(eps, CONDITIONS)
        self.assertEqual(res["clean"]["rate_pct"], 100.0)
        self.assertEqual(res["dark_0.65"]["rate_pct"], 0.0)

    def test_zerotorch_summary_entries(self):
        summary_path = Path("docs/data/smolvla-plus-summary.json")
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        stages = data["stages"]
        for key in ("zerotorch_py", "pure_cpp_graph", "cpp_so"):
            self.assertIn(key, stages)
            self.assertIs(stages[key]["torch_imported"], False)
        self.assertLess(stages["pure_cpp_graph"]["mean_ms"], 95.0)
        self.assertLess(stages["cpp_so"]["mean_ms"], 95.0)


if __name__ == "__main__":
    unittest.main()
