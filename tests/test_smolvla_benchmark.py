"""Test benchmark contracts without Jetson hardware or model weights."""

import unittest

from vla_jetson.benchmark_metrics import action_error, percentile, quality, timing
from vla_jetson.smolvla_assets import dataset_files, manifest
from vla_jetson.smolvla_dataset import REFERENCE_EPISODES, measured_starts
from vla_jetson.tegrastats import parse


class BenchmarkMetricTests(unittest.TestCase):
    def test_latency_percentiles_and_chunks_per_second(self):
        self.assertEqual(percentile([30, 10, 20], 0.50), 20)
        self.assertAlmostEqual(percentile([30, 10, 20], 0.95), 29)
        self.assertEqual(timing([10, 30])["chunks_per_second"], 50)

    def test_quality_uses_the_aligned_first_step_and_full_chunk(self):
        rows = [{"prediction": [[1, 0], [3, 2]], "target": [[1, 0], [1, 0]], "state": [0, 0]}]
        result = quality(rows)
        self.assertEqual(result["policy"]["first_action"]["mae"], 0)
        self.assertEqual(result["policy"]["full_chunk"]["mae"], 1)
        self.assertEqual(result["hold_current_state"]["full_chunk"]["mae"], 0.5)

    def test_action_error_rejects_misalignment_and_nonfinite_values(self):
        for bad in ([], [[1, 2]], [[float("nan")]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                action_error(bad, [[1]])


class DatasetSelectionTests(unittest.TestCase):
    def test_stratified_starts_leave_complete_windows(self):
        self.assertEqual(measured_starts(454, 50, 10), [36, 73, 110, 146, 183, 220, 257, 293, 330, 367])
        with self.assertRaises(ValueError):
            measured_starts(50, 50, 1)

    def test_asset_manifest_selects_two_camera_files_per_episode(self):
        self.assertEqual(manifest()["dataset"]["episodes"], [0, 1, 2])
        self.assertTrue(set(manifest()["dataset"]["episodes"]).isdisjoint(REFERENCE_EPISODES))
        parquet, videos = dataset_files(2)
        self.assertTrue(parquet.endswith("episode_000002.parquet"))
        self.assertEqual(set(videos), {"top", "wrist"})


class TegrastatsTests(unittest.TestCase):
    def test_ram_power_and_temperature_use_instantaneous_columns(self):
        sample = parse("RAM 1998/15656MB (lfb 31x4MB) gpu@55.125C VDD_IN 7701mW/7660mW")
        self.assertEqual(sample, {"ram_used_mib": 1998, "ram_total_mib": 15656,
                                  "vdd_in_mw": 7701, "gpu_temperature_c": 55.125})

    def test_missing_power_rail_is_not_replaced_by_another_rail(self):
        self.assertIsNone(parse("VDD_CPU_GPU_CV 2133mW/2100mW")["vdd_in_mw"])
