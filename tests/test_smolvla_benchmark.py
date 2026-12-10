"""Test benchmark contracts without Jetson hardware or model weights."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vla_jetson.benchmark_metrics import action_error, percentile, quality, rail_energy, timing
from vla_jetson.smolvla_assets import REFINEMENT_EPISODES, dataset_files, manifest, refinement_files
from vla_jetson.smolvla_dataset import REFERENCE_EPISODES, measured_starts, verify_reference
from vla_jetson.smolvla_runtime import checkpoint_storage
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

    def test_scores_each_dimension_in_dataset_order(self):
        rows = [{"prediction": [[2, 0], [4, 1]], "target": [[0, 0], [0, 1]], "state": [1, 1]}]
        scores = quality(rows, ["shoulder", "gripper"])
        self.assertEqual(scores["policy"]["full_chunk_by_dimension"]["shoulder"]["mae"], 3)
        self.assertEqual(scores["policy"]["first_action_by_dimension"]["gripper"]["rmse"], 0)
        self.assertEqual(scores["hold_current_state"]["full_chunk_by_dimension"]["gripper"]["mae"], 0.5)

    def test_energy_integrates_actual_clock_and_extends_edge_samples(self):
        samples = [{"elapsed_ms": 200, "vdd_in_mw": 10_000}, {"elapsed_ms": 600, "vdd_in_mw": 30_000}]
        energy = rail_energy(samples, 1000, 2)
        self.assertAlmostEqual(energy["estimated_board_joules"], 22)
        self.assertAlmostEqual(energy["estimated_joules_per_chunk"], 11)
        self.assertAlmostEqual(energy["interior_coverage_fraction"], 0.4)
        with self.assertRaises(ValueError):
            rail_energy(samples[::-1], 1000, 2)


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

    def test_refinement_evaluation_does_not_reuse_prior_windows_or_reference_episodes(self):
        self.assertTrue(set(REFINEMENT_EPISODES).isdisjoint(REFERENCE_EPISODES))
        self.assertTrue(set(REFINEMENT_EPISODES).isdisjoint(manifest()["dataset"]["episodes"]))
        self.assertEqual(len(refinement_files()), 12)

    def test_reference_receipt_rejects_overlap_and_unverified_statistics(self):
        with patch("vla_jetson.smolvla_dataset.reference_statistics", return_value={"episodes": [3]}) as stats:
            with self.assertRaisesRegex(ValueError, "overlap"):
                verify_reference(Path("unused"), {"episodes": [10]}, (10,))
            stats.assert_not_called()
            with self.assertRaisesRegex(ValueError, "do not match"):
                verify_reference(Path("unused"), {"episodes": [4]}, (10,))
            verify_reference(Path("unused"), {"episodes": [3]}, (10,))


class CheckpointStorageTests(unittest.TestCase):
    def test_storage_inventory_reads_header_without_loading_weights(self):
        header = json.dumps({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                             "b": {"dtype": "F32", "shape": [], "data_offsets": [4, 8]}}).encode()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "sample.safetensors"
            checkpoint.write_bytes(len(header).to_bytes(8, "little") + header + bytes(8))
            inventory = checkpoint_storage(checkpoint)
            self.assertEqual(inventory["BF16"], {"tensors": 1, "elements": 2, "bytes": 4})
            self.assertEqual(inventory["F32"], {"tensors": 1, "elements": 1, "bytes": 4})


class TegrastatsTests(unittest.TestCase):
    def test_ram_power_and_temperature_use_instantaneous_columns(self):
        sample = parse("RAM 1998/15656MB (lfb 31x4MB) gpu@55.125C VDD_IN 7701mW/7660mW")
        self.assertEqual(sample, {"ram_used_mib": 1998, "ram_total_mib": 15656,
                                  "vdd_in_mw": 7701, "gpu_temperature_c": 55.125})

    def test_missing_power_rail_is_not_replaced_by_another_rail(self):
        self.assertIsNone(parse("VDD_CPU_GPU_CV 2133mW/2100mW")["vdd_in_mw"])
