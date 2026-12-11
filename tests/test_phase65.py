"""Keep memory and Pareto accounting verifiable without a Jetson."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.analyze_phase65 import frontier, measured, profiles, wilson
from scripts.audit_phase65_memory import audit, replay
from scripts.benchmark_phase65 import BY_KEY, orders
from scripts.probe_phase65_w4 import fused_layers
from vla_jetson.libero_assets import WEIGHTS_SHA
from vla_jetson.phase65_memory import RANGE_PREFIX, STAGES


class AllocationTests(unittest.TestCase):
    def test_live_addresses_carry_forward_and_are_reused(self):
        events = [(2, 0, 99, 100, "allocation"), (5, 0, 100, 300, "allocation"),
                  (6, 0, 99, 0, "deallocation"), (7, 0, 99, 200, "allocation")]
        result = replay(events, {"load": (1, 4), "steady": (4, 8)})
        self.assertEqual(result["stages"]["steady"], {"initial_active_bytes": 100, "peak_active_bytes": 500,
                                                     "final_active_bytes": 500})
        self.assertEqual(result["unmatched_frees_before_steady_state_end"], 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay([(2, 0, 99, 100, "allocation"), (3, 0, 99, 100, "allocation")], {"load": (1, 5)})

    def test_sqlite_audit_filters_host_memory_and_reports_missing_device_data(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "example.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE StringIds (id,value);
                    CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
                    CREATE TABLE ENUM_CUDA_DEV_MEM_EVENT_OPER(id,label);
                    CREATE TABLE ENUM_CUDA_MEM_KIND(id,label);
                    INSERT INTO ENUM_CUDA_DEV_MEM_EVENT_OPER VALUES (0,'Allocation'), (1,'Deallocation');
                    INSERT INTO ENUM_CUDA_MEM_KIND VALUES (0,'Device'), (1,'Pinned');
                """)
                db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,7,?,NULL)",
                               [(i * 10 + 1, i * 10 + 9, RANGE_PREFIX + stage) for i, stage in enumerate(STAGES)])
                db.commit()
                with self.assertRaisesRegex(ValueError, "no CUDA memory"):
                    audit(path)
                db.executescript("""
                    CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS
                        (start,globalPid,deviceId,address,bytes,memKind,memoryOperationType);
                    INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES
                        (15,9,0,101,100,0,0), (25,9,0,102,50,0,0), (45,9,0,103,999,1,0);
                """)
            summary = audit(path)
            self.assertEqual(summary["included_memory_kinds"], ["device"])
            self.assertEqual(summary["stages"]["steady_state"]["peak_active_bytes"], 150)


class ParetoTests(unittest.TestCase):
    def test_dominance_keeps_ties_and_excludes_unmeasured_points(self):
        data = [{"id": "a", "time": 1, "memory": 4}, {"id": "b", "time": 1, "memory": 4},
                {"id": "c", "time": 2, "memory": 3}, {"id": "dominated", "time": 2, "memory": 4},
                {"id": "unknown", "time": 0, "memory": None}]
        self.assertEqual([row["id"] for row in frontier(data, ("time", "memory"))], ["a", "b", "c"])

    def test_profiles_require_passing_quality_and_all_axes(self):
        faster = {"id": "a", "quality_pass": True, "latency_ms": 1, "board_ram_mib": 4, "gpu_active_bytes": 4,
                  "energy_j_per_chunk": 2, "deployable_bytes": 5}
        low_ram = faster | {"id": "b", "latency_ms": 2, "board_ram_mib": 3}
        fast_failed = faster | {"id": "rejected", "latency_ms": 0, "quality_pass": False}
        incomplete = faster | {"id": "unmeasured", "board_ram_mib": 1, "gpu_active_bytes": None}
        axes = ("latency_ms", "board_ram_mib", "gpu_active_bytes", "deployable_bytes", "energy_j_per_chunk")
        result = profiles([faster, low_ram, fast_failed, incomplete], axes)
        self.assertEqual(result["speed-first"], "a")
        self.assertEqual(result["memory-first"], "b")
        self.assertIn(result["balanced"], ("a", "b"))
        self.assertAlmostEqual(wilson(0, 3)[0], 0)
        self.assertAlmostEqual(wilson(3, 3)[1], 1)

    def test_matched_matrix_order_is_reproducible(self):
        keys = list(BY_KEY)
        order = list(orders(keys, 3))
        self.assertEqual(order, list(orders(keys, 3)))
        self.assertEqual(order[0][0], "torch")
        self.assertTrue(all(set(sequence) == set(keys) for sequence in order))
        variant = BY_KEY["selective-graph-five"]
        self.assertEqual(variant.runtime, "trt-selective-graph-expert")
        self.assertEqual(variant.steps, 5)
        self.assertIn("--cuda-graph-expert", variant.flags(Path("phase6")))

    def test_partial_matrix_never_yields_final_profiles(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "timing/round-0/torch"
            parent.mkdir(parents=True)
            receipt = {"warmups": 2, "power_mode_index": 0, "order": [["torch"]],
                       "storage": {"torch": {"deployable_bytes": 123}}}
            (root / "timing/receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            saved = {"warmups": 2, "repeat": 1, "backend": {"weights_sha256": WEIGHTS_SHA, "denoising_steps": 10,
                                                         "power_mode": "NV Power Mode: MAXN\n0"},
                     "measurements": [{"sha256": "input", "noise_sha256": "noise", "inference_ms": 50,
                                       "actions": [[0.5, 0.0]]}],
                     "inference": {"mean_ms": 50},
                     "resources": {"board_energy_estimate": {"estimated_board_joules": 1.5},
                                   "tegrastats": [{"ram_used_mib": 1000}]}}
            (parent / "benchmark.json").write_text(json.dumps(saved), encoding="utf-8")
            found = measured(root, None)
            self.assertEqual(found["status"], "offline-screening")
            self.assertFalse(found["profiles"])
            self.assertFalse(found["offline_shortlist"])
            self.assertEqual(found["rows"][0]["chunk_mae"], 0)

    def test_w4_classification_requires_fp16_input_and_int4_weights_in_one_tactic(self):
        layer = {"TacticName": "sm80_xmma_gemm_f16f16_by_fusion_tactic",
                 "Inputs": [{"Name": "x", "Format/Datatype": "Half"}, {"Name": "w", "Format/Datatype": "Int4"}]}
        self.assertEqual(fused_layers([layer]), [layer])
        self.assertEqual(fused_layers([layer | {"TacticName": "standalone_dequant"}]), [])


if __name__ == "__main__":
    unittest.main()
