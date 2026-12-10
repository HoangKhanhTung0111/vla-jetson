"""Check the pack adapter, startup staging and Jetson kernel oracles."""

from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.summarize_phase35_trace import summarize

if find_spec("torch") is not None:
    import torch
    from torch import nn

    from scripts.micro_phase35 import benchmark
    from vla_jetson.native_ptq import int4_operator_bytes, stage_dense_weights
    from vla_jetson.quantization import quantize
    from vla_jetson.smolvla_ptq import PackedLinear


@unittest.skipUnless(find_spec("torch"), "requires the existing PyTorch environment")
class NativeAdapterTests(unittest.TestCase):
    def test_native_nibble_transform_and_validation(self):
        codes = torch.tensor([[-8, 7, -1, 0]], dtype=torch.int8)
        self.assertEqual(int4_operator_bytes(codes).tolist(), [[0x0F, 0x78]])
        with self.assertRaises(ValueError):
            int4_operator_bytes(codes[:, :3])

    def test_staging_releases_packed_buffers_and_keeps_exact_output(self):
        linear = nn.Linear(5, 3).eval()
        packed = PackedLinear(linear, quantize(linear.weight, bits=4, axis=0, group_size=4))
        model = nn.Sequential(packed)
        inputs = torch.arange(10, dtype=torch.float32).reshape(2, 5) / 10
        oracle = model(inputs)
        report = stage_dense_weights(model)
        torch.testing.assert_close(model(inputs), oracle, atol=0, rtol=0)
        self.assertEqual(report["staged_layers"], 1)
        self.assertEqual(set(model.state_dict()), {"0.weight", "0.bias"})

    def test_native_kernels_match_small_oracles_on_jetson(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 7):
            self.skipTest("requires the Orin CUDA target")
        report = benchmark({"component": "expert", "m": 7, "k": 128, "n": 32, "calls": 1})
        self.assertLess(report["int4_oracle_max_abs"], 0.025)
        self.assertLess(report["int8_oracle_max_abs"], 0.005)


class NsightSummaryTests(unittest.TestCase):
    def test_attribution_uses_host_launch_correlation_and_thread(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                  CREATE TABLE StringIds(id,value);
                  INSERT INTO StringIds VALUES(1,'kernel');
                  CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
                  INSERT INTO NVTX_EVENTS VALUES(10,30,7,'dequant_forward/expert',NULL);
                  CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId);
                  INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(20,7,101),(20,8,102);
                  CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,correlationId,demangledName);
                  INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(500,1500,101,1),(500,2500,102,1);
                  CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind,bytes,start,end);
                  INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(1,64,2000,3000);
                """)
            summary = summarize(path)
        self.assertEqual(summary["total_cuda_kernels"], 2)
        self.assertEqual(summary["kernels_by_launch_range"]["dequant_forward/expert"], {"kernels": 1, "gpu_ms": 0.001})
        self.assertEqual(summary["kernels_by_launch_range"]["other"], {"kernels": 1, "gpu_ms": 0.002})
        self.assertEqual(summary["explicit_gpu_copies_by_kind"]["1"]["bytes"], 64)
