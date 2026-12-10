"""Time two FP16 factor GEMMs versus the observed dense Orin GEMM shapes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.micro_phase35 import measure, shapes
from vla_jetson.low_rank import FactorizedLinear, budget_rank, weight_cost
from vla_jetson.smolvla_assets import sha256


@torch.inference_mode()
def run(args) -> None:
    torch.manual_seed(421)
    torch.set_float32_matmul_precision("highest")
    rows = shapes(json.loads(args.trace.read_text(encoding="utf-8")))
    cases = []
    capture = []
    for item in rows:
        m, k, n = (item[key] for key in ("m", "k", "n"))
        x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
        weight = torch.randn(n, k, device="cuda", dtype=torch.float16) * k ** -0.5
        tag = f"{item['component']}/{m}x{k}x{n}"
        dense = lambda x=x, weight=weight: F.linear(x, weight)
        methods = {"dense": {**weight_cost(k, n, rows=m), **measure(dense)}}
        capture.append((f"{tag}/dense", dense))
        for ratio in (25, 50, 75, 90):
            rank = budget_rank(k, n, ratio / 100)
            up = torch.randn(n, rank, device="cuda", dtype=torch.float16) * rank ** -0.5
            down = torch.randn(rank, k, device="cuda", dtype=torch.float16) * k ** -0.5
            layer = FactorizedLinear(up, down)
            actual = layer(x)
            expected = F.linear(x.float(), up.float() @ down.float())
            torch.testing.assert_close(actual.float(), expected, atol=0.004, rtol=0.004)
            op = lambda x=x, layer=layer: layer(x)
            methods[str(ratio)] = {"rank": rank, **weight_cost(k, n, rank, m), **measure(op),
                                   "oracle_max_abs": (actual.float() - expected).abs().max().item(),
                                   "intermediate_bytes": 2 * m * rank}
            capture.append((f"{tag}/rank-{ratio}", op))
        cases.append(item | {"methods": methods})
    if args.nsight:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            # Establish a CUDA device-copy record in the export independently of the GEMM ranges.
            small = torch.empty(1024, dtype=torch.uint8, device="cuda")
            copy = small.clone()
            for label, operation in capture:
                with torch.cuda.nvtx.range(f"gemm/{label}"):
                    for _ in range(4):
                        operation()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
    result = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "trace_sha256": sha256(args.trace),
              "warmups": 8, "iterations": 30, "traced_iterations": 4 if args.nsight else 0, "cases": cases}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Phase 3.5 FP16 shape trace")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nsight", action="store_true", help="capture four extra calls per method after timing")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
