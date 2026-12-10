"""Benchmark known-answer CUDA GEMMs on the observed SmolVLA shapes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import torch
from torch import nn
from torch.nn import functional as F

from vla_jetson.native_ptq import NativeLinear
from vla_jetson.quantization import dequantize, quantize
from vla_jetson.smolvla_ptq import PackedLinear


def measure(operation, iterations: int = 30) -> dict:
    for _ in range(8):
        operation()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iterations)]
    before = perf_counter_ns()
    for start, end in events:
        start.record()
        result = operation()
        end.record()
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - before) / 1_000_000
    samples = [start.elapsed_time(end) for start, end in events]
    return {"mean_cuda_ms": mean(samples), "p50_cuda_ms": median(samples), "host_ms_per_call": elapsed / iterations,
            "samples_cuda_ms": samples}


def shapes(trace: dict) -> list[dict]:
    groups = defaultdict(dict)
    for row in trace["gemm_shapes"]:
        if row["component"] not in ("vision", "language", "expert"):
            continue
        key = row["m"], row["k"], row["n"]
        groups[row["component"]][key] = row["calls"] + groups[row["component"]].get(key, 0)
    result = []
    for component, dims in groups.items():
        ranked = sorted(dims, key=lambda s: dims[s] * s[0] * s[1] * s[2], reverse=True)
        for m, k, n in ranked[:2]:
            result.append({"component": component, "m": m, "k": k, "n": n, "calls": dims[(m, k, n)]})
    return result


@torch.inference_mode()
def benchmark(row: dict, *, counter: str | None = None) -> dict:
    m, k, n = (row[s] for s in ("m", "k", "n"))
    torch.manual_seed(27)
    layer = nn.Linear(k, n, bias=False, dtype=torch.float16, device="cuda")
    x = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.5
    q4 = quantize(layer.weight, bits=4, axis=0, group_size=64)
    unfused = PackedLinear(layer, q4)
    native4 = NativeLinear(layer, 4)
    # Independent, floating-point oracle for the grouped symmetric weights.
    restored = dequantize(q4, torch.bfloat16)
    expected4 = F.linear(x.to(torch.bfloat16), restored).to(torch.float16)
    actual4 = native4(x)
    torch.testing.assert_close(actual4, expected4, atol=0.02, rtol=0.025)
    scale = x.abs().amax().float().item() / 127
    native8 = NativeLinear(layer, 8, scale)
    qx = (x.float() / scale).round().clamp(-127, 127) * scale
    qw = dequantize(quantize(layer.weight, bits=8, axis=0))
    expected8 = F.linear(qx, qw).to(torch.float16)
    actual8 = native8(x)
    torch.testing.assert_close(actual8, expected8, atol=0.002, rtol=0.002)
    operations = {"fp16": lambda: layer(x), "unfused_int4": lambda: unfused(x),
                  "fused_int4_bf16": lambda: native4(x), "native_int8": lambda: native8(x),
                  "dequant_only": lambda: unfused.weight}
    if counter is not None:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(2):
            operations[counter]()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return row
    results = {name: measure(operation) for name, operation in operations.items()}
    flops = 2 * m * n * k
    io_bytes = 2 * (m * k + n * k + m * n)
    return {**row, "fp16_flops": flops, "fp16_minimum_io_bytes": io_bytes, "fp16_ideal_flops_per_byte": flops / io_bytes,
            "int4_oracle_max_abs": (actual4 - expected4).float().abs().max().item(),
            "int8_oracle_max_abs": (actual8 - expected8).float().abs().max().item(), "methods": results}


@torch.inference_mode()
def run(args) -> None:
    source = json.loads(args.trace.read_text(encoding="utf-8"))
    selected = shapes(source)
    if args.counter:
        row = next(row for row in selected if row["component"] == args.component)
        rows = [benchmark(row, counter=args.counter)]
        result = {"cases": rows}
    else:
        result = {"cases": [benchmark(row) for row in selected]}
        copy_bytes = 64 * (1 << 20)
        source = torch.ones(copy_bytes, dtype=torch.uint8, device="cuda")
        destination = torch.empty_like(source)
        copy = measure(lambda: destination.copy_(source))
        result["stream_copy"] = {**copy, "read_and_write_bytes": 2 * copy_bytes,
                                 "effective_gb_per_second": 2 * copy_bytes / copy["mean_cuda_ms"] / 1_000_000}
        matrix = torch.ones((2048, 2048), dtype=torch.float16, device="cuda")
        dense = measure(lambda: matrix @ matrix, 15)
        result["dense_fp16_reference"] = {**dense, "m": 2048, "k": 2048, "n": 2048,
                                          "effective_tflops": 2 * 2048**3 / dense["mean_cuda_ms"] / 1_000_000_000}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counter", choices=("fp16", "unfused_int4", "fused_int4_bf16", "native_int8", "dequant_only"))
    parser.add_argument("--component", choices=("vision", "language", "expert"), default="expert")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
