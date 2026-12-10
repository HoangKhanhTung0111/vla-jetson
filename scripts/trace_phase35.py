"""Capture one warmed SmolVLA chunk with CUDA events and Nsight NVTX ranges."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from vla_jetson.smolvla_assets import REFINEMENT_EPISODES
from vla_jetson.smolvla_benchmark import infer, load_policy
from vla_jetson.smolvla_dataset import load_observations, verify_reference
from vla_jetson.smolvla_ptq import PackedLinear, apply_ptq, component_for, read_archive


def trace(args) -> None:
    assets = args.assets.resolve()
    reference = json.loads(args.statistics.read_text(encoding="utf-8"))
    verify_reference(assets / "dataset", reference, REFINEMENT_EPISODES)
    policy, pre, post, _ = load_policy(assets, reference["stats"], torch.float16)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.variant != "fp16":
        prep = apply_ptq(policy, args.variant, 64)
        read_archive(policy, args.archive, prep, None)
    _, warmups, trials = load_observations(assets / "dataset", policy.config.chunk_size, 1, 8, (REFINEMENT_EPISODES[0],))
    events = []
    domains = Counter()
    active = []

    def event(kind, category, operation, *args, **kwargs):
        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with torch.cuda.nvtx.range(f"{kind}/{category}"):
            first.record()
            out = operation(*args, **kwargs)
            last.record()
        events.append((kind, category, first, last))
        return out

    original_linear = nn.functional.linear

    def linear(inputs, weight, bias=None):
        category = active[-1] if active else "other"
        domains[(category, prod(inputs.shape[:-1]), weight.shape[1], weight.shape[0], str(inputs.dtype))] += 1
        return event("gemm", category, original_linear, inputs, weight, bias)

    payload_reads, dense_writes = Counter(), Counter()
    with torch.inference_mode():
        run = lambda example, seed: infer(torch, policy, pre, post, example, seed, False, torch.float16, True)
        run(warmups[0], 1729)
        expected = run(trials[0], 1733)
        with ExitStack() as stack:
            for name, module in policy.named_modules():
                if not isinstance(module, (nn.Linear, PackedLinear)):
                    continue
                component = component_for(name) or "other"

                def push(layer, inputs, component=component):
                    active.append(component)

                def pop(layer, inputs, output):
                    active.pop()

                stack.callback(module.register_forward_pre_hook(push).remove)
                stack.callback(module.register_forward_hook(pop).remove)
                if isinstance(module, PackedLinear):
                    def restore(reason, layer=module, component=component, original=module.materialize):
                        out = event(f"dequant_{reason}", component, original, reason)
                        payload_reads[component] += layer.packed_weight.numel() * layer.packed_weight.element_size()
                        payload_reads[component] += layer.weight_scales.numel() * layer.weight_scales.element_size()
                        dense_writes[component] += out.numel() * out.element_size()
                        return out

                    stack.enter_context(patch.object(module, "materialize", restore))
            stack.enter_context(patch.object(nn.functional, "linear", linear))
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                with torch.cuda.nvtx.range("phase35_policy_chunk"):
                    measured = run(trials[0], 1733)
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
    if expected["prediction"] != measured["prediction"] or expected["noise_sha256"] != measured["noise_sha256"]:
        raise RuntimeError("Tracing changed the paired output")
    args.output.write_text(json.dumps({
        "variant": args.variant, "episode": measured["episode"], "frame": measured["frame"],
        "initial_noise": measured["noise_sha256"], "untraced_policy_ms": expected["policy_ms"],
        "gemm_shapes": [{"component": c, "m": m, "k": k, "n": n, "input_dtype": dtype, "calls": calls}
                        for (c, m, k, n, dtype), calls in domains.items()],
        "event_spans": [{"kind": kind, "component": category, "ms": first.elapsed_time(last)}
                        for kind, category, first, last in events],
        "minimum_packed_and_scale_read_bytes": dict(payload_reads),
        "minimum_dense_weight_write_bytes": dict(dense_writes),
        "matched_prediction": True,
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("fp16", "w8a16", "w4a16"), required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.variant != "fp16" and args.archive is None:
        parser.error("Supply the Phase 3 archive for a packed variant")
    trace(args)


if __name__ == "__main__":
    main()
