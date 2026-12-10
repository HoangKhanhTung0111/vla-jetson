"""Check real packed model archives and measure per-layer reconstruction error."""

import argparse
from collections import defaultdict
import csv
import json
from math import sqrt
from pathlib import Path

import torch

from vla_jetson.quantization import QuantSpec, QuantizedTensor, dequantize


def audit(runs: Path, output: Path) -> None:
    torch.set_num_threads(2)
    fp16 = torch.load(runs / "fp16/policy.pt", map_location="cpu", weights_only=True)["state_dict"]
    rows = []
    summary = {}
    with torch.inference_mode():
        for variant in ("w8a16", "w4a16"):
            packed = torch.load(runs / variant / "policy.pt", map_location="cpu", weights_only=True)
            state = packed["state_dict"]
            layers = packed["preparation"]["layers"]
            component_stats = defaultdict(lambda: {"parameters": 0, "squared_error": 0.0, "squared_weights": 0.0})
            for name, meta in layers.items():
                float_key = name + ".weight"
                if float_key in state:
                    raise ValueError(f"Dense duplicate in packed archive: {name}")
                payload, scales = (state[f"{name}.{key}"] for key in ("packed_weight", "weight_scales"))
                if payload.numel() * payload.element_size() != meta["payload_bytes"]:
                    raise ValueError(f"Weight payload differs from the preparation record: {name}")
                spec = QuantSpec(**meta["spec"])
                reference = fp16[float_key]
                recovered = dequantize(QuantizedTensor(spec, payload, scales, None), reference.dtype)
                delta = recovered.float() - reference.float()
                error = delta.square().sum().item()
                weight_norm = reference.float().square().sum().item()
                count = reference.numel()
                rows.append({"variant": variant, "layer": name, "component": meta["component"],
                             "parameters": count, "rmse": sqrt(error / count), "max_abs_error": delta.abs().max().item(),
                             "relative_l2": sqrt(error / weight_norm) if weight_norm else 0.0})
                group = component_stats[meta["component"]]
                group["parameters"] += count
                group["squared_error"] += error
                group["squared_weights"] += weight_norm
            summary[variant] = {
                key: {"parameters": group["parameters"], "rmse": sqrt(group["squared_error"] / group["parameters"]),
                      "relative_l2": sqrt(group["squared_error"] / group["squared_weights"])}
                for key, group in component_stats.items()
            }
            del packed, state
    with (output / "weight_reconstruction.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "weight_reconstruction.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.runs, args.output)


if __name__ == "__main__":
    main()
