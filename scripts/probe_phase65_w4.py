"""Probe one fixed LIBERO expert GEMM with TensorRT W4A16 and FP16."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from scripts.probe_trt_ptq import build


def fused_layers(rows):
    return [row for row in rows if "gemm" in row.get("TacticName", "").casefold()
            and any("Int4" in item.get("Format/Datatype", "") for item in row.get("Inputs", []))
            and any(item.get("Name") == "x" and "Half" in item.get("Format/Datatype", "")
                    for item in row.get("Inputs", []))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimization-level", type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    from vla_jetson.libero_trt import tensorrt

    trt = tensorrt()
    args.output.mkdir(parents=True, exist_ok=False)
    results = {"tensorrt": trt.__version__, "optimization_level": args.optimization_level,
               "libero_expert_gate_mkn": [50, 480, 1280], "experiments": {}}
    for label, bits, k in (("fp16-native", 16, 480), ("fp16-padded", 16, 512), ("w4a16-padded", 4, 480)):
        folder = args.output / label
        folder.mkdir()
        try:
            row = build(bits, folder, shape=(50, k, 1280), optimization=args.optimization_level, active_k=480)
            if row.get("trtexec_exit") == 0:
                layers = json.loads((folder / f"trt-int{bits}-layers.json").read_text(encoding="utf-8"))["Layers"]
                log = (folder / f"trtexec-int{bits}.log").read_text(encoding="utf-8", errors="replace")
                match = re.search(r"GPU Compute Time:.*?median = ([\d.]+) ms", log)
                row["gpu_median_ms"] = float(match[1]) if match else None
                row["inspected_fused_w4a16"] = fused_layers(layers)
            results["experiments"][label] = row
        except (AttributeError, RuntimeError, OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            results["experiments"][label] = {"error": str(exc)}
    (args.output / "probe.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
