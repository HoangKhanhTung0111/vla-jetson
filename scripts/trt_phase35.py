"""Inspect TensorRT tactics at the observed vision, prefix and denoising shapes."""

import argparse
import json
from pathlib import Path
import subprocess

from scripts.probe_trt_ptq import build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.micro.read_text(encoding="utf-8"))["cases"]
    results = {}
    for case in cases:
        component = case["component"]
        if component in results:
            continue
        shape = tuple(case[key] for key in ("m", "k", "n"))
        directory = args.output / component
        directory.mkdir(parents=True, exist_ok=True)
        probes = {}
        for bits in (16, 4, 8):
            try:
                probes[str(bits)] = build(bits, directory, shape=shape, optimization=3)
            except (AttributeError, ImportError, RuntimeError, TypeError, OSError, subprocess.TimeoutExpired) as error:
                probes[str(bits)] = {"error": str(error)}
        results[component] = {"observed_mkn": shape, "engines": probes}
    (args.output / "trt-results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
