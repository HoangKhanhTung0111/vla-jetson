"""Build inspected TensorRT 10.3 plans from the fixed-shape LIBERO ONNX components."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from vla_jetson.libero_assets import WEIGHTS_SHA
from vla_jetson.libero_trt import tensorrt


def build(trt, source, target, timings, workspace_mib):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib << 20)
    config.builder_optimization_level = 3
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    timing_bytes = timings.read_bytes() if timings.exists() else b""
    config.set_timing_cache(config.create_timing_cache(timing_bytes), ignore_mismatch=False)
    start = monotonic()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT returned no engine after tactic selection")
    target.write_bytes(bytes(blob))
    timings.write_bytes(bytes(config.get_timing_cache().serialize()))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(blob)
    if engine is None:
        raise RuntimeError("TensorRT could not reload the serialized plan")
    inspector = engine.create_engine_inspector()
    description = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    target.with_suffix(".layers.json").write_text(description + "\n", encoding="utf-8")
    return {"build_seconds": monotonic() - start, "plan_bytes": target.stat().st_size,
            "engine_sha256": sha256(target.read_bytes()).hexdigest(),
            "device_memory_bytes": int(engine.device_memory_size_v2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--components", nargs="+", choices=("vision", "prefix", "expert"),
                        default=("vision", "prefix", "expert"))
    parser.add_argument("--workspace-mib", type=int, default=512)
    parser.add_argument("--fp16-fallback", type=Path, help="Supply verified FP16 components for a mixed plan")
    args = parser.parse_args()
    trt = tensorrt()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "engines.json"
    report = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
              {"weights_sha256": WEIGHTS_SHA, "runtime": args.runtime, "tensorrt": trt.__version__,
               "components": {}, "errors": {}})
    if report["runtime"] != args.runtime:
        parser.error("Choose a fresh directory for a different runtime")
    for component in args.components:
        print(f"Building {component} for {args.runtime}", flush=True)
        try:
            spec = json.loads((args.onnx / f"{component}.json").read_text(encoding="utf-8"))
            if spec["checkpoint"] != WEIGHTS_SHA:
                raise ValueError("The ONNX graph does not match the verified LIBERO checkpoint")
            plan = args.output / f"{component}.plan"
            measurements = build(trt, args.onnx / f"{component}.onnx", plan, args.output / "timings.cache",
                                 args.workspace_mib)
            report["components"][component] = spec | measurements | {"file": plan.name}
            report["errors"].pop(component, None)
        except (RuntimeError, OSError, ValueError) as error:
            report["components"].pop(component, None)
            report["errors"][component] = str(error)
            print(f"{component}: {error}", flush=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.fp16_fallback:
        control = json.loads(args.fp16_fallback.read_text(encoding="utf-8"))
        if control["weights_sha256"] != WEIGHTS_SHA or control["runtime"] != "trt-fp16":
            raise ValueError("The fallback manifest must match the checkpoint and FP16 runtime")
        for component, spec in control["components"].items():
            if component not in report["components"]:
                relative = os.path.relpath(args.fp16_fallback.parent / spec["file"], args.output)
                report["components"][component] = spec | {"file": relative, "fp16_fallback": True}
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["components"] or (report["errors"] and not args.fp16_fallback):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
