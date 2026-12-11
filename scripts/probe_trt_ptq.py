"""Try a tiny explicit Q/DQ GEMM with the installed TensorRT Python bindings."""

import argparse
import json
from pathlib import Path
import subprocess


def build(bits: int, target: Path, *, shape=(32, 128, 64), optimization: int = 1, active_k=None) -> dict:
    import numpy as np
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 64 * (1 << 20))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = optimization

    m, k, n = shape
    if active_k is not None and not 0 < active_k <= k:
        raise ValueError("Active K must fit the requested GEMM shape")
    padded_k = ((k + 63) // 64) * 64 if bits == 4 else k
    real_type = trt.float16 if bits in (4, 16) else trt.float32
    numpy_type = np.float16 if bits in (4, 16) else np.float32
    data = network.add_input("x", real_type, (m, padded_k))
    constant = np.random.default_rng(2).normal(0, 0.1, (n, padded_k)).astype(numpy_type)
    retained_columns = k if active_k is None else active_k
    constant[:, retained_columns:] = 0
    weight = network.add_constant(constant.shape, constant).get_output(0)
    if bits == 4:
        scale_shape = (n, padded_k // 64)
        scale_value = 0.05
        integer = trt.int4
    else:
        scale_shape = ()
        scale_value = 0.01
        integer = trt.int8
    scales = network.add_constant(scale_shape, np.full(scale_shape, scale_value, dtype=numpy_type)).get_output(0)

    def qdq(tensor):
        quantized = network.add_quantize(tensor, scales, integer)
        restored = network.add_dequantize(quantized.get_output(0), scales, real_type)
        if bits == 4:
            quantized.axis = 1
            restored.axis = 1
        return restored.get_output(0)

    if bits in (4, 8):
        weight = qdq(weight)
    if bits == 8:
        data = qdq(data)
    gemm = network.add_matrix_multiply(data, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE)
    gemm.get_output(0).name = "result"
    network.mark_output(gemm.get_output(0))
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return {"built": False, "version": trt.__version__, "error": "builder returned no engine; see stderr log"}
    engine_path = target / f"trt-int{bits}.plan"
    engine_path.write_bytes(bytes(serialized))
    executable = "/usr/src/tensorrt/bin/trtexec"
    log_path = target / f"trtexec-int{bits}.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run([executable, f"--loadEngine={engine_path}", "--warmUp=100", "--duration=0",
                                 "--iterations=20", f"--exportLayerInfo={target / f'trt-int{bits}-layers.json'}"],
                                stdout=log, stderr=subprocess.STDOUT, timeout=120, check=False)
    return {"built": True, "version": trt.__version__, "engine_bytes": engine_path.stat().st_size,
            "trtexec_exit": result.returncode, "engine_mkn": [m, padded_k, n]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = {}
    for bits in (8, 4):
        try:
            output[str(bits)] = build(bits, args.output)
        except (AttributeError, ImportError, RuntimeError, TypeError, OSError, subprocess.TimeoutExpired) as error:
            output[str(bits)] = {"error": str(error)}
    (args.output / "trt-probes.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
