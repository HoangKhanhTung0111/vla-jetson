"""Rewrite eligible SmolVLA ONNX Linear inputs as explicit signed TensorRT W8A8 Q/DQ."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from vla_jetson.libero_assets import WEIGHTS_SHA


def per_output_rows(weights):
    matrix = weights.astype(np.float32)
    scales = (np.max(np.abs(matrix), axis=1) / 127).clip(min=np.finfo(np.float16).tiny).astype(np.float16)
    codes = np.clip(np.rint(matrix / scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return codes, scales


def weight_source(graph, initializers, name):
    transpose = False
    while name in graph:
        node = graph[name]
        if node.op_type == "Transpose" and tuple(node.attribute[0].ints) == (1, 0):
            transpose = not transpose
        elif node.op_type not in ("Cast", "Identity"):
            return None
        name = node.input[0]
    tensor = initializers.get(name)
    if tensor is None or len(tensor.dims) != 2 or not name.startswith("flow.") or not name.endswith(".weight"):
        return None
    return tensor, transpose, name.removeprefix("flow.").removesuffix(".weight")


def quantize_model(model, component, plan, maxima):
    graph = model.graph
    producers = {output: node for node in graph.node for output in node.output}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    nodes, quantized, ignored = [], [], []
    for node in graph.node:
        if node.op_type != "MatMul":
            nodes.append(node)
            continue
        source = weight_source(producers, initializers, node.input[1])
        if source is None:
            nodes.append(node)
            continue
        tensor, transposed, name = source
        is_mlp = ".mlp." in name
        sensitive = not name.startswith("vlm_with_expert.") or "connector" in name
        if sensitive or min(tensor.dims) < 64 or (plan == "selective" and (component != "expert" or not is_mlp)):
            ignored.append({"module": name, "parameter_count": int(np.prod(tensor.dims)), "reason": "precision policy"})
            nodes.append(node)
            continue
        if name not in maxima or not np.isfinite(maxima[name]) or not transposed:
            ignored.append({"module": name, "parameter_count": int(np.prod(tensor.dims)),
                            "reason": "missing finite calibration range or unsupported weight layout"})
            nodes.append(node)
            continue
        alias = f"phase6_q{len(quantized):03}"
        codes, scales = per_output_rows(numpy_helper.to_array(tensor))
        activation_scale = np.asarray(max(maxima[name] / 127, np.finfo(np.float16).tiny), dtype=np.float16)
        constants = {"w8": codes.T.copy(), "wscale": scales, "wzero": np.zeros(scales.shape, dtype=np.int8),
                     "ascale": activation_scale, "azero": np.asarray(0, dtype=np.int8)}
        graph.initializer.extend(numpy_helper.from_array(value, f"{alias}_{key}") for key, value in constants.items())
        nodes.extend((
            helper.make_node("QuantizeLinear", [node.input[0], f"{alias}_ascale", f"{alias}_azero"],
                             [f"{alias}_activation_int8"], name=f"{alias}_activation_quantize"),
            helper.make_node("DequantizeLinear", [f"{alias}_activation_int8", f"{alias}_ascale", f"{alias}_azero"],
                             [f"{alias}_activation_fp16"], name=f"{alias}_activation_dequantize"),
            helper.make_node("DequantizeLinear", [f"{alias}_w8", f"{alias}_wscale", f"{alias}_wzero"],
                             [f"{alias}_weights_fp16"], name=f"{alias}_weight_dequantize", axis=1),
        ))
        node.input[0] = f"{alias}_activation_fp16"
        node.input[1] = f"{alias}_weights_fp16"
        nodes.append(node)
        quantized.append({"module": name, "onnx_node": node.name, "tag": alias,
                          "parameter_count": int(np.prod(tensor.dims)), "activation_scale": float(activation_scale)})
    del graph.node[:]
    graph.node.extend(nodes)
    return {"requested": quantized, "left_in_fp16": ignored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", choices=("selective", "maximum"), required=True)
    parser.add_argument("--components", nargs="+", choices=("vision", "prefix", "expert"),
                        default=("vision", "prefix", "expert"))
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration["weights_sha256"] != WEIGHTS_SHA or not calibration["samples"]:
        raise ValueError("Missing disjoint calibration observations for this checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.components:
        model = onnx.load(args.onnx / f"{name}.onnx")
        receipt = quantize_model(model, name, args.plan, calibration["activation_absmax"])
        onnx.checker.check_model(model)
        onnx.save(model, args.output / f"{name}.onnx")
        spec = json.loads((args.onnx / f"{name}.json").read_text(encoding="utf-8"))
        (args.output / f"{name}.json").write_text(json.dumps(spec | {"qdq": receipt}, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: requested {len(receipt['requested'])} native INT8 matrix multiplications", flush=True)


if __name__ == "__main__":
    main()
