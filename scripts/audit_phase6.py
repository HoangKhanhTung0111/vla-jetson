"""Audit numeric drift, engine precision and matching Nsight CUDA activity."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean


NATIVE_INT8 = re.compile(r"i8i32|s8[_x]?s8|int8[_x]?(?:int8|int32)|gemm[^ ]*_s8_", re.IGNORECASE)
FULL_CHUNK_LIMIT = 0.04
FIRST_ACTION_LIMIT = 0.04


def is_int8_matrix(row):
    tactic = row.get("TacticName", "")
    inputs = sum(bool(re.search(r"\bint8\b", slot.get("Format/Datatype", ""), re.IGNORECASE))
                 for slot in row.get("Inputs", []))
    return inputs >= 2 and bool(NATIVE_INT8.search(tactic))


def engine_audit(folder):
    manifest = json.loads((folder / "engines.json").read_text(encoding="utf-8"))
    details = {}
    for component, engine in manifest["components"].items():
        inspection = (folder / engine["file"]).with_suffix(".layers.json")
        rows = json.loads(inspection.read_text(encoding="utf-8"))["Layers"]
        native = [row for row in rows if is_int8_matrix(row)]
        requested = engine.get("qdq", {}).get("requested", [])
        matched, unverified = [], []
        for item in requested:
            matches = [row["Name"] for row in native if item["onnx_node"] in row["Name"]
                       or item["tag"] + "_" in json.dumps(row)]
            if matches:
                matched.append(item | {"engine_layers": matches})
            else:
                unverified.append(item)
        details[component] = {
            "layer_types": dict(Counter(row.get("LayerType", "unknown") for row in rows)),
            "fp16_fallback": engine.get("fp16_fallback", False),
            "engine_layer_count": len(rows), "int8_matrix_layer_count": len(native),
            "matched_parameters": sum(item["parameter_count"] for item in matched),
            "requested_parameters": sum(item["parameter_count"] for item in requested),
            "requested_operators": len(requested), "matched_operators": len(matched),
            "verified_nodes": matched, "unverified_nodes": unverified,
            "verified_tactics": sorted({row["TacticName"] for row in native}),
        }
    return {"runtime": manifest["runtime"], "components": details, "build_errors": manifest["errors"]}


def trace_audit(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        kernels = database.execute(
            "SELECT s.value, COUNT(*), SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.demangledName=s.id GROUP BY s.value ORDER BY 3 DESC"
        ).fetchall()
    details = [{"kernel": name, "launches": count, "gpu_ms": ns / 1e6,
                "verified_int8_matrix": bool(NATIVE_INT8.search(name))} for name, count, ns in kernels]
    total = sum(row["gpu_ms"] for row in details)
    int8 = sum(row["gpu_ms"] for row in details if row["verified_int8_matrix"])
    return {"launches": sum(row["launches"] for row in details), "total_kernel_ms": total,
            "verified_int8_matrix_gpu_ms": int8, "verified_int8_matrix_time_fraction": int8 / total,
            "kernels": details}


def benchmark_row(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    rows = saved["measurements"]
    policy = saved["resources"]
    stats = policy.get("tegrastats", [])
    result = {"runtime": saved["backend"].get("runtime", "torch"),
              "denoising_steps": saved["backend"]["denoising_steps"], "chunks": len(rows),
              "inference": saved["inference"], "backend_call": saved["backend_call"],
              "cuda_allocated_bytes": policy["cuda_peak_allocated_bytes"],
              "cuda_reserved_bytes": policy["cuda_peak_reserved_bytes"],
              "board_energy_estimate": policy.get("board_energy_estimate")}
    if stats:
        result.update(peak_ram_mib=max(x["ram_used_mib"] for x in stats if x["ram_used_mib"] is not None),
                      mean_input_w=mean(x["vdd_in_mw"] for x in stats if x["vdd_in_mw"] is not None) / 1000,
                      peak_gpu_temperature_c=max(x["gpu_temperature_c"] for x in stats
                                                 if x["gpu_temperature_c"] is not None))
    if "chunk_drift" in rows[0]:
        result.update(chunk_mae=mean(row["chunk_drift"]["mae"] for row in rows),
                      chunk_rmse=mean(row["chunk_drift"]["rmse"] for row in rows),
                      worst_first_action_mae=max(row["first_action_drift"]["mae"] for row in rows))
        result["validation_gate"] = (result["chunk_mae"] <= FULL_CHUNK_LIMIT
                                     and result["worst_first_action_mae"] <= FIRST_ACTION_LIMIT)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path, nargs="*", default=[])
    parser.add_argument("--traces", type=Path, nargs="*", default=[])
    parser.add_argument("--benchmarks", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"benchmarks": {path.parent.name: benchmark_row(path) for path in args.benchmarks},
              "engines": {folder.name: engine_audit(folder) for folder in args.engines},
              "traces": {path.stem: trace_audit(path) for path in args.traces}}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
