"""Attribute Nsight CUDA kernel activity to the surrounding NVTX launch ranges."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def summarize(path: Path) -> dict:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        ranges = defaultdict(list)
        for start, end, thread, text, label in db.execute(
            "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"
        ):
            name = text or names.get(label, "")
            if name.startswith(("gemm/", "dequant_forward/", "dequant_weight_attribute/")):
                ranges[thread].append((start, end, name))
        starts = {thread: [start for start, _, _ in values] for thread, values in ranges.items()}
        launches = {}
        for start, thread, correlation in db.execute("SELECT start,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            if thread in ranges:
                idx = bisect_right(starts[thread], start) - 1
                if idx >= 0 and start < ranges[thread][idx][1]:
                    launches[correlation] = ranges[thread][idx][2]
        rows = defaultdict(lambda: {"kernels": 0, "gpu_ms": 0.0})
        matrix_rows = defaultdict(lambda: {"kernels": 0, "gpu_ms": 0.0})
        kernel_names = defaultdict(lambda: {"count": 0, "gpu_ms": 0.0})
        for start, end, correlation, identifier in db.execute(
            "SELECT start,end,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            label = launches.get(correlation, "other")
            ms = (end - start) / 1e6
            name = names.get(identifier, str(identifier))
            rows[label]["kernels"] += 1
            rows[label]["gpu_ms"] += ms
            if any(token in name.lower() for token in ("gemm", "gemv", "matmul")):
                matrix_rows[label]["kernels"] += 1
                matrix_rows[label]["gpu_ms"] += ms
            kernel_names[name]["count"] += 1
            kernel_names[name]["gpu_ms"] += ms
        copies = {str(kind): {"operations": count, "bytes": size, "gpu_ms": us / 1e6}
                  for kind, count, size, us in db.execute(
                      "SELECT copyKind,COUNT(*),SUM(bytes),SUM(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"
                  )}
        return {
            "kernels_by_launch_range": dict(rows), "matrix_kernels_by_launch_range": dict(matrix_rows),
            "explicit_gpu_copies_by_kind": copies,
            "most_expensive_kernels": sorted(kernel_names.items(), key=lambda item: item[1]["gpu_ms"], reverse=True)[:150],
            "total_cuda_kernels": sum(row["kernels"] for row in rows.values()),
            "total_gpu_kernel_ms": sum(row["gpu_ms"] for row in rows.values()),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.trace.is_file():
        parser.error("Nsight SQLite export does not exist")
    args.output.write_text(json.dumps(summarize(args.trace), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
