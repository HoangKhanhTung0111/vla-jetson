"""Measure CUDA launches, API time and stream gaps per Phase 4 microbenchmark range."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def analyze(path: Path) -> dict:
    ranges = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        query = """
            SELECT r.correlationId, n.text, s.value, r.end-r.start
            FROM NVTX_EVENTS n
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
              ON n.globalTid = r.globalTid AND r.start >= n.start AND r.start < n.end
            JOIN StringIds s ON r.nameId = s.id
            WHERE n.text LIKE 'gemm/%'
        """
        engine = {}
        api = defaultdict(list)
        for correlation, label, name, duration in db.execute(query):
            engine[correlation] = label
            if "launchkernel" in name.lower():
                api[label].append(duration)
        for correlation, start, end in db.execute(
            "SELECT correlationId,start,end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ):
            if correlation in engine:
                ranges.setdefault(engine[correlation], []).append((start, end))
    result = {}
    for label, kernels in ranges.items():
        busy = sum(end - start for start, end in kernels)
        span = kernels[-1][1] - kernels[0][0]
        result[label] = {"gpu_kernels": len(kernels), "gpu_busy_us": busy / 1_000,
                         "gpu_span_us": span / 1_000, "gpu_stream_gaps_us": (span - busy) / 1_000,
                         "host_launch_api_calls": len(api[label]), "host_launch_api_us": sum(api[label]) / 1_000}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.trace), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
