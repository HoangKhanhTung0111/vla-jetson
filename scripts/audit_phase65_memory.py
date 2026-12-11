"""Replay CUDA allocation lifetimes from a full-process Nsight SQLite export."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from vla_jetson.phase65_memory import RANGE_PREFIX, STAGES


MEMORY_KINDS = {"device", "array", "managed", "device static", "managed static"}


def replay(events, windows):
    """Count live allocation bytes by address and carry them across stage boundaries."""
    live = {}
    cursor = total = ignored_frees = 0
    peaks = {}

    def apply(event):
        nonlocal total, ignored_frees
        _, device, address, amount, operation = event
        key = device, address
        if operation == "allocation":
            if key in live or amount <= 0 or not address:
                raise ValueError("Invalid or duplicate CUDA allocation record")
            live[key] = amount
            total += amount
        else:
            previous = live.pop(key, None)
            if previous is None:
                ignored_frees += 1
            else:
                total -= previous

    end_previous = 0
    for name, (start, end) in windows.items():
        if end <= start or start < end_previous:
            raise ValueError(f"Overlapping or invalid memory stages at {name}")
        while cursor < len(events) and events[cursor][0] < start:
            apply(events[cursor])
            cursor += 1
        peak = initial = total
        while cursor < len(events) and events[cursor][0] < end:
            apply(events[cursor])
            peak = max(peak, total)
            cursor += 1
        peaks[name] = {"initial_active_bytes": initial, "peak_active_bytes": peak, "final_active_bytes": total}
        end_previous = end
    return {"stages": peaks, "unmatched_frees_before_steady_state_end": ignored_frees,
            "replayed_events_through_steady_state": cursor}


def audit(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        names = dict(db.execute("SELECT id, value FROM StringIds"))
        windows = {}
        threads = set()
        for start, end, thread, text, identifier in db.execute(
                "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"):
            name = text or names.get(identifier, "")
            if not name.startswith(RANGE_PREFIX):
                continue
            label = name.removeprefix(RANGE_PREFIX)
            if label in windows:
                raise ValueError("Expected a single measured process with unique stage ranges")
            windows[label] = start, end
            threads.add(thread)
        if tuple(windows) != STAGES or len(threads) != 1:
            raise ValueError("Missing or inconsistent phase 6.5 NVTX ranges")
        operations = {number: label.casefold() for number, label in
                      db.execute("SELECT id,label FROM ENUM_CUDA_DEV_MEM_EVENT_OPER")}
        kinds = {number: label.casefold() for number, label in db.execute("SELECT id,label FROM ENUM_CUDA_MEM_KIND")}
        present = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUDA_GPU_MEMORY_USAGE_EVENTS" not in present:
            raise ValueError("Nsight exported no CUDA memory allocation events")
        columns = {row[1] for row in db.execute("PRAGMA table_info(CUDA_GPU_MEMORY_USAGE_EVENTS)")}
        pool_column = "localMemoryPoolAddress" if "localMemoryPoolAddress" in columns else "NULL"
        records = db.execute(f"SELECT start,globalPid,deviceId,address,bytes,memKind,memoryOperationType,{pool_column} "
                             "FROM CUDA_GPU_MEMORY_USAGE_EVENTS ORDER BY start,rowid")
        events = []
        seen_kinds = set()
        processes = set()
        pool_events = 0
        for start, pid, device, address, amount, kind, op, pool in records:
            kind = kinds[kind]
            if kind not in MEMORY_KINDS:
                continue
            op = operations[op]
            if op not in {"allocation", "deallocation"}:
                raise ValueError(f"Unknown CUDA memory operation {op}")
            processes.add(pid)
            seen_kinds.add(kind)
            pool_events += bool(pool)
            events.append((start, device, address, amount, op))
        if len(processes) != 1 or not events:
            raise ValueError("Expected CUDA allocations for exactly one benchmark process")
    result = replay(events, windows)
    if result["unmatched_frees_before_steady_state_end"] or not result["stages"]["steady_state"]["peak_active_bytes"]:
        raise ValueError("CUDA allocation trace is incomplete")
    return result | {"included_memory_kinds": sorted(seen_kinds), "pool_event_count": pool_events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.trace), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
