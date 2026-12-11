"""Capture board RAM and stage boundaries independently from timed inference."""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

from .tegrastats import Sampler


STAGES = ("idle", "checkpoint_load", "engine_load", "warmup", "steady_state")
RANGE_PREFIX = "PHASE65_MEMORY/"


def process_memory():
    """Read process RSS and virtual memory for diagnostic attribution."""
    values = {}
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "VmHWM", "VmSize"}:
            values[key] = int(value.split()[0]) * 1024
    return values


class MemoryStages:
    def __init__(self, torch):
        self.torch = torch
        self.sampler = Sampler(50)
        self.stages = []

    def __enter__(self):
        self.sampler.__enter__()
        self.start = perf_counter_ns()
        return self

    def __exit__(self, *exception):
        self.sampler.__exit__(*exception)

    @contextmanager
    def stage(self, name):
        if name != STAGES[len(self.stages)]:
            raise ValueError(f"Unexpected memory stage {name}")
        torch = self.torch
        started = perf_counter_ns()
        with torch.cuda.nvtx.range(RANGE_PREFIX + name):
            yield
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        ended = perf_counter_ns()
        snapshot = {"process_bytes": process_memory()}
        if torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            snapshot |= {"torch_allocated_bytes": torch.cuda.memory_allocated(),
                         "torch_reserved_bytes": torch.cuda.memory_reserved(),
                         "cuda_driver_free_bytes": free, "cuda_driver_total_bytes": total}
        self.stages.append((name, started, ended, snapshot))

    def report(self):
        ranges = {}
        for name, started, ended, snapshot in self.stages:
            samples = self.sampler.window(started, ended)
            ram = [sample["ram_used_mib"] for sample in samples if sample["ram_used_mib"] is not None]
            ranges[name] = {"elapsed_ms": (ended - started) / 1e6,
                            "starts_at_ms": (started - self.start) / 1e6, "samples": samples,
                            "sampled_peak_board_ram_mib": max(ram, default=None), "end_snapshot": snapshot}
        return {"tegrastats_interval_ms": 50, "stages": ranges}
