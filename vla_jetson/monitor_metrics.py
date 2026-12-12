"""Jetson hardware sampling and a small parser for Triton's Prometheus endpoint."""

from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import re
import subprocess
from threading import Thread
from time import monotonic

from .gpu import _check_result
from .tegrastats import parse


def hardware(line):
    data = parse(line)
    cpu = re.search(r"\bCPU \[([^\]]+)\]", line)
    cores = [float(value) for value in re.findall(r"(\d+)%", cpu[1])] if cpu else []
    gpu = re.search(r"\bGR3D_FREQ (\d+)%(?:@(\[[\d, ]+\]|\d+))?", line)
    clocks = [int(freq) for freq in re.findall(r"\d+", gpu[2])] if gpu and gpu[2] else []
    return data | {"cpu_pct": sum(cores) / len(cores) if cores else None, "cpu_online": len(cores) or None,
                   "gpu_pct": int(gpu[1]) if gpu else None, "gpu_mhz": max(clocks, default=None),
                   "gpu_clocks_mhz": clocks}


def board_available(path=Path("/proc/meminfo")):
    match = re.search(r"^MemAvailable:\s+(\d+) kB", path.read_text(), re.M)
    return int(match[1]) * 1024 if match else None


def power_mode():
    output = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=2)
    label = re.search(r"^NV Power Mode:\s*(.+)$", output, re.M)
    return label[1].strip() if label else None


def clock_mhz(paths):
    for path in paths:
        try:
            return round(int(path.read_text().strip()) / 1e6, 1)
        except (OSError, ValueError):
            continue
    return None


class TegraMonitor:
    """Keep only the latest line, even when no client is viewing the dashboard."""

    def __init__(self):
        self.process = self.reader = self.latest = None
        self.retry_at = 0

    def sample(self):
        now = monotonic()
        if (self.process is None or self.process.poll() is not None) and now >= self.retry_at:
            self.close()
            self.retry_at = now + 10
            self.process = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
            self.reader = Thread(target=self._read, args=(self.process.stdout,), daemon=True)
            self.reader.start()
        if self.latest is not None and now - self.latest[0] <= 4:
            return hardware(self.latest[1])
        return hardware("")

    def _read(self, stream):
        for line in stream:
            self.latest = (monotonic(), line)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.reader.join()
            self.process.stdout.close()
            self.process = self.reader = self.latest = None


@contextmanager
def cuda_reader():
    """Read CUDA free/total from a context owned by the collector thread."""
    driver = ct.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ct.c_uint]
    driver.cuDeviceGet.argtypes = [ct.POINTER(ct.c_int), ct.c_int]
    driver.cuDevicePrimaryCtxRetain.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int]
    driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
    driver.cuMemGetInfo_v2.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    driver.cuDevicePrimaryCtxRelease_v2.argtypes = [ct.c_int]
    device, context = ct.c_int(), ct.c_void_p()
    _check_result("cuInit", driver.cuInit(0))
    _check_result("cuDeviceGet", driver.cuDeviceGet(ct.byref(device), 0))
    _check_result("cuDevicePrimaryCtxRetain", driver.cuDevicePrimaryCtxRetain(ct.byref(context), device))

    def read():
        free, total = ct.c_size_t(), ct.c_size_t()
        _check_result("cuMemGetInfo", driver.cuMemGetInfo_v2(ct.byref(free), ct.byref(total)))
        return {"cuda_free_bytes": free.value, "cuda_total_bytes": total.value}

    try:
        _check_result("cuCtxSetCurrent", driver.cuCtxSetCurrent(context))
        yield read
    finally:
        driver.cuCtxSetCurrent(None)
        driver.cuDevicePrimaryCtxRelease_v2(device)


TRITON_FIELDS = {"nv_inference_request_success": "success", "nv_inference_request_failure": "failure",
                 "nv_inference_pending_request_count": "pending",
                 "nv_inference_queue_duration_us": "queue_us"}


def triton_metrics(body):
    result = dict.fromkeys(TRITON_FIELDS.values())
    for line in body.splitlines():
        row = re.fullmatch(r'(nv_inference_\w+)\{([^}]*)\}\s+([0-9.eE+\-]+)', line)
        if row and row[1] in TRITON_FIELDS and re.search(r'\bmodel="smolvla_(speed|memory)"', row[2]):
            key = TRITON_FIELDS[row[1]]
            result[key] = (result[key] or 0) + float(row[3])
    return result
