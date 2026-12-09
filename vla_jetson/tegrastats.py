"""Sample Jetson system-wide RAM, input power and GPU temperature."""

import re
import subprocess
from threading import Thread
from time import perf_counter_ns


def parse(line: str) -> dict:
    ram = re.search(r"\bRAM (\d+)/(\d+)MB", line)
    power = re.search(r"\bVDD_IN\s+(\d+)mW(?:/\d+mW)?", line)
    temperature = re.search(r"\bgpu@(-?\d+(?:\.\d+)?)C", line, flags=re.I)
    return {
        "ram_used_mib": int(ram[1]) if ram else None,
        "ram_total_mib": int(ram[2]) if ram else None,
        "vdd_in_mw": int(power[1]) if power else None,
        "gpu_temperature_c": float(temperature[1]) if temperature else None,
    }


class Sampler:
    """Own one foreground tegrastats subprocess and retain timestamped lines."""

    def __init__(self, interval_ms: int):
        self.interval_ms = interval_ms
        self.samples: list[tuple[int, str]] = []

    def __enter__(self):
        self.process = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        return self

    def _read(self) -> None:
        for line in self.process.stdout:
            self.samples.append((perf_counter_ns(), line.strip()))

    def __exit__(self, *exception_info) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join()
        self.process.stdout.close()

    def window(self, start: int, end: int) -> list[dict]:
        return [
            {"elapsed_ms": (stamp - start) / 1_000_000, **parse(line), "raw": line}
            for stamp, line in self.samples if start <= stamp <= end
        ]
