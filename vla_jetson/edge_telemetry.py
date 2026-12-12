"""Bounded request telemetry for the optional dashboard."""

from collections import deque
from math import fsum
from threading import Lock
from time import monotonic

from .benchmark_metrics import percentile

WINDOW = 60.0


def distribution(values):
    if not values:
        return None
    return {"count": len(values), "mean": fsum(values) / len(values),
            **{name: percentile(values, q) for name, q in (("p50", .50), ("p95", .95), ("p99", .99))}}


class GatewayTelemetry:
    def __init__(self):
        self.lock = Lock()
        self.recent = deque(maxlen=1024)
        self.started = monotonic()
        self.attempts = self.failures = 0
        self.operation = None
        self.last_switch = None

    def prediction(self, profile, reply):
        with self.lock:
            self.attempts += 1
            self.failures += reply is None
            times = (reply.inference_ms, reply.service_ms) if reply is not None else None
            self.recent.append((monotonic(), profile, times))

    def switching(self, target):
        with self.lock:
            self.operation = target

    def switched(self, result=None):
        with self.lock:
            if result is not None:
                self.last_switch = result
            self.operation = None

    def snapshot(self, profile):
        now = monotonic()
        with self.lock:
            records = self.recent.copy()
            attempts, failures = self.attempts, self.failures
            operation, last_switch = self.operation, self.last_switch
        recent = [(model, times) for stamp, model, times in records if now - stamp <= WINDOW]
        successful = [times for model, times in recent if times is not None and model == profile]
        age = min(WINDOW, now - self.started)
        return {"request_count": attempts, "request_errors": failures,
                "error_rate_pct": 100 * sum(times is None for _, times in recent) / len(recent) if recent else None,
                "chunks_per_second": len(successful) / age if age else None,
                "model_latency_ms": distribution([pair[0] for pair in successful]),
                "gateway_latency_ms": distribution([pair[1] for pair in successful]),
                "sample_cap": records.maxlen, "window_seconds": WINDOW,
                "switch_target": operation, "last_switch": last_switch}
