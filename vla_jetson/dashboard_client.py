"""Forward bounded simulator telemetry outside the rollout's inference loop."""

from collections import deque
from http.client import HTTPConnection, HTTPException
import logging
from threading import Event, Lock, Thread
from uuid import uuid4

from .dashboard import authorization
from .libero_wire import json_bytes

LOG = logging.getLogger(__name__)


class RolloutPublisher:
    def __init__(self, port, token_file, task, limit):
        self.connection = HTTPConnection("127.0.0.1", port, timeout=2)
        self.headers = {"Authorization": authorization(token_file).decode(), "X-Edge-Request": "1",
                        "Content-Type": "application/json"}
        self.run = uuid4().hex
        self.progress = {"task": task[:160], "step": 0, "limit": limit, "status": "running"}
        self.pending = deque(maxlen=128)
        self.lock, self.done = Lock(), Event()
        self.thread = Thread(target=self._publish, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def note(self, step, prediction):
        with self.lock:
            self.progress["step"] = step
            if "rtt_ms" in prediction and "edge_service_ms" in prediction:
                self.pending.append([prediction["rtt_ms"], prediction["edge_service_ms"]])

    def finish(self, success):
        with self.lock:
            self.progress["status"] = "success" if success else "ended"

    def _send(self):
        with self.lock:
            batch = list(self.pending)
            self.pending.clear()
            payload = {"run": self.run, "progress": self.progress.copy(), "timings": batch}
        self.connection.request("POST", "/api/rollout", json_bytes(payload), self.headers)
        response = self.connection.getresponse()
        response.read(1024)
        if response.status != 202:
            raise OSError(f"Dashboard responded HTTP {response.status}")

    def _publish(self):
        healthy = True
        try:
            while True:
                final = self.done.is_set()
                try:
                    self._send()
                    healthy = True
                except (OSError, HTTPException) as error:
                    self.connection.close()
                    if healthy:
                        LOG.warning("Dashboard update failed: %s", error)
                    healthy = False
                    if final:
                        try:
                            self._send()
                        except (OSError, HTTPException):
                            pass
                if final:
                    break
                self.done.wait(1)
        finally:
            self.connection.close()

    def __exit__(self, *_):
        with self.lock:
            if self.progress["status"] == "running":
                self.progress["status"] = "interrupted"
        self.done.set()
        self.thread.join(timeout=5)
