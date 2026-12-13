"""Private dashboard broker for one trusted outbound WSL runner."""

from base64 import b64decode
from contextlib import closing
from dataclasses import dataclass
import json
from math import isfinite
import re
import sqlite3
from threading import Lock
from time import monotonic
from uuid import uuid4


@dataclass(frozen=True)
class Case:
    suite: str
    label: str
    seed: int
    task_id: int = 0
    init_state: int = 2
    horizon: int = 4
    limit: int = 280
    instruction: str | None = None


# Task IDs follow the stock LIBERO order. Keep the original `object` ID for saved results.
OBJECT_TASKS = (
    ("object", "alphabet soup"),
    ("object-cream-cheese", "cream cheese"),
    ("object-salad-dressing", "salad dressing"),
    ("object-bbq-sauce", "bbq sauce"),
    ("object-ketchup", "ketchup"),
    ("object-tomato-sauce", "tomato sauce"),
    ("object-butter", "butter"),
    ("object-milk", "milk"),
    ("object-chocolate-pudding", "chocolate pudding"),
    ("object-orange-juice", "orange juice"),
)
CASES = {key: Case("libero_object", name.capitalize(), 6501, task_id=task_id,
                   instruction=f"pick up the {name} and place it in the basket")
         for task_id, (key, name) in enumerate(OBJECT_TASKS)}
CASES["spatial"] = Case("libero_spatial", "Spatial · Black bowl onto the plate", 6502)
PROFILES = {"speed": ("trt-selective-graph-expert", 5), "memory": ("torch", 10)}
FRAME_LIMIT = 65_536
REPORT_LIMIT = 96_000
HEARTBEAT = 18
ACTIVE = {"queued", "loading", "running", "resetting", "stopping"}
RESULT_KEYS = {"initial_observation_sha256", "success", "steps", "wall_seconds", "model_ms", "rtt_ms"}


def read_bearer(path):
    token = path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("Expected a randomly generated playground runner token")
    return ("Bearer " + token).encode()


def identity(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{32}", value))


def duration(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 300_000


def normalize_instruction(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Expected a text instruction")
    text = value.strip()
    if not text:
        return None
    if not text.isprintable() or len(text.encode("utf-8")) > 512:
        raise ValueError("Use one printable line of up to 512 UTF-8 bytes")
    return text


def result_valid(result, limit):
    return (isinstance(result, dict) and result.keys() == RESULT_KEYS
            and isinstance(result["initial_observation_sha256"], str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", result["initial_observation_sha256"]))
            and type(result["success"]) is bool and type(result["steps"]) is int and 1 <= result["steps"] <= limit
            and all(duration(result[key]) for key in ("wall_seconds", "model_ms", "rtt_ms")))


class Conflict(Exception):
    pass


class Playground:
    def __init__(self, database):
        self.lock = Lock()
        self.database = database
        self.worker = self.job = self.frame = None
        self.last_seen = float("-inf")
        self.frame_revision = 0
        self.results = {key: {} for key in CASES}
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS playground_results (task TEXT, profile TEXT, payload TEXT, "
                               "PRIMARY KEY (task, profile))")
            for task, profile, payload in connection.execute("SELECT * FROM playground_results"):
                if task in CASES and profile in PROFILES and result_valid(json.loads(payload), CASES[task].limit):
                    self.results[task][profile] = json.loads(payload)

    def _active(self):
        return self.job is not None and self.job["state"] in ACTIVE

    def busy(self):
        with self.lock:
            return self._active()

    def view(self):
        with self.lock:
            return {"connected": monotonic() - self.last_seen <= HEARTBEAT,
                    "job": self.job.copy() if self.job else None,
                    "frame_revision": self.frame_revision if self.frame is not None else None,
                    "tasks": {key: {"label": case.label, "suite": case.suite, "task_id": case.task_id,
                                   "instruction": case.instruction, "seed": case.seed, "init_state": case.init_state,
                                   "horizon": case.horizon, "limit": case.limit} for key, case in CASES.items()},
                    "results": {key: rows.copy() for key, rows in self.results.items()}}

    def preview(self):
        with self.lock:
            return self.frame

    def command(self, body):
        if not isinstance(body, dict):
            raise ValueError("Expected a simulation command")
        operation = body.get("command")
        with self.lock:
            if operation == "stop" and body.keys() == {"command"}:
                if not self._active():
                    raise Conflict("There is no active simulation")
                self.job["state"] = "stopping"
                return
            task, profile = body.get("task"), body.get("profile")
            fields = {"command", "task", "profile"}
            allowed = (fields, fields | {"instruction"}) if operation == "start" else (fields,)
            if (operation not in ("start", "reset") or body.keys() not in allowed
                    or not isinstance(task, str) or task not in CASES
                    or not isinstance(profile, str) or profile not in PROFILES):
                raise ValueError("Invalid task, profile, or simulation command")
            if self._active():
                raise Conflict("Stop the current simulation before changing the scene")
            if monotonic() - self.last_seen > HEARTBEAT:
                raise Conflict("The WSL simulator is offline")
            instruction = normalize_instruction(body.get("instruction"))
            self.frame = None
            self.job = {"id": uuid4().hex, "command": operation, "task": task, "profile": profile,
                        "state": "queued", "step": 0, "model_ms": None, "rtt_ms": None, "result": None,
                        "instruction": instruction}

    def _save(self, result):
        task, profile = self.job["task"], self.job["profile"]
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("INSERT OR REPLACE INTO playground_results VALUES (?, ?, ?)", (task, profile, json.dumps(result)))
        self.results[task][profile] = result

    def exchange(self, body):
        if not isinstance(body, dict) or body.keys() != {"worker", "report"} or not identity(body["worker"]):
            raise ValueError("Invalid simulator heartbeat")
        worker, report = body["worker"], body["report"]
        if report is not None and (not isinstance(report, dict) or report.keys() !=
                                   {"id", "state", "step", "model_ms", "rtt_ms", "frame", "result"}):
            raise ValueError("Invalid simulator report")
        with self.lock:
            now = monotonic()
            if self.worker not in (None, worker):
                if now - self.last_seen <= HEARTBEAT:
                    raise Conflict("Another WSL simulator owns the controller")
                if self._active():
                    self.job["state"] = "failed"
            self.worker, self.last_seen = worker, now
            if report is not None and self._active() and report["id"] == self.job["id"]:
                self._update(report)
            if self._active():
                job = {key: self.job[key] for key in ("id", "command", "task", "profile")}
                if self.job["instruction"] is not None:
                    job["instruction"] = self.job["instruction"]
                return job | {"stop": self.job["state"] == "stopping"}
            return None

    def _update(self, report):
        state = report["state"]
        reset = self.job["command"] == "reset"
        allowed = {"resetting", "ready", "stopped", "failed"} if reset else {
            "loading", "running", "completed", "stopped", "failed", "instruction_too_long"}
        limit = CASES[self.job["task"]].limit
        if (not isinstance(state, str) or state not in allowed or type(report["step"]) is not int
                or not self.job["step"] <= report["step"] <= limit
                or not all(report[key] is None or duration(report[key]) for key in ("model_ms", "rtt_ms"))):
            raise ValueError("Invalid simulator progress")
        result = report["result"]
        if state == "completed":
            if not result_valid(result, limit) or result["steps"] != report["step"]:
                raise ValueError("Invalid simulator outcome")
        elif result is not None:
            raise ValueError("Only a completed run can publish a comparison result")
        frame = report["frame"]
        if frame is not None:
            if not isinstance(frame, str):
                raise ValueError("Invalid simulator frame")
            frame = b64decode(frame, validate=True)
            if not 4 <= len(frame) <= FRAME_LIMIT or not (frame.startswith(b"\xff\xd8") and frame.endswith(b"\xff\xd9")):
                raise ValueError("Expected a bounded JPEG frame")
        if state == "completed":
            if self.job["instruction"] is None:
                self._save(result)
            self.job["result"] = result
        if frame is not None:
            self.frame = frame
            self.frame_revision += 1
        self.job.update({key: report[key] for key in ("step", "model_ms", "rtt_ms")})
        if self.job["state"] != "stopping" or state not in ACTIVE:
            self.job["state"] = state
