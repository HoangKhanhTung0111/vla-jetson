"""Run allowlisted LIBERO jobs in WSL using an outbound, authenticated dashboard poll."""

import argparse
from base64 import b64encode
from contextlib import suppress
import fcntl
from functools import lru_cache
from http.client import HTTPConnection, HTTPException
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from .libero_wire import json_bytes
from .playground import CASES, FRAME_LIMIT, PROFILES, identity, normalize_instruction, read_bearer

LOG = logging.getLogger(__name__)


def reset_scene(case, directory):
    from .libero_rollout import adapt_observation, make_env, video_frame
    from .playground_preview import Preview

    with (Path(os.environ["LIBERO_CONFIG_PATH"]) / ".rollout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        env, _ = make_env(case.suite, case.task_id, case.init_state)
        try:
            raw, _ = env.reset(seed=case.seed)
            obs = adapt_observation(raw, env.task_description, case.seed, 0)
            Preview(directory / "preview.jpg").capture(video_frame(obs), force=True)
        finally:
            env.close()


def valid_job(job):
    fields = {"id", "command", "task", "profile", "stop"}
    return (isinstance(job, dict) and job.keys() in (fields, fields | {"instruction"})
            and identity(job["id"]) and job["command"] in ("start", "reset")
            and isinstance(job["task"], str) and job["task"] in CASES
            and isinstance(job["profile"], str) and job["profile"] in PROFILES and type(job["stop"]) is bool
            and ("instruction" not in job or (job["command"] == "start" and normalize_instruction(job["instruction"]) is not None)))


@lru_cache(maxsize=1)
def instruction_tokenizer(assets):
    from tokenizers import Tokenizer

    processor = json.loads((assets / "model/policy_preprocessor.json").read_text(encoding="utf-8"))
    config = next(step["config"] for step in processor["steps"] if step["registry_name"] == "tokenizer_processor")
    tokenizer = Tokenizer.from_file(str(assets / "backbone/tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, config["max_length"]


class Run:
    def __init__(self, job, args):
        self.job, self.args = job, args
        self.path = args.output / job["id"]
        self.path.mkdir()
        self.case = CASES[job["task"]]
        self.instruction = job.get("instruction")
        self.scene = job["command"] == "reset"
        self.output = self.path if self.scene else self.path / "episode"
        self.stop_file = self.path / "stop"
        self.process = self.result = None
        self.sent_frame = self.frame_stamp = None
        self.step, self.offset = 0, 0
        self.model_ms = self.rtt_ms = None
        self.state = "loading" if not self.scene else "resetting"
        if job["stop"]:
            self.stop()
            self.state = "stopped"
        elif self.scene:
            self.process = self._spawn("vla_jetson.playground_runner", "--reset-case", job["task"], "--output", self.path)
        else:
            if self.instruction is not None:
                try:
                    tokenizer, limit = instruction_tokenizer(args.assets)
                    if len(tokenizer.encode(self.instruction + "\n").ids) > limit:
                        self.state = "instruction_too_long"
                except (OSError, ValueError, ImportError, StopIteration, KeyError):
                    LOG.exception("Could not validate the local SmolVLA tokenizer")
                    self.state = "failed"
            if not self.terminal:
                self.process = self._spawn("vla_jetson.edge_client", "--port", args.gateway_port, job["profile"])
        LOG.info("%s %s using %s", job["command"], job["task"], job["profile"])

    @property
    def terminal(self):
        return self.state in ("ready", "completed", "stopped", "failed", "instruction_too_long")

    def _spawn(self, module, *args):
        with (self.path / "runner.log").open("ab") as log:
            return subprocess.Popen([sys.executable, "-u", "-m", module, *map(str, args)], stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def stop(self):
        self.stop_file.touch()

    def _start_episode(self):
        runtime, denoise = PROFILES[self.job["profile"]]
        instruction_arg = [f"--instruction={self.instruction}"] if self.instruction is not None else []
        self.process = self._spawn("vla_jetson.libero_rollout", "--mode", "grpc", "--port", self.args.gateway_port,
                                   "--suite", self.case.suite, "--task-id", self.case.task_id, "--init-state", self.case.init_state,
                                   "--seed", self.case.seed, "--execute-actions", self.case.horizon, "--max-steps", self.case.limit,
                                   "--expect-runtime", runtime, "--expect-denoising-steps", denoise, "--expect-power-mode", 0,
                                   "--preview", "--stop-file", self.stop_file, "--output", self.output, *instruction_arg)
        self.state = "running"

    def _read_steps(self):
        path = self.output / "steps.jsonl"
        if not path.exists():
            return
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                step = json.loads(line)
                self.offset = stream.tell()
                self.step = step["step"] + 1
                if "inference_ms" in step:
                    self.model_ms, self.rtt_ms = step["inference_ms"], step["rtt_ms"]

    def _complete_episode(self):
        receipt = self.output / "episode.json"
        if not receipt.is_file():
            self.state = "stopped" if self.stop_file.exists() else "failed"
            return
        episode = json.loads(receipt.read_text(encoding="utf-8"))
        if episode["stop_reason"] == "stopped":
            self.state = "stopped"
            return
        self.step = episode["steps"]
        self.result = {key: episode[key] for key in ("initial_observation_sha256", "success", "steps", "wall_seconds")} | {
            "model_ms": episode["latencies"]["inference_ms"]["mean_ms"],
            "rtt_ms": episode["latencies"]["rtt_ms"]["mean_ms"]}
        self.state = "completed"

    def advance(self):
        if self.terminal:
            return
        if self.state == "running":
            self._read_steps()
        code = self.process.poll()
        if code is None:
            return
        if code:
            LOG.error("%s ended with exit status %s", self.state, code)
            self.state = "failed"
        elif self.state == "loading" and not self.stop_file.exists():
            self._start_episode()
        elif self.state == "running":
            self._read_steps()
            self._complete_episode()
        elif self.stop_file.exists():
            self.state = "stopped"
        else:
            self.state = "ready"

    def report(self):
        frame = None
        path = self.output / "preview.jpg"
        if path.exists():
            self.frame_stamp = path.stat().st_mtime_ns
            if self.frame_stamp != self.sent_frame:
                with path.open("rb") as handler:
                    jpeg = handler.read(FRAME_LIMIT + 1)
                if len(jpeg) <= FRAME_LIMIT:
                    frame = b64encode(jpeg).decode()
        return {"id": self.job["id"], "state": self.state, "step": self.step, "model_ms": self.model_ms,
                "rtt_ms": self.rtt_ms, "frame": frame, "result": self.result}


def serve(args):
    args.output.mkdir(parents=True, exist_ok=True)
    worker = uuid4().hex
    conn = HTTPConnection("127.0.0.1", args.dashboard_port, timeout=4)
    headers = {"Authorization": read_bearer(args.token_file).decode(), "Content-Type": "application/json"}
    last_seen = monotonic()
    online = False
    run = None
    try:
        while True:
            if run:
                run.advance()
            try:
                payload = {"worker": worker, "report": run.report() if run else None}
                conn.request("POST", "/api/playground/runner", json_bytes(payload), headers)
                reply = conn.getresponse()
                message = reply.read(4096)
                if reply.status != 200:
                    raise OSError(f"Dashboard returned HTTP {reply.status}")
                job = json.loads(message)["job"]
            except (OSError, HTTPException) as error:
                conn.close()
                if online:
                    LOG.warning("Controller transport interrupted: %s", error)
                online = False
                if run and not run.terminal and monotonic() - last_seen > 24:
                    run.stop()
                sleep(.5)
                continue
            if not online:
                LOG.info("Private dashboard connected")
            online, last_seen = True, monotonic()
            if run:
                run.sent_frame = run.frame_stamp
                if job is None or job["id"] != run.job["id"]:
                    if run.terminal:
                        run = None
                    else:
                        run.stop()
                elif job["stop"]:
                    run.stop()
            if not run and job is not None:
                if not valid_job(job):
                    raise ValueError("Invalid job from dashboard")
                run = Run(job, args)
            sleep(.20 if run else .6)
    finally:
        conn.close()
        if run and not run.terminal:
            run.stop()
            if run.process:
                with suppress(subprocess.TimeoutExpired):
                    run.process.wait(timeout=55)


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--dashboard-port", type=int, default=18750)
    parser.add_argument("--gateway-port", type=int, default=18746)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--reset-case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reset_case:
        reset_scene(CASES[args.reset_case], args.output)
        return
    if not args.token_file or not os.environ.get("LIBERO_CONFIG_PATH"):
        parser.error("Set LIBERO_CONFIG_PATH and provide --token-file")
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        serve(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
