"""Versioned, lossless SmolVLA observation and action transport without ML dependencies."""

from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from http.client import CannotSendRequest, HTTPConnection
import json
from math import isfinite
from random import Random
import struct
import subprocess
from threading import Timer
from time import perf_counter_ns
from typing import Protocol
import zlib

SIZE = 256
CAMERAS = ("observation.images.image", "observation.images.image2")
IMAGE_BYTES = SIZE * SIZE * 3
HORIZON, STATE_DIM, ACTION_DIM, PADDED_ACTION_DIM = 50, 8, 7, 32
NOISE = struct.Struct("<" + "f" * (HORIZON * PADDED_ACTION_DIM))
PREFIX = struct.Struct("!I")
MAX_HEADER = 4096
MAX_REQUEST = PREFIX.size + MAX_HEADER + len(CAMERAS) * IMAGE_BYTES + NOISE.size
MAX_RESPONSE = 16 << 20


def json_bytes(value) -> bytes:
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")


def decompress_payload(compressed: bytes) -> bytes:
    decoder = zlib.decompressobj()
    try:
        payload = decoder.decompress(compressed, MAX_REQUEST + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed observation") from exc
    if len(payload) > MAX_REQUEST or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compressed observation size or framing")
    return payload


def finite_values(values, size: int) -> bool:
    return isinstance(values, (list, tuple)) and len(values) == size and all(
        type(value) in (float, int) and isfinite(value) for value in values
    )


def initial_noise(seed: int, step: int) -> bytes:
    random = Random((seed << 32) | step)
    return NOISE.pack(*(random.gauss(0, 1) for _ in range(HORIZON * PADDED_ACTION_DIM)))


@dataclass(frozen=True)
class Observation:
    step: int
    task: str
    state: tuple[float, ...]
    images: tuple[bytes, bytes]
    noise: bytes

    def __post_init__(self) -> None:
        if type(self.step) is not int or not 0 <= self.step < 2**32:
            raise ValueError("Bad rollout step")
        if not isinstance(self.task, str) or not self.task.strip() or len(self.task.encode()) > 512:
            raise ValueError("Expected a LIBERO instruction within 512 UTF-8 bytes")
        if not finite_values(self.state, STATE_DIM):
            raise ValueError("Expected eight finite Panda state channels")
        if len(self.images) != len(CAMERAS) or any(len(image) != IMAGE_BYTES for image in self.images):
            raise ValueError("Expected two 256 × 256 RGB images")
        if len(self.noise) != NOISE.size or not all(map(isfinite, NOISE.unpack(self.noise))):
            raise ValueError("Invalid FP32 flow noise")

    def encode(self) -> bytes:
        header = json_bytes({"version": 1, "step": self.step, "task": self.task, "state": self.state})
        if len(header) > MAX_HEADER:
            raise ValueError("Observation metadata exceeds the limit")
        return PREFIX.pack(len(header)) + header + b"".join(self.images) + self.noise

    @classmethod
    def decode(cls, payload: bytes):
        if not PREFIX.size <= len(payload) <= MAX_REQUEST:
            raise ValueError("Invalid observation length")
        (size,) = PREFIX.unpack_from(payload)
        start = PREFIX.size + size
        image_end = start + len(CAMERAS) * IMAGE_BYTES
        if not 1 <= size <= MAX_HEADER or len(payload) != image_end + NOISE.size:
            raise ValueError("Invalid lengths for observation fields")
        header = json.loads(payload[PREFIX.size:start])
        if not isinstance(header, dict) or header.keys() != {"version", "step", "task", "state"} or header["version"] != 1:
            raise ValueError("Unsupported observation format")
        if not isinstance(header["state"], list):
            raise ValueError("Invalid Panda state encoding")
        return cls(header["step"], header["task"], tuple(header["state"]),
                   (payload[start:start + IMAGE_BYTES], payload[start + IMAGE_BYTES:image_end]), payload[image_end:])


def validate_prediction(result: dict, observation: Observation) -> None:
    if (result["step"] != observation.step or result["noise_sha256"] != sha256(observation.noise).hexdigest()
            or len(result["actions"]) != HORIZON
            or not all(finite_values(row, ACTION_DIM) for row in result["actions"])):
        raise ValueError("Prediction does not match the requested observation or action layout")


class Backend(Protocol):
    def health(self) -> dict: ...
    def start_episode(self) -> dict: ...
    def predict(self, observation: Observation) -> dict: ...
    def stop_episode(self) -> dict: ...


class BorrowedReader:
    """Give HTTPResponse a closeable view while preserving the SSH stream."""

    def __init__(self, reader):
        self.reader = reader

    def read(self, size=-1):
        return self.reader.read(size)

    def readline(self, size=-1):
        return self.reader.readline(size)

    def close(self):
        pass


class PipeSocket:
    """An OpenSSH -W byte stream for WSL with Windows-managed SSH credentials."""

    def __init__(self, executable: str, target: str, endpoint: str):
        self.process = subprocess.Popen(
            [executable, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
             "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3", "-W", endpoint, "--", target],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

    def makefile(self, mode):
        return BorrowedReader(self.process.stdout)

    def sendall(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        self.process.stdout.close()


class TunnelConnection(HTTPConnection):
    def __init__(self, executable, target, port):
        super().__init__("127.0.0.1", port, timeout=60)
        self.executable, self.target = executable, target

    def connect(self):
        self.sock = PipeSocket(self.executable, self.target, f"{self.host}:{self.port}")


class RemoteBackend:
    def __init__(self, connection: HTTPConnection):
        self.connection = connection

    def close(self):
        self.connection.close()

    def _call(self, method, route, payload=None, encoding=None):
        conn = self.connection
        timer = None
        if isinstance(conn, TunnelConnection):
            if conn.sock is None:
                conn.connect()
            timer = Timer(conn.timeout, conn.sock.process.kill)
            timer.daemon = True
            timer.start()
        start = perf_counter_ns()
        try:
            headers = {
                "Content-Type": "application/octet-stream" if route == "predict" else "application/json"
            }
            if encoding:
                headers["Content-Encoding"] = encoding
            conn.request(method, f"/v1/{route}", body=payload, headers=headers)
            with conn.getresponse() as response:
                size = response.length
                if size is None or not 0 <= size <= MAX_RESPONSE:
                    raise ValueError("Missing or invalid remote response length")
                body = response.read()
                elapsed = (perf_counter_ns() - start) / 1e6
                if response.status != 200:
                    raise RuntimeError(f"Jetson returned HTTP {response.status}: {body[:800]!r}")
        finally:
            if timer is not None:
                timer.cancel()
        return json.loads(body), elapsed, len(body)

    def health(self):
        result, elapsed, _ = self._call("GET", "health")
        return result | {"health_rtt_ms": elapsed}

    def start_episode(self):
        return self._call("POST", "start", b"")[0]

    def predict(self, observation):
        encode_start = perf_counter_ns()
        raw = observation.encode()
        compressed = zlib.compress(raw, level=1)
        payload, encoding = (compressed, "deflate") if len(compressed) < len(raw) else (raw, None)
        encode_ms = (perf_counter_ns() - encode_start) / 1e6
        result, rtt_ms, length = self._call("POST", "predict", payload, encoding)
        validate_prediction(result, observation)
        return result | {"rtt_ms": rtt_ms, "transport_estimate_ms": rtt_ms - result["server_ms"],
                         "encode_ms": encode_ms, "request_bytes": len(payload), "raw_request_bytes": len(raw),
                         "response_bytes": length}

    def stop_episode(self):
        try:
            return self._call("POST", "stop", b"")[0]
        except CannotSendRequest:
            # An interrupt can leave the previous request in flight on this connection.
            previous = self.connection
            self.close()
            if isinstance(previous, TunnelConnection):
                self.connection = TunnelConnection(previous.executable, previous.target, previous.port)
            else:
                self.connection = HTTPConnection(previous.host, previous.port, timeout=previous.timeout)
            return self._call("POST", "stop", b"")[0]
