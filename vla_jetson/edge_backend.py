"""Load the same versioned LIBERO policy through Triton or a local Python worker."""

import gc
import json
from hashlib import sha256
import logging
import multiprocessing
import os
from http.client import HTTPConnection
from pathlib import Path
import site
import sys
from time import monotonic, sleep

from . import edge_pb2 as pb
from .libero_wire import ACTION_DIM, HORIZON, Observation, json_bytes, validate_prediction

MODELS = {"speed": "smolvla_speed", "memory": "smolvla_memory"}
MODEL_VERSION = "1"
HEALTH, START, PREDICT, STOP = range(4)
RESPONSE_LIMIT = 16 << 20


def observation_from_proto(request):
    return Observation(request.step, request.instruction, tuple(request.state),
                       (request.agent_rgb, request.wrist_rgb), request.initial_noise)


def observation_proto(observation, episode_id="", sequence=0):
    return pb.ObservationRequest(step=observation.step, instruction=observation.task,
                                 state=observation.state, agent_rgb=observation.images[0],
                                 wrist_rgb=observation.images[1], initial_noise=observation.noise,
                                 episode_id=episode_id, request_sequence=sequence)


def prediction_proto(result):
    return pb.ActionChunk(step=result["step"], noise_sha256=result["noise_sha256"],
                          actions=[value for row in result["actions"] for value in row],
                          inference_ms=result["inference_ms"], prepare_ms=result["prepare_ms"],
                          post_ms=result["post_ms"], policy_ms=result["server_ms"])


def prediction_dict(reply, observation):
    if len(reply.actions) != HORIZON * ACTION_DIM:
        raise ValueError("Unexpected action count")
    result = {"step": reply.step, "noise_sha256": reply.noise_sha256,
              "actions": [list(reply.actions[i:i + ACTION_DIM])
                          for i in range(0, len(reply.actions), ACTION_DIM)],
              "inference_ms": reply.inference_ms, "prepare_ms": reply.prepare_ms,
              "post_ms": reply.post_ms, "server_ms": reply.policy_ms,
              "edge_service_ms": reply.service_ms}
    validate_prediction(result, observation)
    return result


def load_policy(profile, assets, engines):
    from .libero_policy import FP16Policy

    if profile not in MODELS:
        raise ValueError("Unknown model profile")
    speed = profile == "speed"
    if speed and engines is None:
        raise ValueError("The speed profile requires the registered TensorRT manifest")
    if speed:
        manifest_bytes = engines.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest["runtime"] != "trt-selective" or set(manifest["components"]) != {"vision", "prefix", "expert"}:
            raise ValueError("The speed profile requires the selective W8A8 plans for vision, prefix and expert")
    policy = FP16Policy(assets, tegrastats=True, denoising_steps=5 if speed else 10)
    if speed:
        from .libero_trt import install

        install(policy, engines, graph_expert=True)
        policy.metadata["engine_manifest_sha256"] = sha256(manifest_bytes).hexdigest()
        policy.metadata["engine_sha256"] = {name: entry["engine_sha256"]
                                            for name, entry in manifest["components"].items()}
    return policy


def dispatch(policy, operation, payload):
    if operation == PREDICT:
        request = pb.ObservationRequest.FromString(payload)
        return prediction_proto(policy.predict(observation_from_proto(request))).SerializeToString()
    if payload:
        raise ValueError("Unexpected payload for management operation")
    return json_bytes({HEALTH: policy.health, START: policy.start_episode,
                       STOP: policy.stop_episode}[operation]())


def _worker(pipe, profile, assets, engines):
    policy = None
    try:
        policy = load_policy(profile, assets, engines)
        pipe.send((True, dispatch(policy, HEALTH, b"")))
        while (request := pipe.recv()) is not None:
            try:
                pipe.send((True, dispatch(policy, *request)))
            except Exception:
                logging.exception("Policy worker operation failed")
                pipe.send((False, b"Policy operation failed"))
    except EOFError:
        pass
    except Exception:
        logging.exception("Policy worker could not initialize")
        pipe.send((False, b"Policy initialization failed"))
    finally:
        try:
            if policy is not None:
                if policy.monitor is not None:
                    policy.stop_episode()
                if profile == "speed":
                    policy.torch.cuda.synchronize()
                    policy.policy.model.sample_actions.release()
        finally:
            pipe.close()


class WorkerRuntime:
    """A fresh process per profile releases the CUDA context before loading another."""

    name = "python-worker"

    def __init__(self, assets, engines):
        self.assets, self.engines = assets, engines
        self.process = self.pipe = None

    def _receive(self, timeout):
        try:
            if not self.pipe.poll(timeout):
                raise TimeoutError("Policy worker response deadline exceeded")
            ok, reply = self.pipe.recv()
        except (TimeoutError, EOFError, OSError):
            self.unload()
            raise
        if not ok:
            raise RuntimeError(reply.decode())
        return reply

    def load(self, profile):
        if self.process is not None:
            raise RuntimeError("Unload the active worker before loading")
        context = multiprocessing.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_worker, args=(child, profile, self.assets, self.engines))
        try:
            self.process.start()
        except Exception:
            self.pipe.close()
            self.process.close()
            self.process = self.pipe = None
            raise
        finally:
            child.close()
        try:
            return json.loads(self._receive(120))
        except Exception:
            self.unload()
            raise

    def call(self, operation, payload=b""):
        self.pipe.send((operation, payload))
        return self._receive(45)

    def unload(self):
        if self.process is None:
            return
        if self.process.is_alive():
            try:
                self.pipe.send(None)
            except OSError:
                pass
            self.process.join(3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(3)
            if self.process.is_alive():
                self.process.kill()
        self.process.join()
        exit_code = self.process.exitcode
        self.process.close()
        self.pipe.close()
        self.process = self.pipe = None
        return exit_code


class TritonRuntime:
    """Use Triton's loopback binary tensor and explicit repository APIs."""

    name = "triton-python"

    def __init__(self, port):
        self.port, self.model = port, None

    def _request(self, method, path, body=None, headers=None, timeout=45, allowed=(200,)):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            data = response.read(RESPONSE_LIMIT + 1)
            if len(data) > RESPONSE_LIMIT or response.status not in allowed:
                logging.error("Triton %s %s returned %s: %.800r", method, path, response.status, data)
                raise RuntimeError(f"Triton request failed (HTTP {response.status})")
            return response.status, response.headers, data
        finally:
            connection.close()

    def _ready(self, model):
        status, _, _ = self._request("GET", f"/v2/models/{model}/versions/{MODEL_VERSION}/ready",
                                      allowed=(200, 400, 404, 503), timeout=5)
        return status == 200

    def _inactive(self, model):
        _, _, response = self._request("POST", "/v2/repository/index", b"{}",
                                       {"Content-Type": "application/json"}, timeout=5)
        return all(entry.get("state") in (None, "UNKNOWN", "UNAVAILABLE")
                   for entry in json.loads(response) if entry["name"] == model)

    def _wait(self, test, model):
        deadline = monotonic() + 30
        while not test(model):
            if monotonic() >= deadline:
                raise TimeoutError("Triton model did not reach the requested readiness")
            sleep(0.1)

    def load(self, profile):
        if self.model is not None or any(not self._inactive(model) for model in MODELS.values()):
            raise RuntimeError("Triton repository is already serving a profile")
        self.model = MODELS[profile]
        self._request("POST", f"/v2/repository/models/{self.model}/load", b"{}",
                      {"Content-Type": "application/json"}, timeout=120)
        self._wait(self._ready, self.model)
        return json.loads(self.call(HEALTH))

    def unload(self):
        if self.model is None:
            return
        self._request("POST", f"/v2/repository/models/{self.model}/unload", b"{}",
                      {"Content-Type": "application/json"}, timeout=120)
        self._wait(self._inactive, self.model)
        self.model = None

    def call(self, operation, payload=b""):
        data = bytes([operation]) + payload
        header = json_bytes({"inputs": [{"name": "REQUEST", "datatype": "UINT8", "shape": [len(data)],
                                        "parameters": {"binary_data_size": len(data)}}],
                             "outputs": [{"name": "REPLY", "parameters": {"binary_data": True}}]})
        _, headers, reply = self._request(
            "POST", f"/v2/models/{self.model}/versions/{MODEL_VERSION}/infer", header + data,
            {"Content-Type": "application/octet-stream", "Inference-Header-Content-Length": str(len(header))})
        length = headers.get("Inference-Header-Content-Length")
        if length is None:
            logging.error("Triton did not return a binary tensor: %.160r", reply)
            raise ValueError("Missing Triton binary reply header")
        offset = int(length)
        metadata = json.loads(reply[:offset])["outputs"]
        result = reply[offset:]
        if len(metadata) != 1 or metadata[0]["name"] != "REPLY" or metadata[0]["datatype"] != "UINT8" or (
                metadata[0]["shape"] != [len(result)] or metadata[0]["parameters"]["binary_data_size"] != len(result)):
            raise ValueError("Invalid Triton reply tensor")
        return result


class TritonPolicy:
    """Run the speed policy outside Triton's embedded interpreter."""

    def initialize(self, arguments):
        policy_site = Path(os.environ["VLA_PYTHON_SITE"])
        isolate_policy_imports(policy_site)
        import numpy as np
        import triton_python_backend_utils as pb_utils

        profile = next(key for key, model in MODELS.items() if model == arguments["model_name"])
        assets = Path(os.environ["VLA_ASSETS"])
        engines = os.environ.get("VLA_ENGINES")
        if profile == "speed":
            # Importing TensorRT inside this stub aborts at pybind11 shutdown.
            worker_python = os.environ.get("VLA_PYTHON", str(policy_site.parents[2] / "bin/python"))
            multiprocessing.set_executable(worker_python)
            self.worker = WorkerRuntime(assets, Path(engines) if engines else None)
            self.worker.load(profile)
        else:
            self.policy = load_policy(profile, assets, None)
        self.np, self.utils = np, pb_utils

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                payload = self.utils.get_input_tensor_by_name(request, "REQUEST").as_numpy().tobytes()
                if hasattr(self, "worker"):
                    reply = self.worker.call(payload[0], payload[1:])
                else:
                    reply = dispatch(self.policy, payload[0], payload[1:])
                output = self.utils.Tensor("REPLY", self.np.frombuffer(reply, dtype=self.np.uint8).copy())
                responses.append(self.utils.InferenceResponse(output_tensors=[output]))
            except Exception:
                logging.exception("Triton policy operation failed")
                responses.append(self.utils.InferenceResponse(error=self.utils.TritonError("Policy operation failed")))
        return responses

    def finalize(self):
        if hasattr(self, "worker"):
            exit_code = self.worker.unload()
            if exit_code not in (0, None):
                raise RuntimeError(f"Speed policy worker exited with status {exit_code}")
        if hasattr(self, "policy"):
            if self.policy.monitor is not None:
                self.policy.stop_episode()
            torch = self.policy.torch
            torch.cuda.synchronize()
            del self.policy
            gc.collect()
            torch.cuda.empty_cache()


def isolate_policy_imports(policy_site):
    """Apply the policy venv's package boundary inside Triton's system Python stub."""
    policy_site = policy_site.resolve(strict=True)
    system_sites = tuple(Path(path).resolve() for path in site.getsitepackages())
    for entry in tuple(sys.path):
        path = Path(entry).resolve()
        if path != policy_site and any(path.is_relative_to(root) for root in system_sites):
            sys.path.remove(entry)
    # PYTHONPATH alone does not process the venv's .pth entries.
    site.addsitedir(str(policy_site))
