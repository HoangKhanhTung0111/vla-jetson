"""Execute a real, seeded LIBERO episode with local or remote FP16 policy inference."""

import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
from http.client import HTTPConnection
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

from .benchmark_metrics import timing
from .libero_assets import MODEL, REVISION, WEIGHTS_SHA
from .libero_wire import (ACTION_DIM, CAMERAS, HORIZON, SIZE, Backend, Observation, RemoteBackend, TunnelConnection,
                          initial_noise, json_bytes, validate_prediction)


def adapt_observation(raw, task, seed, step):
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep

    robot = raw["robot_state"]
    # The official evaluator uses a vector environment, so its state processor expects [B, C].
    inputs = {"robot_state": {
        "eef": {key: robot["eef"][key][None, ...] for key in ("pos", "quat")},
        "gripper": {"qpos": robot["gripper"]["qpos"][None, ...]},
    }}
    if step == 0:
        inputs["pixels"] = raw["pixels"]
    converted = LiberoProcessorStep().observation(preprocess_observation(inputs))
    images = []
    for key in CAMERAS:
        native = raw["pixels"][key.rsplit(".", 1)[-1]]
        if native.shape != (SIZE, SIZE, 3) or native.dtype.name != "uint8":
            raise ValueError(f"Unexpected LIBERO camera layout for {key}")
        flipped = native[::-1, ::-1]
        if step == 0 and not (
            converted[key][0].permute(1, 2, 0).mul(255).round().byte().numpy() == flipped
        ).all():
            raise ValueError(f"Wire camera orientation does not match LeRobot for {key}")
        images.append(flipped.tobytes())
    state = converted["observation.state"][0].tolist()
    return Observation(step, task, tuple(state), tuple(images), initial_noise(seed, step))


def make_env(suite, task_id, init_state):
    from lerobot.envs.libero import LiberoEnv, _get_suite

    env = LiberoEnv(task_suite=_get_suite(suite), task_id=task_id, task_suite_name=suite,
                    obs_type="pixels_agent_pos", episode_index=init_state, num_steps_wait=10,
                    control_mode="relative", observation_width=SIZE, observation_height=SIZE)
    # The official wrapper fixes OSC_POSE and Panda via LIBERO's environment defaults.
    native = env._env.env
    if not 0 <= init_state < len(env._init_states) or env.action_space.shape != (ACTION_DIM,):
        env.close()
        raise ValueError("Initial state index or LIBERO action space is incompatible")
    return env, {"control_hz": float(native.control_freq),
                 "robot": type(native.robots[0].robot_model).__name__,
                 "controller": type(native.robots[0].controller).__name__,
                 "bounds": [env.action_space.low.tolist(), env.action_space.high.tolist()],
                 "horizon": env._max_episode_steps, "settle_steps": 10, "control_mode": "relative",
                 "init_state_count": len(env._init_states)}


def video_frame(observation):
    import numpy as np

    return np.concatenate([np.frombuffer(frame, dtype=np.uint8).reshape(SIZE, SIZE, 3)
                           for frame in observation.images], axis=1)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class ActionChunks:
    """Optionally prefetch one step ahead and consume only time-aligned actions."""

    def __init__(self, backend, horizon, overlap):
        self.backend, self.horizon, self.overlap = backend, horizon, overlap
        self.pending = None
        self.source = None

    def action(self, obs, can_prefetch):
        step = obs.step
        position = step % self.horizon
        row = {}
        if position == 0:
            began = perf_counter_ns()
            if self.pending is None:
                self.prediction = self.backend.predict(obs)
                self.source = obs
            else:
                pending, self.source = self.pending
                self.pending = None
                self.prediction = pending.result()
            validate_prediction(self.prediction, self.source)
            row = self.prediction | {"prediction_wait_ms": (perf_counter_ns() - began) / 1e6,
                                      "prediction_observation_step": self.source.step}
        action_index = step - self.source.step
        if self.overlap and position == self.horizon - 1 and can_prefetch:
            self.pending = self.backend.predict_async(obs), obs
        return self.prediction["actions"][action_index], action_index, self.source.step, row

    def drain(self):
        if self.pending is None:
            return False
        pending, obs = self.pending
        self.pending = None
        validate_prediction(pending.result(), obs)
        return True


def run_episode(env, contract, args, backend: Backend, backend_info, cleanup):
    import imageio.v2 as imageio
    import numpy as np

    raw, _ = env.reset(seed=args.seed)
    if not env._env.env.robots[0].controller.use_delta:
        raise ValueError("LIBERO controller did not enable relative motion")
    preset_instruction = env.task_description
    custom_instruction = getattr(args, "instruction", None)
    task = custom_instruction or preset_instruction
    obs = adapt_observation(raw, task, args.seed, 0)
    initial = obs.encode()
    (args.output / "initial-observation.bin").write_bytes(initial)
    preview = None
    if getattr(args, "preview", False):
        from .playground_preview import Preview

        preview = Preview(args.output / "preview.jpg")
        preview.capture(video_frame(obs))
    stop_file = getattr(args, "stop_file", None)
    for _ in range(args.warmups):
        if stop_file and stop_file.exists():
            return
        backend.predict(obs)
    writer = cleanup.enter_context(imageio.get_writer(
        args.output / "rollout.mp4", fps=contract["control_hz"], codec="libx264", pixelformat="yuv420p",
    ))
    writer.append_data(video_frame(obs))
    details = cleanup.enter_context((args.output / "steps.jsonl").open("wb"))
    rows = []
    capture_dir = args.output / "observations"
    if args.capture_every:
        capture_dir.mkdir()
    overlap = getattr(args, "async_prefetch", False)
    scheduler = ActionChunks(backend, args.execute_actions, overlap)
    limit = min(args.max_steps or contract["horizon"], contract["horizon"])
    publisher = None
    if getattr(args, "dashboard_port", None):
        from .dashboard_client import RolloutPublisher

        publisher = RolloutPublisher(args.dashboard_port, args.dashboard_token, task, limit)
    if stop_file and stop_file.exists():
        return
    backend.start_episode()
    if publisher:
        cleanup.enter_context(publisher)
    began = perf_counter_ns()
    stopped = False
    try:
        for step in range(limit):
            if stop_file and stop_file.exists():
                stopped = True
                break
            step_began = perf_counter_ns()
            if args.capture_every and step % args.capture_every == 0:
                (capture_dir / f"{step:04}.bin").write_bytes(obs.encode())
            chosen, chunk_index, chunk_start, prediction_row = scheduler.action(obs, step + 1 < limit)
            selected = np.asarray(chosen, dtype=np.float32)
            action = np.clip(selected, env.action_space.low, env.action_space.high)
            physics_began = perf_counter_ns()
            raw, reward, terminated, truncated, info = env.step(action)
            physics_ms = (perf_counter_ns() - physics_began) / 1e6
            success = bool(info["is_success"])
            next_obs = adapt_observation(raw, task, args.seed, step + 1)
            frame = video_frame(next_obs)
            writer.append_data(frame)
            if preview:
                preview.capture(frame, force=success or terminated or truncated or step + 1 == limit)
            row = prediction_row | {"step": step, "chunk_start": chunk_start, "chunk_action_index": chunk_index,
                                "reward": float(reward), "success": success, "terminated": bool(terminated),
                                "truncated": bool(truncated), "physics_and_render_ms": physics_ms,
                                "loop_ms": (perf_counter_ns() - step_began) / 1e6,
                                "executed_action": action.tolist(), "input_state": obs.state,
                                "clipped_entries": int(np.count_nonzero(action != selected))}
            details.write(json_bytes(row) + b"\n")
            details.flush()
            rows.append(row)
            if publisher:
                publisher.note(step + 1, prediction_row)
            obs = next_obs
            if success or terminated or truncated:
                break
            if (step + 1) % 20 == 0:
                print(f"Executed {step + 1} steps", flush=True)
    finally:
        try:
            unused_prediction = scheduler.drain()
            wall_seconds = (perf_counter_ns() - began) / 1e9
        finally:
            readings = backend.stop_episode()
            write_json(args.output / "policy-telemetry.json", readings)
    if stopped and not rows:
        return
    last = rows[-1]
    durations = {}
    for key in ("inference_ms", "prepare_ms", "post_ms", "server_ms", "rtt_ms", "transport_estimate_ms",
                "edge_service_ms", "encode_ms", "physics_and_render_ms", "loop_ms", "prediction_wait_ms"):
        if key in rows[0]:
            durations[key] = timing([row[key] for row in rows if key in row])
    if "tegrastats" in readings and readings["tegrastats"]:
        samples = readings["tegrastats"]
        with (args.output / "tegrastats.csv").open("w", newline="", encoding="utf-8") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
            csv_writer.writeheader()
            csv_writer.writerows(samples)
    result = {
        "backend": backend_info | {"observed_dtypes": backend.health()["observed_dtypes"]},
        "suite": args.suite, "task_id": args.task_id, "instruction": task,
        "simulator": contract | {"versions": {name: metadata.version(name) for name in
                                              ("lerobot", "hf-libero", "mujoco", "robosuite", "gymnasium")},
                                 "system": platform.platform()},
        "seed": args.seed, "init_state": args.init_state, "warmups": args.warmups,
        "trial_limit": limit,
        "initial_observation_sha256": sha256(initial).hexdigest(), "actions_per_chunk": args.execute_actions,
        "scheduler": "prefetch-one-step" if overlap else "synchronous",
        "discarded_terminal_prediction": unused_prediction,
        "steps": len(rows), "success": last["success"], "terminated": last["terminated"],
        "truncated": last["truncated"],
        "stop_reason": ("stopped" if stopped else "success" if last["success"] else "terminated" if last["terminated"]
                        else "truncated" if last["truncated"] else "step_limit"),
        "simulated_seconds": len(rows) / contract["control_hz"], "wall_seconds": wall_seconds,
        "completion_wall_seconds": wall_seconds if last["success"] else None,
        "completion_simulated_seconds": len(rows) / contract["control_hz"] if last["success"] else None,
        "clipped_action_entries": sum(row["clipped_entries"] for row in rows),
        "latencies": durations, "policy": {key: value for key, value in readings.items() if key != "tegrastats"},
    }
    if custom_instruction is not None:
        result["preset_instruction"] = preset_instruction
    write_json(args.output / "episode.json", result)
    if publisher:
        publisher.finish(result["success"])
    print(f"{result['stop_reason']} after {len(rows)} simulator steps, wall {wall_seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "remote", "grpc"), required=True)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-state", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--execute-actions", type=int, choices=range(1, HORIZON + 1), default=1,
                        metavar="1..50", help="Number of chunk actions to execute before replanning")
    parser.add_argument("--capture-every", type=int, default=0, help="Save an observation every N steps")
    parser.add_argument("--expect-runtime", default="torch")
    parser.add_argument("--expect-denoising-steps", type=int)
    parser.add_argument("--expect-power-mode", type=int)
    parser.add_argument("--port", type=int, default=8745)
    parser.add_argument("--ssh-target", help="OpenSSH target for a direct -W tunnel to the Jetson loopback service")
    parser.add_argument("--ssh-executable", default="ssh")
    parser.add_argument("--async-prefetch", action="store_true")
    parser.add_argument("--dashboard-port", type=int, help="Forwarded loopback port for live rollout telemetry")
    parser.add_argument("--dashboard-token", type=Path, help="Dashboard token file")
    parser.add_argument("--preview", action="store_true", help="Write the latest two-camera JPEG alongside the recording")
    parser.add_argument("--stop-file", type=Path, help="Finish the current step and release the episode if this file exists")
    parser.add_argument("--instruction", help="Override the policy instruction while keeping the selected LIBERO goal")
    args = parser.parse_args()
    if args.instruction is not None:
        from .playground import normalize_instruction

        try:
            args.instruction = normalize_instruction(args.instruction)
        except ValueError as error:
            parser.error(str(error))
    if args.capture_every < 0:
        parser.error("--capture-every must be nonnegative")
    if min(args.seed, args.task_id, args.init_state, args.warmups) < 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Task, seeds, warmups and initial state must be nonnegative and max steps positive")
    if args.async_prefetch and (args.mode != "grpc" or not 2 <= args.execute_actions < HORIZON):
        parser.error("Async prefetch requires gRPC and an execution horizon from 2 to 49")
    if args.mode == "grpc" and args.ssh_target:
        parser.error("Forward the gRPC loopback port with OpenSSH or the WSL bridge first")
    if (args.dashboard_port is None) != (args.dashboard_token is None):
        parser.error("Set both --dashboard-port and --dashboard-token")
    if args.dashboard_port is not None and (args.mode != "grpc" or not 1 <= args.dashboard_port <= 65535):
        parser.error("Rollout telemetry requires gRPC and a valid dashboard port")

    import fcntl
    import torch

    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as cleanup:
        # Keep paired measurements from competing for the WSL renderer or local CUDA device.
        lock_root = Path(os.environ.get("LIBERO_CONFIG_PATH", args.output.parent))
        lock = cleanup.enter_context((lock_root / ".rollout.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.mode == "local":
            from .libero_policy import FP16Policy

            backend = FP16Policy(args.assets)
        elif args.mode == "grpc":
            from .edge_client import EdgeClient

            backend = EdgeClient(f"127.0.0.1:{args.port}")
            cleanup.callback(backend.close)
        else:
            conn = (TunnelConnection(args.ssh_executable, args.ssh_target, args.port) if args.ssh_target
                    else HTTPConnection("127.0.0.1", args.port, timeout=60))
            backend = RemoteBackend(conn)
            cleanup.callback(backend.close)
        identity = backend.health()
        if ((identity["model"], identity["revision"], identity["weights_sha256"], identity["action_steps"])
                != (MODEL, REVISION, WEIGHTS_SHA, 1) or identity.get("runtime", "torch") != args.expect_runtime
                or (args.expect_runtime == "torch" and identity["requested_precision"] != "fp16_autocast")):
            raise ValueError("Backend is serving a different policy contract")
        if args.expect_denoising_steps is not None and identity["denoising_steps"] != args.expect_denoising_steps:
            raise ValueError("Backend is serving a different denoising schedule")
        if args.expect_power_mode is not None and identity.get("power_mode", "").rstrip().split("\n")[-1] != str(args.expect_power_mode):
            raise ValueError("Backend does not report the expected Jetson power mode")
        env, contract = make_env(args.suite, args.task_id, args.init_state)
        cleanup.callback(env.close)
        if contract["robot"] not in ("MountedPanda", "OnTheGroundPanda"):
            raise ValueError(f"Expected a supported LIBERO Panda variant, observed {contract['robot']}")
        run_episode(env, contract, args, backend, identity | {"mode": args.mode}, cleanup)


if __name__ == "__main__":
    main()
