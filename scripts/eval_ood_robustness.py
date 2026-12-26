"""Visual OOD perturbation robustness benchmark for SmolVLA-Plus Lean TRT on Jetson.

Evaluates 5 deterministic RGB conditions (clean, dark_0.65, bright_1.35, noise_s10, shift_8px)
across 10 LIBERO tasks (5 libero_object + 5 libero_spatial) = 50 episodes.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.eval_async_control import AsyncPolicyClient, cached_sensor
from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import Observation, SIZE


CONDITIONS = ("clean", "dark_0.65", "bright_1.35", "noise_s10", "shift_8px")
DEFAULT_TASKS = (
    ("libero_object", 0), ("libero_object", 1), ("libero_object", 2), ("libero_object", 3), ("libero_object", 4),
    ("libero_spatial", 0), ("libero_spatial", 1), ("libero_spatial", 2), ("libero_spatial", 3), ("libero_spatial", 4),
)


def perturb_rgb(rgb_bytes: bytes, condition: str, seed: int = 42, step: int = 0, cam_idx: int = 0) -> bytes:
    """Apply deterministic visual perturbation to one RGB uint8 frame."""
    if condition == "clean":
        return rgb_bytes
    img = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(SIZE, SIZE, 3)
    if condition == "dark_0.65":
        out = np.clip(np.rint(img.astype(np.float32) * 0.65), 0, 255).astype(np.uint8)
    elif condition == "bright_1.35":
        out = np.clip(np.rint(img.astype(np.float32) * 1.35), 0, 255).astype(np.uint8)
    elif condition == "noise_s10":
        rng = np.random.default_rng(seed * 10000 + step * 10 + cam_idx)
        noise = rng.normal(0.0, 10.0, size=img.shape).astype(np.float32)
        out = np.clip(np.rint(img.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    elif condition == "shift_8px":
        out = np.pad(img, ((8, 0), (8, 0), (0, 0)), mode="edge")[:SIZE, :SIZE, :]
    else:
        raise ValueError(f"Unknown perturbation condition: {condition}")
    return np.ascontiguousarray(out).tobytes()


def perturb_observation(obs: Observation, condition: str, seed: int) -> Observation:
    if condition == "clean":
        return obs
    images = tuple(perturb_rgb(img, condition, seed, obs.step, idx) for idx, img in enumerate(obs.images))
    return Observation(obs.step, obs.task, obs.state, images, obs.noise)


def run_ood_episode(env, contract, client, prompt, condition, state, seed, horizon):
    cap = contract["horizon"]
    env.init_state_id = state
    raw, _ = env.reset(seed=seed)
    native = env._env.env
    first = adapt_observation(raw, prompt, seed, 0)
    initial_sha = sha256(first.encode()).hexdigest()

    cameras = []
    if horizon > 1:
        for name in env.camera_name:
            sensor = native._observables[name]
            camera = sensor._sensor
            cameras.append((sensor, camera, cached_sensor(camera, raw["pixels"][env.camera_name_mapping[name]])))

    begin = perf_counter()
    success = False
    calls = 0
    chunk = None
    inf_ms = []
    try:
        for step in range(cap):
            if step % horizon == 0:
                obs = first if step == 0 else adapt_observation(env._format_raw_obs(raw), prompt, seed, step)
                obs_p = perturb_observation(obs, condition, seed)
                chunk, _srv, ims, _rtt = client.predict_obs(obs_p)
                inf_ms.append(ims)
                calls += 1
            action = chunk[step % horizon]
            need_frame = (step + 1) % horizon == 0
            for sensor, original, cached in cameras:
                sensor._sensor = original if need_frame else cached
            raw, _, done, _ = env._env.step(action)
            success = bool(env._env.check_success())
            if success or done:
                break
    finally:
        for sensor, original, _ in cameras:
            sensor._sensor = original

    return {
        "prompt": prompt,
        "condition": condition,
        "state": state,
        "seed": seed,
        "horizon": horizon,
        "initial_sha256": initial_sha,
        "success": success,
        "steps": step + 1,
        "step_cap": cap,
        "calls": calls,
        "inf_ms_mean": round(float(np.mean(inf_ms)), 2) if inf_ms else 0.0,
        "wall_seconds": round(perf_counter() - begin, 3),
    }


def summarize_ood(episodes, conditions):
    summary = {}
    for cond in conditions:
        ce = [e for e in episodes if e["condition"] == cond]
        if not ce:
            continue
        per_suite = {}
        for s in dict.fromkeys(e["suite"] for e in ce):
            se = [e for e in ce if e["suite"] == s]
            per_suite[s] = {"success": sum(bool(e["success"]) for e in se), "total": len(se)}
        ok = sum(bool(e["success"]) for e in ce)
        summary[cond] = {
            "success": ok,
            "total": len(ce),
            "rate_pct": round(100.0 * ok / len(ce), 1),
            "mean_steps": round(float(np.mean([e["steps"] for e in ce])), 1),
            "per_suite": per_suite,
        }
    return summary


def main():
    from lerobot.envs.libero import _get_suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--ssh-target")
    parser.add_argument("--ssh-executable", default="ssh.exe")
    parser.add_argument("--expect-runtime", required=True)
    parser.add_argument("--expect-steps", type=int, required=True)
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    client = AsyncPolicyClient(args.host, args.port, args.ssh_target, args.ssh_executable)
    try:
        health = client.info
        print("HEALTH:", json.dumps({k: health.get(k) for k in ("model", "runtime", "denoising_steps", "power_mode")}), flush=True)
        if health.get("runtime") != args.expect_runtime:
            raise RuntimeError(f"Runtime mismatch: {health.get('runtime')}")
        if health.get("denoising_steps") != args.expect_steps:
            raise RuntimeError(f"Steps mismatch: {health.get('denoising_steps')}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        done = {}
        if args.output.exists():
            for e in json.loads(args.output.read_text(encoding="utf-8"))["episodes"]:
                done[(e["condition"], e["suite"], e["task"])] = e

        suite_cache = {}
        episodes = []
        for suite_name, task_id in DEFAULT_TASKS:
            if suite_name not in suite_cache:
                suite_cache[suite_name] = _get_suite(suite_name)
            prompt = suite_cache[suite_name].get_task(task_id).language
            for cond in args.conditions:
                key = (cond, suite_name, task_id)
                if key in done:
                    ep = done[key]
                else:
                    env, contract = make_env(suite_name, task_id=task_id, init_state=args.state)
                    try:
                        ep = run_ood_episode(env, contract, client, prompt, cond, args.state, args.seed, args.horizon)
                    finally:
                        env.close()
                    ep["suite"] = suite_name
                    ep["task"] = task_id
                    done[key] = ep
                    print(f"[{cond:11s}] {suite_name:14s} t={task_id} ok={ep['success']} st={ep['steps']:3d} inf={ep['inf_ms_mean']}ms", flush=True)
                episodes.append(ep)

            report = {
                "backend": health,
                "state": args.state,
                "seed": args.seed,
                "horizon": args.horizon,
                "conditions": list(args.conditions),
                "completed_episodes": len(episodes),
                "summary": summarize_ood(episodes, args.conditions),
                "episodes": episodes,
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print("OOD SUMMARY:", json.dumps(report["summary"], indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
