"""Paired real-time async overlap prefetch and chunk boundary blending evaluation.

Compares sync vs time-aligned async prefetch (lead L) vs async + linear EEF blending (blend B)
across all 40 LIBERO tasks (object, spatial, goal, 10) against a live Jetson TRT server.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import BadStatusLine, HTTPConnection
import json
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np

from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import Observation, TunnelConnection, validate_prediction


MODE_SPECS = {
    "sync": (0, 0),
    "async-l3": (3, 0),
    "async-l3-blend": (3, 4),
    "async-l2-blend": (2, 4),
}
SUITES = ("libero_object", "libero_spatial", "libero_goal", "libero_10")


class AsyncPolicyClient:
    """Thread-safe-when-serialized HTTP/1.1 client with single-retry reconnect."""

    def __init__(self, host: str, port: int, ssh_target: str | None, ssh_executable: str = "ssh.exe", timeout: int = 120):
        self.host = host
        self.port = port
        self.ssh_target = ssh_target
        self.ssh_executable = ssh_executable
        self.timeout = timeout
        self.conn = self._make_conn()
        self.info = self._get("/v1/health")

    def _make_conn(self):
        if self.ssh_target:
            conn = TunnelConnection(self.ssh_executable, self.ssh_target, self.port)
            conn.timeout = self.timeout
            return conn
        return HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _reconnect(self):
        try:
            self.conn.close()
        except OSError:
            pass
        self.conn = self._make_conn()

    def _get(self, path: str):
        self.conn.request("GET", path)
        resp = self.conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"GET {path} failed ({resp.status}): {body.decode(errors='replace')}")
        return json.loads(body)

    def predict_obs(self, observation: Observation):
        payload = zlib.compress(observation.encode(), level=1)
        last_err = None
        for attempt in range(2):
            try:
                t0 = perf_counter()
                self.conn.request(
                    "POST",
                    "/v1/predict",
                    body=payload,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Encoding": "deflate",
                        "Content-Length": str(len(payload)),
                    },
                )
                resp = self.conn.getresponse()
                body = resp.read()
                rtt_ms = (perf_counter() - t0) * 1000.0
                if resp.status != 200:
                    raise RuntimeError(f"POST /v1/predict failed ({resp.status}): {body.decode(errors='replace')}")
                result = json.loads(body)
                validate_prediction(result, observation)
                return (
                    np.asarray(result["actions"], dtype=np.float32),
                    float(result["server_ms"]),
                    float(result["inference_ms"]),
                    rtt_ms,
                )
            except (BrokenPipeError, ConnectionResetError, BadStatusLine, OSError) as exc:
                last_err = exc
                if attempt == 0:
                    self._reconnect()
        raise last_err

    def close(self):
        try:
            self.conn.close()
        except OSError:
            pass


def cached_sensor(original, frame):
    def reuse(_):
        return frame

    reuse.__modality__ = original.__modality__
    return reuse


def run_mode_episode(env, contract, client, pool, prompt, state, seed, horizon, lead, blend):
    cap = contract["horizon"]
    env.init_state_id = state
    raw, _ = env.reset(seed=seed)
    native = env._env.env
    first = adapt_observation(raw, prompt, seed, 0)
    initial_sha = sha256(first.encode()).hexdigest()

    query_steps = {0}
    if lead > 0:
        for k in range(1, cap // horizon + 2):
            qs = k * horizon - lead
            if 0 < qs < cap:
                query_steps.add(qs)
    else:
        for k in range(1, cap // horizon + 2):
            qs = k * horizon
            if 0 < qs < cap:
                query_steps.add(qs)

    cameras = []
    for name in env.camera_name:
        sensor = native._observables[name]
        camera = sensor._sensor
        cameras.append((sensor, camera, cached_sensor(camera, raw["pixels"][env.camera_name_mapping[name]])))

    begin = perf_counter()
    executed_actions = []
    replan_server_ms = []
    replan_inf_ms = []
    replan_rtt_ms = []
    client_wait_ms = []
    calls = 0
    success = False

    pending_future = None
    curr_chunk = None
    curr_offset = 0
    old_chunk = None
    old_tail_start = 0

    try:
        for step in range(cap):
            j = step % horizon
            if step == 0:
                curr_chunk, srv_ms, inf_ms, rtt_ms = client.predict_obs(first)
                curr_offset = 0
                calls += 1
            elif j == 0:
                old_chunk = curr_chunk
                old_tail_start = curr_offset + horizon
                t_wait = perf_counter()
                if lead > 0 and pending_future is not None:
                    curr_chunk, srv_ms, inf_ms, rtt_ms = pending_future.result()
                    pending_future = None
                    curr_offset = lead
                else:
                    obs = adapt_observation(env._format_raw_obs(raw), prompt, seed, step)
                    curr_chunk, srv_ms, inf_ms, rtt_ms = client.predict_obs(obs)
                    curr_offset = 0
                wait_ms = (perf_counter() - t_wait) * 1000.0
                calls += 1
                replan_server_ms.append(srv_ms)
                replan_inf_ms.append(inf_ms)
                replan_rtt_ms.append(rtt_ms)
                client_wait_ms.append(wait_ms)

            if lead > 0 and step in query_steps and step > 0 and pending_future is None:
                obs = adapt_observation(env._format_raw_obs(raw), prompt, seed, step)
                pending_future = pool.submit(client.predict_obs, obs)

            action = curr_chunk[curr_offset + j].copy()
            if blend > 0 and old_chunk is not None and j < blend:
                if old_tail_start + j >= old_chunk.shape[0]:
                    raise ValueError(f"old_chunk tail out of bounds: {old_tail_start + j}")
                w = (j + 1) / (blend + 1)
                action[:6] = (1.0 - w) * old_chunk[old_tail_start + j, :6] + w * action[:6]

            executed_actions.append(action.tolist())
            need_frame = (step + 1) in query_steps
            for sensor, original, cached in cameras:
                sensor._sensor = original if need_frame else cached
            raw, _, done, _ = env._env.step(action)
            success = bool(env._env.check_success())
            if success or done:
                break
    finally:
        if pending_future is not None:
            try:
                pending_future.result(timeout=60)
            except Exception:
                pass
        for sensor, original, _ in cameras:
            sensor._sensor = original

    acts = np.asarray(executed_actions, dtype=np.float32)[:, :6]
    boundary_jumps = []
    interior_steps = []
    for t in range(1, len(acts)):
        d = float(np.linalg.norm(acts[t] - acts[t - 1]))
        if t % horizon == 0:
            boundary_jumps.append(d)
        else:
            interior_steps.append(d)
    jerks = [float(np.linalg.norm(acts[t] - 2.0 * acts[t - 1] + acts[t - 2])) for t in range(2, len(acts))]

    deadline_ms = 50.0 if lead == 0 else lead * 50.0
    stalls = [max(0.0, s - deadline_ms) for s in replan_server_ms]
    misses = sum(1 for s in replan_server_ms if s > deadline_ms)

    return {
        "prompt": prompt,
        "state": state,
        "seed": seed,
        "horizon": horizon,
        "lead": lead,
        "blend": blend,
        "initial_sha256": initial_sha,
        "success": success,
        "steps": len(executed_actions),
        "step_cap": cap,
        "calls": calls,
        "wall_seconds": round(perf_counter() - begin, 3),
        "boundary_jumps": boundary_jumps,
        "interior_steps": interior_steps,
        "jerks": jerks,
        "replan_server_ms": replan_server_ms,
        "replan_inf_ms": replan_inf_ms,
        "replan_rtt_ms": replan_rtt_ms,
        "client_wait_ms": client_wait_ms,
        "rt20_stalls_ms": stalls,
        "rt20_misses": misses,
        "rt20_deadline_ms": deadline_ms,
    }


def summarize_mode(episodes):
    b_jumps = [x for e in episodes for x in e["boundary_jumps"]]
    i_steps = [x for e in episodes for x in e["interior_steps"]]
    jerks = [x for e in episodes for x in e["jerks"]]
    srv_ms = [x for e in episodes for x in e["replan_server_ms"]]
    inf_ms = [x for e in episodes for x in e["replan_inf_ms"]]
    wait_ms = [x for e in episodes for x in e["client_wait_ms"]]
    stalls = [x for e in episodes for x in e["rt20_stalls_ms"]]
    total_replans = len(srv_ms)
    total_misses = sum(e["rt20_misses"] for e in episodes)

    per_suite = {}
    for s in dict.fromkeys(e["suite"] for e in episodes):
        se = [e for e in episodes if e["suite"] == s]
        per_suite[s] = {"success": sum(bool(e["success"]) for e in se), "total": len(se)}

    b_mean = float(np.mean(b_jumps)) if b_jumps else 0.0
    i_mean = float(np.mean(i_steps)) if i_steps else 1e-9
    return {
        "success": sum(bool(e["success"]) for e in episodes),
        "total": len(episodes),
        "rate_pct": round(100.0 * sum(bool(e["success"]) for e in episodes) / max(1, len(episodes)), 1),
        "per_suite": per_suite,
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 1),
        "boundary_jump_l2_mean": round(b_mean, 5),
        "boundary_jump_l2_p95": round(float(np.percentile(b_jumps, 95)), 5) if b_jumps else 0.0,
        "boundary_jump_l2_max": round(max(b_jumps), 5) if b_jumps else 0.0,
        "interior_step_l2_mean": round(i_mean, 5),
        "boundary_jump_ratio": round(b_mean / i_mean, 3),
        "jerk_l2_mean": round(float(np.mean(jerks)), 5) if jerks else 0.0,
        "jerk_l2_p95": round(float(np.percentile(jerks, 95)), 5) if jerks else 0.0,
        "total_replans": total_replans,
        "jetson_server_ms_mean": round(float(np.mean(srv_ms)), 2) if srv_ms else 0.0,
        "jetson_server_ms_p95": round(float(np.percentile(srv_ms, 95)), 2) if srv_ms else 0.0,
        "jetson_inf_ms_mean": round(float(np.mean(inf_ms)), 2) if inf_ms else 0.0,
        "client_wait_ms_mean": round(float(np.mean(wait_ms)), 2) if wait_ms else 0.0,
        "rt20_stall_ms_mean": round(float(np.mean(stalls)), 2) if stalls else 0.0,
        "rt20_stall_ms_max": round(max(stalls), 2) if stalls else 0.0,
        "rt20_deadline_misses": total_misses,
        "rt20_deadline_miss_pct": round(100.0 * total_misses / max(1, total_replans), 2),
    }


def compact_episode(e):
    return {k: v for k, v in e.items() if k not in ("boundary_jumps", "interior_steps", "jerks", "replan_server_ms", "replan_inf_ms", "replan_rtt_ms", "client_wait_ms", "rt20_stalls_ms")} | {
        "boundary_jump_l2_mean": round(float(np.mean(e["boundary_jumps"])), 5) if e["boundary_jumps"] else 0.0,
        "jerk_l2_mean": round(float(np.mean(e["jerks"])), 5) if e["jerks"] else 0.0,
        "server_ms_mean": round(float(np.mean(e["replan_server_ms"])), 2) if e["replan_server_ms"] else 0.0,
        "wait_ms_mean": round(float(np.mean(e["client_wait_ms"])), 2) if e["client_wait_ms"] else 0.0,
    }


def main():
    from lerobot.envs.libero import _get_suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--ssh-target")
    parser.add_argument("--ssh-executable", default="ssh.exe")
    parser.add_argument("--expect-runtime", required=True)
    parser.add_argument("--expect-steps", type=int, required=True)
    parser.add_argument("--modes", nargs="+", choices=list(MODE_SPECS), default=["sync", "async-l3", "async-l3-blend"])
    parser.add_argument("--suites", nargs="+", default=list(SUITES))
    parser.add_argument("--state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--limit-tasks", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    client = AsyncPolicyClient(args.host, args.port, args.ssh_target, args.ssh_executable)
    try:
        health = client.info
        print("HEALTH:", json.dumps({k: health.get(k) for k in ("model", "runtime", "denoising_steps", "power_mode")}), flush=True)
        if health.get("runtime") != args.expect_runtime:
            raise RuntimeError(f"Runtime mismatch: expected {args.expect_runtime}, got {health.get('runtime')}")
        if health.get("denoising_steps") != args.expect_steps:
            raise RuntimeError(f"Steps mismatch: expected {args.expect_steps}, got {health.get('denoising_steps')}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        raw_cache = args.output.with_suffix(".raw.json")
        done = {}
        if raw_cache.exists():
            for e in json.loads(raw_cache.read_text(encoding="utf-8"))["episodes"]:
                done[(e["mode"], e["suite"], e["task"])] = e

        episodes = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            for suite_name in args.suites:
                suite_obj = _get_suite(suite_name)
                n_tasks = args.limit_tasks if args.limit_tasks else suite_obj.n_tasks
                for task_id in range(n_tasks):
                    if all((m, suite_name, task_id) in done for m in args.modes):
                        episodes.extend(done[(m, suite_name, task_id)] for m in args.modes)
                        continue
                    prompt = suite_obj.get_task(task_id).language
                    sha_ref = None
                    for mode in args.modes:
                        key = (mode, suite_name, task_id)
                        if key in done:
                            ep = done[key]
                        else:
                            env, contract = make_env(suite_name, task_id=task_id, init_state=args.state)
                            try:
                                lead, blend = MODE_SPECS[mode]
                                ep = run_mode_episode(env, contract, client, pool, prompt, args.state, args.seed, args.horizon, lead, blend)
                            finally:
                                env.close()
                            ep["mode"] = mode
                            ep["suite"] = suite_name
                            ep["task"] = task_id
                            done[key] = ep
                            print(
                                f"[{mode:14s}] {suite_name:14s} t={task_id} ok={ep['success']} "
                                f"st={ep['steps']:3d} b_jmp={np.mean(ep['boundary_jumps']) if ep['boundary_jumps'] else 0:.4f} "
                                f"jerk={np.mean(ep['jerks']) if ep['jerks'] else 0:.4f} "
                                f"srv={np.mean(ep['replan_server_ms']) if ep['replan_server_ms'] else 0:.1f}ms "
                                f"wait={np.mean(ep['client_wait_ms']) if ep['client_wait_ms'] else 0:.1f}ms",
                                flush=True,
                            )
                        if sha_ref is None:
                            sha_ref = ep["initial_sha256"]
                        elif ep["initial_sha256"] != sha_ref:
                            ep["sha_mismatch"] = True
                            print(f"WARN sha256 mismatch on {suite_name} t={task_id} mode={mode}", flush=True)
                        episodes.append(ep)

                    # Checkpoint raw & compact summary after every task.
                    raw_cache.write_text(json.dumps({"backend": health, "episodes": episodes}) + "\n", encoding="utf-8")
                    summary = {m: summarize_mode([e for e in episodes if e["mode"] == m]) for m in args.modes if any(e["mode"] == m for e in episodes)}
                    report = {
                        "backend": health,
                        "horizon": args.horizon,
                        "state": args.state,
                        "seed": args.seed,
                        "modes": {m: list(MODE_SPECS[m]) for m in args.modes},
                        "completed_episodes": len(episodes),
                        "summary": summary,
                        "episodes": [compact_episode(e) for e in episodes],
                    }
                    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print("ASYNC SUMMARY:", json.dumps(report["summary"], indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
