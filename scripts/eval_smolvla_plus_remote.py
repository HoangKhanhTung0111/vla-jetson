"""Paired closed-loop LIBERO evaluation against a live Jetson smolvla_libero_plus PolicyServer.

Runs in WSL ($HOME/.venvs/vla-phase5/bin/python) over an already-forwarded loopback tunnel.
"""

import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace
import zlib

import numpy as np

from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import Observation, TunnelConnection, validate_prediction


SCENE2_PROMPTS = [
    ("salad_dressing_1", "pick up the salad dressing and place it in the basket", "canonical_stock"),
    ("tomato_sauce_1", "Pick the tomato sauce and place it in the basket", "langgap_ext"),
    ("tomato_sauce_1", "pick up the tomato sauce and place it in the basket", "canonical_wording_swap"),
    ("milk_1", "Pick the milk and place it in the basket", "langgap_ext"),
    ("milk_1", "pick up the milk and place it in the basket", "canonical_wording_swap"),
]

SCENE2_FREEFORM_PROMPTS = [
    ("salad_dressing_1", "bring the salad dressing to the basket", "unseen_freeform_stock"),
    ("tomato_sauce_1", "fetch the tomato sauce and set it inside the basket", "unseen_freeform_swap"),
    ("milk_1", "bring the milk to the basket", "unseen_freeform_swap"),
]


class LoopbackPolicyClient:
    """Persistent HTTP/1.1 client to a forwarded Jetson PolicyServer."""

    def __init__(self, host: str, port: int, timeout: int = 120, ssh_target: str | None = None, ssh_executable: str = "ssh.exe"):
        self.host = host
        self.port = port
        self.timeout = timeout
        if ssh_target:
            self.conn = TunnelConnection(ssh_executable, ssh_target, port)
            self.conn.timeout = timeout
        else:
            self.conn = HTTPConnection(host, port, timeout=timeout)
        self.chunk_latencies_ms: list[float] = []
        self.server_inf_ms: list[float] = []
        self.info = self._get("/v1/health")

    def _get(self, path: str):
        self.conn.request("GET", path)
        resp = self.conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"GET {path} failed ({resp.status}): {body.decode(errors='replace')}")
        return json.loads(body)

    def _post_empty(self, path: str):
        self.conn.request("POST", path, body=b"", headers={"Content-Length": "0"})
        resp = self.conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"POST {path} failed ({resp.status}): {body.decode(errors='replace')}")
        return json.loads(body)

    def predict(self, observation: Observation):
        raw = observation.encode()
        payload = zlib.compress(raw, level=1)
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
        self.chunk_latencies_ms.append(rtt_ms)
        self.server_inf_ms.append(float(result["inference_ms"]))
        return np.asarray(result["actions"], dtype=np.float32)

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


def run_canonical_episode(env, contract, client, task_id, prompt, state, seed, horizon, step_cap):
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
    calls = 0
    success = False
    chunk = None
    try:
        for step in range(min(step_cap, contract["horizon"])):
            if step % horizon == 0:
                obs = first if step == 0 else adapt_observation(env._format_raw_obs(raw), prompt, seed, step)
                chunk = client.predict(obs)
                if chunk.shape != (50, 7) or not np.isfinite(chunk).all():
                    raise ValueError(f"Bad chunk: {chunk.shape}")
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
        "task": task_id,
        "state": state,
        "seed": seed,
        "prompt": prompt,
        "initial_sha256": initial_sha,
        "steps": step + 1,
        "calls": calls,
        "success": success,
        "seconds": round(perf_counter() - begin, 3),
    }


def run_custom_episode(env, contract, client, prompt, target_obj, condition_tag, state, seed, horizon):
    env.init_state_id = state
    raw, _ = env.reset(seed=seed)
    native = env._env.env
    relation, goal, destination = native.parsed_problem["goal_state"][0]
    if target_obj not in native.objects_dict:
        raise ValueError(f"{target_obj} missing from scene")
    first = adapt_observation(raw, prompt, seed, 0)
    initial_sha = sha256(first.encode()).hexdigest()
    cameras = []
    if horizon > 1:
        for name in env.camera_name:
            sensor = native._observables[name]
            camera = sensor._sensor
            cameras.append((sensor, camera, cached_sensor(camera, raw["pixels"][env.camera_name_mapping[name]])))
    begin = perf_counter()
    calls = 0
    success = False
    canonical_success = False
    chunk = None
    try:
        for step in range(contract["horizon"]):
            if step % horizon == 0:
                obs = first if step == 0 else adapt_observation(env._format_raw_obs(raw), prompt, seed, step)
                chunk = client.predict(obs)
                if chunk.shape != (50, 7) or not np.isfinite(chunk).all():
                    raise ValueError(f"Bad chunk: {chunk.shape}")
                calls += 1
            action = chunk[step % horizon]
            need_frame = (step + 1) % horizon == 0
            for sensor, original, cached in cameras:
                sensor._sensor = original if need_frame else cached
            raw, _, done, _ = env._env.step(action)
            canonical_success = bool(env._env.check_success())
            success = canonical_success if target_obj == goal else bool(native._eval_predicate([relation, target_obj, destination]))
            if success or done:
                break
    finally:
        for sensor, original, _ in cameras:
            sensor._sensor = original
    inside = [obj for obj in native.objects_dict if obj != "basket_1" and native._eval_predicate([relation, obj, destination])]
    return {
        "prompt": prompt,
        "condition": condition_tag,
        "target": target_obj,
        "state": state,
        "seed": seed,
        "horizon": horizon,
        "scene_task": env.task_id,
        "steps": step + 1,
        "calls": calls,
        "success": success,
        "canonical_success": canonical_success,
        "inside": inside,
        "seconds": round(perf_counter() - begin, 3),
        "initial_sha256": initial_sha,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("--ssh-target", help="Optional SSH host target for WSL TunnelConnection")
    parser.add_argument("--ssh-executable", default="ssh.exe")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--expect-runtime", required=True)
    parser.add_argument("--expect-steps", type=int, required=True)
    parser.add_argument("--suite", choices=("canonical100", "stress36", "both", "multisuite"), default="both")
    parser.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_goal", "libero_10"])
    parser.add_argument("--states-per-suite", nargs="+", type=int, default=[3, 3, 2])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--reference-json", type=Path, default=Path("docs/data/libero-object-100.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stress-horizon", type=int, default=5)
    parser.add_argument("--limit-tasks", type=int, help="Optional cap for quick smoke testing")
    args = parser.parse_args()

    client = LoopbackPolicyClient(args.host, args.port, ssh_target=args.ssh_target, ssh_executable=args.ssh_executable)
    try:
        health = client.info
        print("HEALTH:", json.dumps({k: health.get(k) for k in ("model", "runtime", "denoising_steps", "power_mode", "prune_empty_cameras")}), flush=True)
        if health.get("runtime") != args.expect_runtime:
            raise RuntimeError(f"Runtime mismatch: expected {args.expect_runtime}, got {health.get('runtime')}")
        if health.get("denoising_steps") != args.expect_steps:
            raise RuntimeError(f"Steps mismatch: expected {args.expect_steps}, got {health.get('denoising_steps')}")
        power = health.get("power_mode", "")
        if power and power.splitlines()[-1] != "0":
            raise RuntimeError(f"Expected Jetson power mode 0 (MAXN), got {power}")

        args.output.mkdir(parents=True, exist_ok=True)

        if args.suite in ("canonical100", "both"):
            ref = json.loads(args.reference_json.read_text(encoding="utf-8"))
            ref_by_key = {(e["task"], e["state"]): e for e in ref["episodes"]}
            horizon = ref["protocol"]["horizon"]
            step_cap = ref["protocol"]["step_cap"]
            c_dir = args.output / f"canonical-{args.profile}"
            c_dir.mkdir(parents=True, exist_ok=True)
            out_path = args.output / f"libero-object-100-{args.profile}.json"
            done_map = {}
            if out_path.exists():
                for ep in json.loads(out_path.read_text(encoding="utf-8"))["episodes"]:
                    done_map[(ep["task"], ep["state"])] = ep

            tasks = list(range(args.limit_tasks if args.limit_tasks else 10))
            episodes = []
            for task_id in tasks:
                if all((task_id, s) in done_map for s in range(10)):
                    episodes.extend(done_map[(task_id, s)] for s in range(10))
                    continue
                env, contract = make_env("libero_object", task_id=task_id, init_state=0)
                try:
                    for state in range(10):
                        ref_ep = ref_by_key[(task_id, state)]
                        if (task_id, state) in done_map:
                            episodes.append(done_map[(task_id, state)])
                            continue
                        row = run_canonical_episode(
                            env, contract, client, task_id, ref_ep["prompt"], state, ref_ep["seed"], horizon, step_cap
                        )
                        if row["initial_sha256"] != ref_ep["initial_sha256"]:
                            raise ValueError(
                                f"Initial state hash mismatch at task={task_id} state={state}: "
                                f"{row['initial_sha256']} != {ref_ep['initial_sha256']}"
                            )
                        row["ref_pytorch_success"] = ref_ep["reference_success"]
                        row["ref_605m_speed_success"] = ref_ep["speed_success"]
                        episodes.append(row)
                        print(
                            f"CANON t={task_id} s={state} ok={row['success']} steps={row['steps']} "
                            f"(605M_pt={ref_ep['reference_success']} 605M_sp={ref_ep['speed_success']}) "
                            f"{row['seconds']}s",
                            flush=True,
                        )
                finally:
                    env.close()
                # Checkpoint after every task.
                per_task = {}
                for t in sorted({e["task"] for e in episodes}):
                    teps = [e for e in episodes if e["task"] == t]
                    per_task[str(t)] = {
                        "plus_success": sum(e["success"] for e in teps),
                        "total": len(teps),
                        "ref_605m_pt": sum(e["ref_pytorch_success"] for e in teps),
                        "ref_605m_speed": sum(e["ref_605m_speed_success"] for e in teps),
                    }
                report = {
                    "profile": args.profile,
                    "backend": health,
                    "protocol": ref["protocol"],
                    "completed": len(episodes),
                    "total_success": sum(e["success"] for e in episodes),
                    "ref_605m_pt_success": sum(e["ref_pytorch_success"] for e in episodes),
                    "ref_605m_speed_success": sum(e["ref_605m_speed_success"] for e in episodes),
                    "per_task": per_task,
                    "server_inference_ms_mean": round(float(np.mean(client.server_inf_ms)), 2) if client.server_inf_ms else None,
                    "rtt_ms_mean": round(float(np.mean(client.chunk_latencies_ms)), 2) if client.chunk_latencies_ms else None,
                    "episodes": episodes,
                }
                out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(
                f"CANONICAL SUMMARY: {report['total_success']}/{report['completed']} "
                f"(605M_pt={report['ref_605m_pt_success']}, 605M_speed={report['ref_605m_speed_success']}) "
                f"inf={report['server_inference_ms_mean']}ms",
                flush=True,
            )

        if args.suite in ("stress36", "both"):
            eval_mod = runpy.run_path("artifacts/libero-audit/evaluate.py")
            s2_rows = []
            for state in (0, 2, 4):
                env, contract = make_env("libero_object", task_id=2, init_state=state)
                try:
                    for p_idx, (target_obj, prompt, tag) in enumerate(SCENE2_PROMPTS):
                        row = run_custom_episode(
                            env, contract, client, prompt, target_obj, tag, state, 42 + state, args.stress_horizon
                        )
                        row["prompt_idx"] = p_idx
                        s2_rows.append(row)
                        print(f"S2 p={p_idx} s={state} {tag} ok={row['success']} inside={row['inside']}", flush=True)
                finally:
                    env.close()

            s0_rows = []
            for state in (0, 2):
                env, contract = make_env("libero_object", task_id=0, init_state=state)
                try:
                    for task in (0, 1, 2, 5, 6, 7):
                        settings = SimpleNamespace(
                            seed=42, scene_task=0, horizon=args.stress_horizon, render_on_query=True, arm=args.profile
                        )
                        import io
                        buf = io.StringIO()
                        row = eval_mod["episode"](env, contract, client, settings, state, task, buf)
                        s0_rows.append(row)
                        print(f"S0 t={task} s={state} ok={row['success']} inside={row['inside']}", flush=True)
                finally:
                    env.close()

            ff_rows = []
            for state in (0, 2, 4):
                env, contract = make_env("libero_object", task_id=2, init_state=state)
                try:
                    for p_idx, (target_obj, prompt, tag) in enumerate(SCENE2_FREEFORM_PROMPTS):
                        row = run_custom_episode(
                            env, contract, client, prompt, target_obj, tag, state, 42 + state, args.stress_horizon
                        )
                        row["prompt_idx"] = p_idx
                        ff_rows.append(row)
                        print(f"FF p={p_idx} s={state} {tag} ok={row['success']} inside={row['inside']}", flush=True)
                finally:
                    env.close()

            def count_ok(rows, pred):
                sub = [r for r in rows if pred(r)]
                return {"success": sum(bool(r["success"]) for r in sub), "total": len(sub)}

            stress_report = {
                "profile": args.profile,
                "backend": health,
                "stress_horizon": args.stress_horizon,
                "summary": {
                    "s2_stock": count_ok(s2_rows, lambda r: r["condition"] == "canonical_stock"),
                    "s2_swap": count_ok(s2_rows, lambda r: r["condition"] != "canonical_stock"),
                    "s0_stock": count_ok(s0_rows, lambda r: r["task"] == 0),
                    "s0_swap": count_ok(s0_rows, lambda r: r["task"] != 0),
                    "ff_stock": count_ok(ff_rows, lambda r: r["condition"] == "unseen_freeform_stock"),
                    "ff_swap": count_ok(ff_rows, lambda r: r["condition"] != "unseen_freeform_stock"),
                },
                "scene2": s2_rows,
                "scene0": s0_rows,
                "freeform": ff_rows,
            }
            stress_path = args.output / f"stress-36-{args.profile}.json"
            stress_path.write_text(json.dumps(stress_report, indent=2) + "\n", encoding="utf-8")
            print("STRESS SUMMARY:", json.dumps(stress_report["summary"]), flush=True)

        if args.suite == "multisuite":
            from lerobot.envs.libero import _get_suite

            if len(args.suites) != len(args.states_per_suite):
                raise ValueError("--suites and --states-per-suite must have the same length")
            out_path = args.output / f"multisuite-{args.profile}.json"
            done_map = {}
            if out_path.exists():
                for ep in json.loads(out_path.read_text(encoding="utf-8"))["episodes"]:
                    done_map[(ep["suite"], ep["task"], ep["state"])] = ep

            episodes = []
            for suite_name, n_states in zip(args.suites, args.states_per_suite, strict=True):
                suite_obj = _get_suite(suite_name)
                n_tasks = args.limit_tasks if args.limit_tasks else suite_obj.n_tasks
                for task_id in range(n_tasks):
                    prompt = suite_obj.get_task(task_id).language
                    env, contract = make_env(suite_name, task_id=task_id, init_state=0)
                    try:
                        for state in range(n_states):
                            key = (suite_name, task_id, state)
                            if key in done_map:
                                episodes.append(done_map[key])
                                continue
                            seed = args.seed_start + state
                            row = run_canonical_episode(
                                env, contract, client, task_id, prompt, state, seed, args.horizon, contract["horizon"]
                            )
                            row["suite"] = suite_name
                            row["step_cap"] = contract["horizon"]
                            episodes.append(row)
                            print(
                                f"MS [{suite_name}] t={task_id} s={state} ok={row['success']} "
                                f"steps={row['steps']}/{contract['horizon']} {row['seconds']}s",
                                flush=True,
                            )
                    finally:
                        env.close()

                    suite_summary = {}
                    for sn in dict.fromkeys(e["suite"] for e in episodes):
                        seps = [e for e in episodes if e["suite"] == sn]
                        per_task = {}
                        for t in sorted({e["task"] for e in seps}):
                            teps = [e for e in seps if e["task"] == t]
                            per_task[str(t)] = {
                                "prompt": teps[0]["prompt"],
                                "success": sum(bool(e["success"]) for e in teps),
                                "total": len(teps),
                                "mean_steps": round(float(np.mean([e["steps"] for e in teps])), 1),
                            }
                        suite_summary[sn] = {
                            "success": sum(bool(e["success"]) for e in seps),
                            "total": len(seps),
                            "rate_pct": round(100.0 * sum(bool(e["success"]) for e in seps) / len(seps), 1),
                            "mean_steps": round(float(np.mean([e["steps"] for e in seps])), 1),
                            "per_task": per_task,
                        }
                    report = {
                        "profile": args.profile,
                        "backend": health,
                        "horizon": args.horizon,
                        "completed": len(episodes),
                        "total_success": sum(bool(e["success"]) for e in episodes),
                        "server_inference_ms_mean": round(float(np.mean(client.server_inf_ms)), 2) if client.server_inf_ms else None,
                        "rtt_ms_mean": round(float(np.mean(client.chunk_latencies_ms)), 2) if client.chunk_latencies_ms else None,
                        "suites": suite_summary,
                        "episodes": episodes,
                    }
                    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

            print("MULTISUITE SUMMARY:", json.dumps({k: {"success": v["success"], "total": v["total"], "rate_pct": v["rate_pct"]} for k, v in report["suites"].items()}), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
