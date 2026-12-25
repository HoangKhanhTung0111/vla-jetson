"""Training-free Classifier-Free / Action Guidance (CAG) pilot for SmolVLA on LIBERO."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from vla_jetson.benchmark_metrics import timing
from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import CAMERAS, HORIZON, PADDED_ACTION_DIM, SIZE


def load_eval_module():
    return runpy.run_path("artifacts/libero-audit/evaluate.py")


class CAGReference:
    """Wrap Reference to run conditional, language-dropped, and final-action CAG."""

    def __init__(self, ref, omega: float, null_mode: str = "mask_zero"):
        self.ref = ref
        self.policy = ref.policy
        self.pre = ref.pre
        self.post = ref.post
        self.info = ref.info
        self.omega = float(omega)
        self.null_mode = null_mode
        self.call_ms = []
        self.oob_elements = 0
        self.total_elements = 0
        self.max_abs_action = 0.0
        self.peak_cuda_bytes = 0

    def reset_stats(self):
        self.call_ms = []
        self.oob_elements = 0
        self.total_elements = 0
        self.max_abs_action = 0.0
        torch.cuda.reset_peak_memory_stats()
        self.peak_cuda_bytes = 0

    def _raw_batch(self, observation, task_override=None):
        batch = {
            "task": observation.task if task_override is None else task_override,
            "observation.state": torch.tensor(observation.state),
        }
        for name, rgb in zip(CAMERAS, observation.images, strict=True):
            image = torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
            batch[name] = image.permute(2, 0, 1).contiguous().float().div_(255)
        return batch

    @torch.inference_mode()
    def _run_branch(self, batch, noise_cuda):
        self.policy.reset()
        action = self.policy.predict_action_chunk(batch, noise=noise_cuda)
        return self.post(action)[0].detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def predict_branches(self, observation, *, image_override=None):
        raw_cond = self._raw_batch(observation)
        if image_override is not None:
            for name in CAMERAS:
                raw_cond[name] = image_override[name].clone()
        batch_cond = self.pre(raw_cond)

        if self.null_mode == "mask_zero":
            batch_null = {
                k: v.clone() if isinstance(v, torch.Tensor) else v
                for k, v in batch_cond.items()
            }
            mask_key = "observation.language.attention_mask"
            if mask_key not in batch_null:
                raise KeyError(f"Missing {mask_key}; keys={list(batch_null)}")
            batch_null[mask_key] = torch.zeros_like(batch_null[mask_key])
        elif self.null_mode == "empty_prompt":
            raw_null = self._raw_batch(observation, task_override="")
            if image_override is not None:
                for name in CAMERAS:
                    raw_null[name] = image_override[name].clone()
            batch_null = self.pre(raw_null)
        else:
            raise ValueError(f"Unsupported null_mode: {self.null_mode}")

        noise = torch.frombuffer(bytearray(observation.noise), dtype=torch.float32).reshape(
            1, HORIZON, PADDED_ACTION_DIM
        ).to("cuda")
        a_cond = self._run_branch(batch_cond, noise)
        a_null = self._run_branch(batch_null, noise)
        return a_cond, a_null

    @torch.inference_mode()
    def predict(self, observation):
        noise = torch.frombuffer(bytearray(observation.noise), dtype=torch.float32).reshape(
            1, HORIZON, PADDED_ACTION_DIM
        ).to("cuda")

        torch.cuda.synchronize()
        began = perf_counter_ns()
        if self.omega == 1.0:
            batch_cond = self.pre(self._raw_batch(observation))
            chunk = self._run_branch(batch_cond, noise)
        elif self.omega == 0.0:
            if self.null_mode == "mask_zero":
                batch_null = self.pre(self._raw_batch(observation))
                batch_null["observation.language.attention_mask"] = torch.zeros_like(
                    batch_null["observation.language.attention_mask"]
                )
            elif self.null_mode == "empty_prompt":
                batch_null = self.pre(self._raw_batch(observation, task_override=""))
            else:
                raise ValueError(f"Unsupported null_mode: {self.null_mode}")
            chunk = self._run_branch(batch_null, noise)
        else:
            a_cond, a_null = self.predict_branches(observation)
            chunk = a_null + self.omega * (a_cond - a_null)
        torch.cuda.synchronize()
        self.call_ms.append((perf_counter_ns() - began) / 1e6)

        peak = torch.cuda.max_memory_allocated()
        if peak > self.peak_cuda_bytes:
            self.peak_cuda_bytes = peak

        abs_chunk = np.abs(chunk)
        self.oob_elements += int((abs_chunk > 1.0).sum())
        self.total_elements += int(abs_chunk.size)
        mx = float(abs_chunk.max())
        if mx > self.max_abs_action:
            self.max_abs_action = mx
        return chunk

    def stats(self):
        t = timing(self.call_ms) if self.call_ms else {}
        return {
            "omega": self.omega,
            "null_mode": self.null_mode,
            "n_calls": len(self.call_ms),
            "call_latency": t,
            "peak_cuda_mib": self.peak_cuda_bytes / (1024 * 1024),
            "oob_elements": self.oob_elements,
            "total_elements": self.total_elements,
            "oob_fraction": (self.oob_elements / self.total_elements) if self.total_elements else 0.0,
            "max_abs_action": self.max_abs_action,
        }


def run_sanity(args):
    eval_mod = load_eval_module()
    ref = eval_mod["Reference"](args.assets, args.horizon)
    env, _ = make_env("libero_object", task_id=0, init_state=0)
    try:
        raw, _ = env.reset(seed=args.seed)
        obs = adapt_observation(raw, env.task_description, args.seed, 0)
    finally:
        env.close()

    zeros = {name: torch.zeros(3, SIZE, SIZE, dtype=torch.float32) for name in CAMERAS}
    report = {"device": ref.info["device"], "task": obs.task, "modes": {}, "selected_mode": None}

    for mode in ("mask_zero", "empty_prompt"):
        cag = CAGReference(ref, omega=1.0, null_mode=mode)
        a_cond, a_null = cag.predict_branches(obs)
        _, a_null_zero_img = cag.predict_branches(obs, image_override=zeros)

        finite_cond = bool(np.isfinite(a_cond).all())
        finite_null = bool(np.isfinite(a_null).all())
        finite_zero = bool(np.isfinite(a_null_zero_img).all())
        diff_cond_null = float(np.abs(a_cond - a_null).max()) if finite_cond and finite_null else None
        diff_img = float(np.abs(a_null - a_null_zero_img).max()) if finite_null and finite_zero else None
        err_w1 = float(np.abs((a_null + 1.0 * (a_cond - a_null)) - a_cond).max()) if finite_cond and finite_null else None
        err_w0 = float(np.abs((a_null + 0.0 * (a_cond - a_null)) - a_null).max()) if finite_cond and finite_null else None

        ok = (
            finite_cond
            and finite_null
            and finite_zero
            and diff_cond_null is not None
            and diff_cond_null > 1e-4
            and diff_img is not None
            and diff_img > 1e-4
            and err_w1 is not None
            and err_w1 < 1e-6
            and err_w0 is not None
            and err_w0 == 0.0
        )
        report["modes"][mode] = {
            "pass": ok,
            "finite_cond": finite_cond,
            "finite_null": finite_null,
            "finite_null_zero_img": finite_zero,
            "max_abs_diff_cond_vs_null": diff_cond_null,
            "max_abs_diff_null_vs_zero_img": diff_img,
            "omega1_reconstruction_max_err": err_w1,
            "omega0_reconstruction_max_err": err_w0,
        }
        if report["selected_mode"] is None and ok:
            report["selected_mode"] = mode

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["selected_mode"] is None:
        raise RuntimeError("No null_mode passed CAG sanity check")


def run_arm(args):
    eval_mod = load_eval_module()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    ref = eval_mod["Reference"](args.assets, args.horizon)
    backend = CAGReference(ref, omega=args.omega, null_mode=args.null_mode)
    # Warm-up 1 call before recording latency stats.
    env_w, _ = make_env("libero_object", task_id=0, init_state=0)
    try:
        raw_w, _ = env_w.reset(seed=args.seed)
        obs_w = adapt_observation(raw_w, env_w.task_description, args.seed, 0)
        backend.predict(obs_w)
    finally:
        env_w.close()
    backend.reset_stats()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "backend.json").write_text(
        json.dumps({**ref.info, "omega": args.omega, "null_mode": args.null_mode}, indent=2) + "\n",
        encoding="utf-8",
    )
    rows = []
    for state in args.states:
        env, contract = make_env("libero_object", task_id=0, init_state=state)
        try:
            for task in args.tasks:
                name = f"task{task:02}-state{state:02}"
                dest = args.output / f"{name}.json"
                if dest.exists():
                    rows.append(json.loads(dest.read_text(encoding="utf-8")))
                    continue
                settings = SimpleNamespace(
                    seed=args.seed,
                    scene_task=0,
                    horizon=args.horizon,
                    render_on_query=True,
                    arm=f"cag-w{args.omega}",
                )
                with (args.output / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                    row = eval_mod["episode"](env, contract, backend, settings, state, task, stream)
                dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                rows.append(row)
                print(json.dumps(row), flush=True)
        finally:
            env.close()

    summary = {
        "backend": {**ref.info, "omega": args.omega, "null_mode": args.null_mode},
        "stats": backend.stats(),
        "stock_success": sum(1 for r in rows if r["task"] == 0 and r["success"]),
        "stock_total": sum(1 for r in rows if r["task"] == 0),
        "swap_success": sum(1 for r in rows if r["task"] != 0 and r["success"]),
        "swap_total": sum(1 for r in rows if r["task"] != 0),
        "swap_canonical_bias": sum(1 for r in rows if r["task"] != 0 and r["canonical_success"]),
        "swap_wrong_inside": sum(
            1 for r in rows if r["task"] != 0 and any(obj != r["target"] for obj in r["inside"])
        ),
        "timeouts": sum(1 for r in rows if r["steps"] == 280),
        "total_seconds": sum(r["seconds"] for r in rows),
    }
    (args.output / "arm-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("ARM_SUMMARY:", json.dumps(summary), flush=True)


def run_sweep(args):
    eval_mod = load_eval_module()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Load model ONCE and reuse across all omegas so the sweep is fast and cleanly paired.
    ref = eval_mod["Reference"](args.assets, args.horizon)
    env_w, _ = make_env("libero_object", task_id=0, init_state=0)
    try:
        raw_w, _ = env_w.reset(seed=args.seed)
        obs_w = adapt_observation(raw_w, env_w.task_description, args.seed, 0)
        CAGReference(ref, omega=2.0, null_mode=args.null_mode).predict(obs_w)
    finally:
        env_w.close()

    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for omega in args.omegas:
        arm_dir = args.output / f"omega-{omega}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        backend = CAGReference(ref, omega=omega, null_mode=args.null_mode)
        backend.reset_stats()
        (arm_dir / "backend.json").write_text(
            json.dumps({**ref.info, "omega": omega, "null_mode": args.null_mode}, indent=2) + "\n",
            encoding="utf-8",
        )
        rows = []
        for state in args.states:
            env, contract = make_env("libero_object", task_id=0, init_state=state)
            try:
                for task in args.tasks:
                    name = f"task{task:02}-state{state:02}"
                    dest = arm_dir / f"{name}.json"
                    if dest.exists():
                        rows.append(json.loads(dest.read_text(encoding="utf-8")))
                        continue
                    settings = SimpleNamespace(
                        seed=args.seed,
                        scene_task=0,
                        horizon=args.horizon,
                        render_on_query=True,
                        arm=f"cag-w{omega}",
                    )
                    with (arm_dir / f"{name}-actions.jsonl").open("w", encoding="utf-8") as stream:
                        row = eval_mod["episode"](env, contract, backend, settings, state, task, stream)
                    dest.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                    rows.append(row)
            finally:
                env.close()
        summary = {
            "omega": omega,
            "null_mode": args.null_mode,
            "stats": backend.stats(),
            "stock_success": sum(1 for r in rows if r["task"] == 0 and r["success"]),
            "stock_total": sum(1 for r in rows if r["task"] == 0),
            "swap_success": sum(1 for r in rows if r["task"] != 0 and r["success"]),
            "swap_total": sum(1 for r in rows if r["task"] != 0),
            "swap_canonical_bias": sum(1 for r in rows if r["task"] != 0 and r["canonical_success"]),
            "swap_wrong_inside": sum(
                1 for r in rows if r["task"] != 0 and any(obj != r["target"] for obj in r["inside"])
            ),
            "timeouts": sum(1 for r in rows if r["steps"] == 280),
            "total_seconds": sum(r["seconds"] for r in rows),
        }
        (arm_dir / "arm-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        summaries.append(summary)
        print("ARM_SUMMARY:", json.dumps(summary), flush=True)
    (args.output / "sweep-summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    p_san = sub.add_parser("sanity")
    p_san.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    p_san.add_argument("--horizon", type=int, default=10)
    p_san.add_argument("--seed", type=int, default=42)
    p_san.add_argument("--output", type=Path, default=Path("artifacts/cag-prompt-pilot/sanity.json"))
    p_san.set_defaults(handler=run_sanity)

    for cmd_name, handler in (("run", run_arm), ("sweep", run_sweep)):
        p = sub.add_parser(cmd_name)
        p.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
        p.add_argument("--null-mode", choices=("mask_zero", "empty_prompt"), default="mask_zero")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--states", nargs="+", type=int, default=[0, 2])
        p.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2, 5, 6, 7])
        p.add_argument("--horizon", type=int, default=10)
        p.add_argument("--seed", type=int, default=42)
        if cmd_name == "run":
            p.add_argument("--omega", type=float, required=True)
        else:
            p.add_argument("--omegas", nargs="+", type=float, default=[1.0, 0.0, 1.25, 1.5, 2.0])
        p.set_defaults(handler=handler)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
