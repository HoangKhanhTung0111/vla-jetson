"""Run the pinned SmolVLA offline baseline on a CUDA-enabled Jetson."""

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
from hashlib import sha256 as hash_bytes
from importlib import metadata
import json
from pathlib import Path
import resource
from statistics import mean
import subprocess
from time import perf_counter_ns

from . import benchmark_metrics as metrics
from .smolvla_assets import (
    ACTIVATION_EPISODES, ACTIVATION_HASHES, CAMERAS, DATASET_REVISION, EPISODES, REFINEMENT_EPISODES,
    hashed_episode_files, manifest, refinement_files, sha256,
)
from .smolvla_dataset import REFERENCE_EPISODES, load_observations, verify_reference
from .smolvla_runtime import checkpoint_storage, observe_dtypes, profile_stages
from .system_info import collect_report
from .tegrastats import Sampler


def processor_stats(path: Path) -> dict:
    from safetensors.torch import load_file

    stats = {}
    for name, tensor in load_file(path).items():
        feature, statistic = name.rsplit(".", 1)
        stats.setdefault(feature, {})[statistic] = tensor.tolist()
    return stats


def load_policy(assets: Path, dataset_stats: dict | None, dtype):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    model, backbone = assets / "model", assets / "backbone"
    config = PreTrainedConfig.from_pretrained(model)
    config.device = "cuda"
    config.vlm_model_name = str(backbone)
    # The policy checkpoint contains the VLM tensors. Load the complete policy once.
    config.load_vlm_weights = False
    policy = SmolVLAPolicy.from_pretrained(model, config=config, strict=True).to(dtype=dtype).eval()
    # Supply the saved values explicitly so LeRobot does not round-trip them through NumPy.
    normalizer = processor_stats(model / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    unnormalizer = processor_stats(model / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
    if dataset_stats is not None:
        normalizer = unnormalizer = dataset_stats
    preprocessor, postprocessor = make_pre_post_processors(
        config, pretrained_path=str(model),
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": str(backbone)},
            "normalizer_processor": {"stats": normalizer},
        },
        postprocessor_overrides={"unnormalizer_processor": {"stats": unnormalizer}},
    )
    return policy, preprocessor, postprocessor, {
        "input_stat_features": sorted(normalizer), "output_stat_features": sorted(unnormalizer),
    }


def infer(torch, policy, preprocess, postprocess, example, seed: int, record_shapes: bool, autocast_dtype,
          paired_noise: bool = False):
    raw = {"observation.state": torch.tensor(example.state, dtype=torch.float32), "task": example.task}
    for key, rgb in example.frames.items():
        # The Jetson wheel's NumPy bridge targets NumPy 1.x. Pass RGB bytes via the buffer protocol.
        pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).reshape(rgb.shape)
        raw[key] = pixels.permute(2, 0, 1).contiguous().float().div_(255)
    torch.manual_seed(seed)
    policy.reset()
    noise = None
    if paired_noise:
        shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
        noise = policy.model.sample_noise(shape, torch.device("cuda"))
    torch.cuda.synchronize()
    start = perf_counter_ns()
    batch = preprocess(raw)
    torch.cuda.synchronize()
    policy_start = perf_counter_ns()
    autocast = torch.autocast("cuda", dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
    with autocast:
        chunk = policy.predict_action_chunk(batch, noise=noise)
    torch.cuda.synchronize()
    policy_end = perf_counter_ns()
    prediction = postprocess(chunk).detach().cpu()
    end = perf_counter_ns()
    expected = (1, len(example.target), len(example.target[0]))
    if tuple(prediction.shape) != expected or not torch.isfinite(prediction).all().item():
        raise ValueError(f"Expected finite action chunk {expected}, got {tuple(prediction.shape)}")
    result = {
        "episode": example.episode, "frame": example.frame, "seed": seed,
        "policy_ms": (policy_end - policy_start) / 1_000_000,
        "pipeline_ms": (end - start) / 1_000_000,
        "prediction": prediction[0].tolist(), "target": example.target, "state": example.state,
    }
    if noise is not None:
        result["noise_sha256"] = hash_bytes(bytes(noise.view(torch.uint8).flatten().cpu().tolist())).hexdigest()
    if record_shapes:
        result["shapes"] = {
            "raw": {key: list(tensor.shape) for key, tensor in raw.items() if torch.is_tensor(tensor)},
            "policy_input": {key: list(tensor.shape) for key, tensor in batch.items() if torch.is_tensor(tensor)},
            "output": list(prediction.shape),
        }
        result["dtypes"] = {
            "processor_output": {key: str(tensor.dtype) for key, tensor in batch.items() if torch.is_tensor(tensor)},
            "policy_output": str(chunk.dtype), "postprocessor_output": str(prediction.dtype),
        }
    return result


def calibrate_activations(torch, policy, preprocessor, postprocessor, dataset, dtype):
    from .smolvla_ptq import observe_activation_ranges

    if set(ACTIVATION_EPISODES) & set((*EPISODES, *REFERENCE_EPISODES, *REFINEMENT_EPISODES)):
        raise ValueError("Activation episodes must be separate from earlier evaluation and normalization")
    hashes = hashed_episode_files(ACTIVATION_HASHES)
    for name, expected in hashes.items():
        if sha256(dataset / name) != expected:
            raise ValueError(f"Activation calibration asset hash mismatch: {name}")
    _, _, examples = load_observations(dataset, policy.config.chunk_size, 0, 2, ACTIVATION_EPISODES)
    windows = []
    with torch.inference_mode(), observe_activation_ranges(policy) as observed:
        for index, example in enumerate(examples):
            seed = 2718 + index
            trial = infer(torch, policy, preprocessor, postprocessor, example, seed, False, dtype, True)
            windows.append({key: trial[key] for key in ("episode", "frame", "seed", "noise_sha256")})
    layers = {}
    for name, (calls, maximum) in observed.items():
        amax = maximum.item()
        if not 0 <= amax < float("inf"):
            raise RuntimeError(f"Non-finite activation range: {name}")
        layers[name] = {"calls": calls, "amax": amax, "scale": amax / 127 if amax else 1.0}
    return {"data_sha256": hashes, "windows": windows, "layers": layers, "method": "symmetric max-abs INT8"}


def telemetry_summary(samples: list[dict]) -> dict:
    fields = {}
    for key in ("ram_used_mib", "vdd_in_mw", "gpu_temperature_c"):
        readings = [sample[key] for sample in samples if sample[key] is not None]
        if not readings:
            raise RuntimeError(f"No tegrastats readings for {key}")
        fields[key] = {"n": len(readings), "mean": mean(readings), "peak": max(readings)}
    return fields


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This baseline requires a working CUDA-enabled PyTorch")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("CUDA does not report native BF16 support")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    autocast_dtype = dtype if args.precision != "fp32" and not args.native_only else None
    if json.loads((args.assets / "assets.json").read_text(encoding="utf-8")) != manifest():
        raise ValueError("Inputs must match the pinned asset manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    system = collect_report(args.output)
    power_mode = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()
    weights = args.assets / "model/model.safetensors"
    if sha256(weights) != manifest()["model"]["weights_sha256"]:
        raise ValueError("Checkpoint bytes do not match the pinned model")
    episodes = REFINEMENT_EPISODES if args.refinement else EPISODES
    phase45 = None
    if args.phase45_split is not None:
        from .phase45_data import splits, verify_split

        episodes = splits()[args.phase45_split]
        phase45 = {"split": args.phase45_split}
        if args.phase45_split == "heldout":
            freeze = json.loads(args.phase45_freeze.read_text(encoding="utf-8"))
            expected = freeze["heldout_runs"][args.output.name]
            if (expected["plan"] != args.factor_plan
                    or expected["bundle_sha256"] != sha256(args.factor_bundle / "spectra.json")
                    or freeze["episodes"] != list(episodes)):
                raise ValueError("Held-out run differs from the frozen validation decision")
            phase45["freeze_sha256"] = sha256(args.phase45_freeze)
    input_manifest = manifest()
    input_manifest["dataset"]["episodes"] = list(episodes)
    dataset = args.assets / "dataset"
    if phase45 is not None:
        dataset_hashes = verify_split(dataset, args.phase45_split)
    else:
        dataset_hashes = refinement_files() if args.refinement else {}
        for name, expected in dataset_hashes.items():
            if sha256(dataset / name) != expected:
                raise ValueError(f"Evaluation file does not match the pinned SHA-256: {name}")

    reference = None
    normalization = {"mode": "checkpoint"}
    if args.dataset_stats is not None:
        reference = json.loads(args.dataset_stats.read_text(encoding="utf-8"))
        if reference["dataset_revision"] != DATASET_REVISION or set(reference["episodes"]) & set(episodes):
            raise ValueError("Reference statistics must use the pinned revision and separate episodes")
        if set(reference["stats"]) != {"observation.state", "action"}:
            raise ValueError("Reference statistics must include both state and action")
        if args.refinement:
            verify_reference(dataset, reference, episodes)
        normalization = {"mode": "dataset_reference", "reference": reference,
                         "reference_sha256": sha256(args.dataset_stats)}
    policy, preprocess, postprocess, stat_features = load_policy(
        args.assets.resolve(), reference["stats"] if reference is not None else None, dtype,
    )
    normalization.update(stat_features)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    counts: Counter = Counter()
    for parameter in policy.parameters():
        counts[str(parameter.dtype)] += parameter.numel()
    if set(counts) != {str(dtype)}:
        raise RuntimeError(f"Unexpected parameter dtypes: {counts}")
    preparation, activation_calibration, native, factorization = None, None, None, None
    if args.factor_plan is not None:
        from .smolvla_low_rank import install_plan
        from .smolvla_ptq import read_archive

        factorization = install_plan(policy, args.factor_bundle, args.factor_plan, input_manifest["model"]["weights_sha256"])
        if args.load_factor_archive is not None:
            read_archive(policy, args.load_factor_archive, factorization, None)
    if args.quantization is not None:
        from .smolvla_ptq import apply_ptq, read_archive

        if args.quantization == "w8a8-qdq":
            activation_calibration = calibrate_activations(torch, policy, preprocess, postprocess, dataset, dtype)
        preparation = apply_ptq(policy, args.quantization, args.group_size,
                                activation_calibration["layers"] if activation_calibration is not None else None)
        if args.load_archive is not None:
            read_archive(policy, args.load_archive, preparation, activation_calibration)
    if args.native_plan is not None:
        from .native_ptq import NATIVE_PLANS, apply_native

        calibration_layers = None
        if 8 in NATIVE_PLANS[args.native_plan].values():
            prior = json.loads(args.native_calibration.read_text(encoding="utf-8"))
            activation_calibration = prior["phase3"]["activation_calibration"]
            if (prior["assets"] != input_manifest
                    or prior["settings"]["normalization"] != normalization
                    or activation_calibration["data_sha256"] != hashed_episode_files(ACTIVATION_HASHES)
                    or {window["episode"] for window in activation_calibration["windows"]} != set(ACTIVATION_EPISODES)):
                raise ValueError("INT8 calibration must match the validated Phase 3 model, split and normalization")
            calibration_layers = activation_calibration["layers"]
        native = apply_native(policy, args.native_plan, calibration_layers)
        if calibration_layers is not None:
            native["calibration_receipt_sha256"] = sha256(args.native_calibration)
    if args.stage_packed:
        from .native_ptq import stage_dense_weights

        torch.cuda.synchronize()
        staging_start = perf_counter_ns()
        native = stage_dense_weights(policy)
        torch.cuda.synchronize()
        native["staging_ms"] = (perf_counter_ns() - staging_start) / 1_000_000
    info, warmups, measured = load_observations(
        dataset, policy.config.chunk_size, args.warmups, args.per_episode, episodes,
    )
    torch.cuda.empty_cache()
    trials = []
    with torch.inference_mode():
        for index, example in enumerate(warmups):
            infer(torch, policy, preprocess, postprocess, example, args.seed + index, False, autocast_dtype, args.phase3)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        memory_before = torch.cuda.memory_allocated()
        memory_reserved_before = torch.cuda.memory_reserved()
        with Sampler(args.telemetry_ms) as sampler:
            start = perf_counter_ns()
            for index, example in enumerate(measured):
                trials.append(infer(torch, policy, preprocess, postprocess, example,
                                    args.seed + len(warmups) + index, index == 0, autocast_dtype, args.phase3))
                print(f"Measured {index + 1}/{len(measured)} chunks", flush=True)
            end = perf_counter_ns()
        gpu_memory = {
            "allocated_before_bytes": memory_before,
            "reserved_before_bytes": memory_reserved_before,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    samples = sampler.window(start, end)
    profile = []
    with torch.inference_mode():
        with observe_dtypes(torch, policy) as activations:
            if args.cuda_trace_after_timing:
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
            try:
                scope = torch.cuda.nvtx.range("phase35_native_policy_chunk") if args.cuda_trace_after_timing else nullcontext()
                with scope:
                    audit = infer(torch, policy, preprocess, postprocess, measured[0], trials[0]["seed"], True,
                                  autocast_dtype, args.phase3)
            finally:
                if args.cuda_trace_after_timing:
                    torch.cuda.synchronize()
                    torch.cuda.profiler.stop()
        dtype_check = metrics.action_error(audit["prediction"], trials[0]["prediction"])
        for index in range(args.profile_chunks):
            with profile_stages(torch, policy) as (stages, images):
                result = infer(torch, policy, preprocess, postprocess, measured[index], trials[index]["seed"], False, autocast_dtype, args.phase3)
            profile.append({
                "episode": result["episode"], "frame": result["frame"], "stages": stages,
                "vision_cuda_elapsed_ms": [first.elapsed_time(last) for first, last in images],
                "drift_from_unprofiled": metrics.action_error(result["prediction"], trials[index]["prediction"]),
            })
    dimensions = info["features"]["action"]["names"]
    window_ms = (end - start) / 1_000_000
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report = {
        "run_start_utc": started,
        "assets": input_manifest,
        "evaluation_sha256": dataset_hashes,
        "source_sha256": {path.name: sha256(path) for path in Path(__file__).parent.glob("*.py")},
        "settings": {
            "warmups": len(warmups), "iterations": len(trials), "per_episode": args.per_episode,
            "base_seed": args.seed, "batch_size": 1, "precision": args.precision, "tf32": False,
            "cuda_autocast_dtype": str(autocast_dtype) if autocast_dtype is not None else None,
            "flow_steps": policy.config.num_steps, "chunk_size": policy.config.chunk_size,
            "power_mode": power_mode, "telemetry_interval_ms": args.telemetry_ms,
            "camera_mapping": CAMERAS, "dataset_fps": info["fps"],
            "normalization": normalization,
            "action_joint_order": dimensions,
            "warmup_windows": [[row.episode, row.frame] for row in warmups],
        },
        "system": system,
        "versions": {key: metadata.version(key) for key in (
            "lerobot", "torch", "torchvision", "transformers", "numpy", "av", "pyarrow", "safetensors",
        )} | {"torch_cuda": torch.version.cuda, "torch_runtime": torch.__version__},
        "model": {"parameters": sum(counts.values()), "parameters_by_dtype": dict(counts),
                  "checkpoint_bytes": weights.stat().st_size, "storage_by_dtype": checkpoint_storage(weights),
                  "sampled_activation_dtypes": activations, "dtype_probe_drift": dtype_check},
        "timing": {name: metrics.timing([row[key] for row in trials])
                   for name, key in (("policy", "policy_ms"), ("pipeline", "pipeline_ms"))},
        "memory": {"cuda": gpu_memory, "process_peak_rss_bytes": peak_rss},
        "telemetry": telemetry_summary(samples),
        "energy": metrics.rail_energy(samples, window_ms, len(trials)),
        "measured_window_seconds": window_ms / 1000,
        "quality": metrics.quality(trials, dimensions),
        "profile": profile,
        "trials": trials,
    }
    if args.phase3:
        from .smolvla_ptq import profile_materialization, write_archive

        if args.stage_packed:
            archive = {"filename": args.load_archive.name, "bytes": args.load_archive.stat().st_size,
                       "sha256": sha256(args.load_archive)}
        else:
            archive = write_archive(policy, args.output / "policy.pt", factorization or native or preparation,
                                    activation_calibration)
        with torch.inference_mode(), profile_materialization(policy) as events:
            probe = infer(torch, policy, preprocess, postprocess, measured[0], trials[0]["seed"], False, autocast_dtype, True)
        records = [{"layer": name, "reason": reason, "cuda_span_ms": first.elapsed_time(last)}
                   for name, reason, first, last in events]
        report["phase3"] = {
            "preparation": preparation, "activation_calibration": activation_calibration, "archive": archive,
            "materialization": records,
            "probe_drift": metrics.action_error(probe["prediction"], trials[0]["prediction"]),
            "remaining_parameters_by_dtype": dict(Counter({key: sum(p.numel() for p in policy.parameters() if str(p.dtype) == key)
                                                           for key in counts})),
        }
    if native is not None:
        report["phase35"] = native
    if factorization is not None:
        report["phase4"] = factorization | {"archive": archive}
    if phase45 is not None:
        report["phase45"] = phase45
    rows = []
    for row in trials:
        error = metrics.action_error(row["prediction"], row["target"])
        rows.append({key: row[key] for key in ("episode", "frame", "seed", "policy_ms", "pipeline_ms")} | error)
    write_csv(args.output / "trials.csv", rows)
    write_csv(args.output / "tegrastats.csv", samples)
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--dataset-stats", type=Path, help="use separate reference episode statistics")
    parser.add_argument("--refinement", action="store_true", help="score the separate Phase 2.5 episodes")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--native-only", action="store_true", help="diagnose lower-precision execution without autocast")
    parser.add_argument("--profile-chunks", type=int, default=0, help="profile this many chunks after measurement")
    parser.add_argument("--phase3", action="store_true", help="supply and fingerprint paired noise, and archive model state")
    parser.add_argument("--quantization", help="Phase 3 PTQ variant")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--load-archive", type=Path, help="reload a verified Phase 3 packed state before measurement")
    parser.add_argument("--native-plan", help="Phase 3.5 inference-only CUDA kernel plan")
    parser.add_argument("--native-calibration", type=Path, help="validated Phase 3 W8A8 report for native INT8 scales")
    parser.add_argument("--cuda-trace-after-timing", action="store_true", help="capture only the post-timing dtype audit")
    parser.add_argument("--stage-packed", action="store_true", help="restore a packed W8A16 or W4A16 archive to resident FP16")
    parser.add_argument("--factor-plan", help="Phase 4 SVD plan, or fp16 for the control")
    parser.add_argument("--factor-bundle", type=Path, help="directory containing the Phase 4 spectra and cached factors")
    parser.add_argument("--load-factor-archive", type=Path, help="strictly reload a measured Phase 4 policy archive")
    parser.add_argument("--phase45-split", choices=("validation", "heldout"))
    parser.add_argument("--phase45-freeze", type=Path, help="validation decision required for held-out runs")
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--per-episode", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--telemetry-ms", type=int, default=100)
    args = parser.parse_args()
    if min(args.warmups, args.per_episode, args.telemetry_ms) < 1 or args.seed < 0:
        parser.error("warm-ups, windows and telemetry interval must be positive, and seed must be nonnegative")
    episode_count = len(REFINEMENT_EPISODES if args.refinement else EPISODES)
    if not 0 <= args.profile_chunks <= args.per_episode * episode_count:
        parser.error("profile-chunks must be between zero and the number of measured windows")
    if args.phase3 and (not args.refinement or args.dataset_stats is None):
        parser.error("Phase 3 uses the Phase 2.5 evaluation split and normalization receipt")
    if args.quantization is not None:
        from .smolvla_ptq import PLANS

        if args.quantization not in PLANS or not args.phase3 or args.precision != "fp16" or args.native_only:
            parser.error(f"Choose a PTQ plan {tuple(PLANS)} with --phase3 --precision fp16 and autocast")
    if args.group_size < 1 or (args.load_archive is not None and args.quantization is None):
        parser.error("Use a positive group size and supply a PTQ plan when reloading an archive")
    if args.native_plan is not None:
        from .native_ptq import NATIVE_PLANS

        if (args.native_plan not in NATIVE_PLANS or args.quantization is not None or not args.phase3
                or args.precision != "fp16" or args.native_only):
            parser.error(f"Choose a native plan {tuple(NATIVE_PLANS)} with --phase3 --precision fp16 and autocast")
        if 8 in NATIVE_PLANS[args.native_plan].values() and args.native_calibration is None:
            parser.error("The native INT8 path requires a Phase 3 W8A8 calibration receipt")
    if args.stage_packed and (args.load_archive is None or args.quantization not in ("w8a16", "w4a16")):
        parser.error("Startup staging requires a verified W8A16 or W4A16 archive")
    if args.factor_plan is not None:
        if (args.factor_bundle is None or not args.phase3 or args.precision != "fp16" or args.native_only
                or args.quantization is not None or args.native_plan is not None):
            parser.error("Factor plans require --factor-bundle, --phase3 and FP16 autocast with no PTQ variant")
    elif args.factor_bundle is not None or args.load_factor_archive is not None:
        parser.error("Supply a factor plan to use a factor bundle or archive")
    if args.phase45_split and args.factor_plan is None:
        parser.error("Phase 4.5 requires a factor bundle and plan, including for the FP16 control")
    if args.phase45_split and (args.warmups, args.per_episode, args.seed, args.telemetry_ms) != (4, 8, 1729, 100):
        parser.error("Phase 4.5 uses the matched settings of 4 warm-ups, 8 windows, seed 1729 and 100 ms telemetry")
    if (args.phase45_split == "heldout") != (args.phase45_freeze is not None):
        parser.error("Supply a frozen selection only for Phase 4.5 held-out runs")
    run(args)


if __name__ == "__main__":
    main()
