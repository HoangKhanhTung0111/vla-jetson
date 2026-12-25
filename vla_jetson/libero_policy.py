"""Run the HuggingFaceVLA LIBERO policy identically on WSL and Jetson."""

from contextlib import nullcontext
from hashlib import sha256
from importlib import metadata
import os
from pathlib import Path
import resource
import subprocess
from time import perf_counter_ns

from .benchmark_metrics import rail_energy
from .libero_assets import BACKBONE_REVISION, MODEL, REVISION, WEIGHTS_SHA, verify_model
from .libero_wire import ACTION_DIM, CAMERAS, HORIZON, PADDED_ACTION_DIM, SIZE, STATE_DIM, validate_prediction
from .smolvla_runtime import checkpoint_storage, observe_dtypes
from .tegrastats import Sampler


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


class FP16Policy:
    def __init__(self, assets: Path, *, tegrastats: bool = False, denoising_steps: int = 10,
                 load_on_cpu: bool = False):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors.torch import load_file

        assets = assets.resolve()
        verify_model(assets)
        if not torch.cuda.is_available():
            raise RuntimeError("The Phase 5 FP16 track requires CUDA")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        config = PreTrainedConfig.from_pretrained(assets / "model", local_files_only=True)
        observed = {key: tuple(value.shape) for key, value in config.input_features.items()}
        if (observed != ({key: (3, SIZE, SIZE) for key in CAMERAS} | {"observation.state": (STATE_DIM,)})
                or tuple(config.action_feature.shape) != (ACTION_DIM,)
                or (config.chunk_size, config.n_action_steps, config.max_action_dim, config.num_steps)
                != (HORIZON, 1, PADDED_ACTION_DIM, 10)):
            raise ValueError("The checkpoint does not match the Phase 5 LIBERO policy contract")
        config.vlm_model_name = str(assets / "backbone")
        if not 1 <= denoising_steps <= 10:
            raise ValueError("The experimental denoising schedule must have 1–10 steps")
        config.num_steps = denoising_steps
        # All backbone tensors are present in the full policy archive. Strict load verifies this.
        config.load_vlm_weights = False
        config.device = "cpu" if load_on_cpu else "cuda"
        policy = SmolVLAPolicy.from_pretrained(
            assets / "model", config=config, local_files_only=True, strict=True,
        ).to(device="cuda", dtype=torch.float16).eval()
        config.device = "cuda"
        raw_stats = load_file(assets / "model/policy_preprocessor_step_5_normalizer_processor.safetensors")
        stats = {}
        for name, width in (("observation.state", STATE_DIM), ("action", ACTION_DIM)):
            mean, std = raw_stats[name + ".mean"], raw_stats[name + ".std"]
            if (tuple(mean.shape) != (width,) or tuple(std.shape) != (width,)
                    or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all()):
                raise ValueError(f"Invalid stored normalization for {name}")
            stats[name] = {"mean": mean.tolist(), "std": std.tolist()}
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, pretrained_path=str(assets / "model"),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(assets / "backbone")},
                                    "normalizer_processor": {"stats": stats}},
            postprocessor_overrides={"unnormalizer_processor": {"stats": stats}},
        )
        self.torch, self.policy = torch, policy
        self.use_tegrastats = tegrastats
        self.monitor = None
        self.calls = 0
        self.probe_dtypes = None
        self.metadata = {
            "protocol": 1, "model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
            "backbone_revision": BACKBONE_REVISION, "storage_dtypes": checkpoint_storage(assets / "model/model.safetensors"),
            "parameter_count": sum(param.numel() for param in policy.parameters()),
            "parameter_dtypes": sorted({str(param.dtype) for param in policy.parameters()}),
            "requested_precision": "fp16_autocast", "normalization": stats,
            "checkpoint_load_device": "cpu" if load_on_cpu else "cuda",
            "action_steps": config.n_action_steps, "denoising_steps": config.num_steps,
            "camera_shape": [3, SIZE, SIZE], "policy_resize": list(config.resize_imgs_with_padding),
            "gpu": torch.cuda.get_device_name(), "gpu_capability": list(torch.cuda.get_device_capability()),
            "cuda": torch.version.cuda, "python": os.sys.version.split()[0],
            "versions": {name: metadata.version(name) for name in ("lerobot", "torch", "transformers", "safetensors")},
        }
        if tegrastats:
            self.metadata["power_mode"] = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=5).strip()

    def health(self):
        return self.metadata | {"observed_dtypes": self.probe_dtypes}

    def start_episode(self):
        if self.monitor is not None:
            raise ValueError("An episode is already being monitored")
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.sampler = Sampler(100).__enter__() if self.use_tegrastats else None
        self.calls = 0
        self.monitor = perf_counter_ns()
        return {"monitoring": True}

    def prepare(self, observation):
        torch = self.torch
        raw = {"task": observation.task, "observation.state": torch.tensor(observation.state, dtype=torch.float32)}
        for name, rgb in zip(CAMERAS, observation.images, strict=True):
            pixels = torch.frombuffer(bytearray(rgb), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
            raw[name] = pixels.permute(2, 0, 1).contiguous().float().div_(255)
        batch = self.preprocess(raw)
        noise = torch.frombuffer(bytearray(observation.noise), dtype=torch.float32).reshape(
            1, HORIZON, PADDED_ACTION_DIM).to("cuda")
        return batch, noise

    def predict(self, observation):
        start = perf_counter_ns()
        torch = self.torch
        with torch.inference_mode():
            batch, noise = self.prepare(observation)
            self.policy.reset()
            torch.cuda.synchronize()
            model_start = perf_counter_ns()
            audit = observe_dtypes(torch, self.policy) if self.probe_dtypes is None else nullcontext()
            with audit as dtypes, torch.autocast("cuda", dtype=torch.float16):
                chunk = self.policy.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            inference_ms = elapsed(model_start)
            post_start = perf_counter_ns()
            actions = self.postprocess(chunk).detach().cpu()
            if tuple(actions.shape) != (1, HORIZON, ACTION_DIM):
                raise ValueError(f"Invalid policy output shape {tuple(actions.shape)}")
            result = {"step": observation.step, "noise_sha256": sha256(observation.noise).hexdigest(),
                      "actions": actions[0].tolist(), "inference_ms": inference_ms,
                      "prepare_ms": (model_start - start) / 1e6, "post_ms": elapsed(post_start)}
            if self.probe_dtypes is None:
                self.probe_dtypes = {"raw_state": "torch.float32", "noise": str(noise.dtype),
                                     "model_output": str(chunk.dtype), "execution_context": "torch.autocast(cuda,float16)",
                                     "denormalized_output": str(actions.dtype), "sampled_modules": dtypes}
        validate_prediction(result, observation)
        self.calls += 1
        return result | {"server_ms": elapsed(start)}

    def stop_episode(self):
        if self.monitor is None:
            raise ValueError("No active episode monitor")
        torch = self.torch
        end = perf_counter_ns()
        duration_ms = (end - self.monitor) / 1e6
        report = {"duration_ms": duration_ms, "prediction_calls": self.calls,
                  "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        if self.sampler is not None:
            self.sampler.__exit__(None, None, None)
            samples = self.sampler.window(self.monitor, end)
            report["tegrastats"] = samples
            if sum(row["vdd_in_mw"] is not None for row in samples) >= 2 and self.calls:
                report["board_energy_estimate"] = rail_energy(samples, duration_ms, self.calls)
        self.monitor = None
        return report
