"""Merge a LeRobot pi0.5 PEFT LoRA adapter directly into a vla.cpp pi05 GGUF."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import gguf
import numpy as np
from safetensors import safe_open


EXPERT_RE = re.compile(
    r"^base_model\.model\.model\.paligemma_with_expert\.gemma_expert\.model\.layers\.(\d+)\.self_attn\.(q|v)_proj$"
)
DIRECT_MAP = {
    "base_model.model.model.action_in_proj": "action_in_proj.weight",
    "base_model.model.model.action_out_proj": "action_out_proj.weight",
    "base_model.model.model.action_time_mlp_in": "time_mlp_in.weight",
    "base_model.model.model.action_time_mlp_out": "time_mlp_out.weight",
    "base_model.model.model.time_mlp_in": "time_mlp_in.weight",
    "base_model.model.model.time_mlp_out": "time_mlp_out.weight",
}
STAT_MAP = {
    "state_mean": ("pre", "observation.state.mean", 8),
    "state_std": ("pre", "observation.state.std", 8),
    "state_q01": ("pre", "observation.state.q01", 8),
    "state_q99": ("pre", "observation.state.q99", 8),
    "action_mean": ("post", "action.mean", 7),
    "action_std": ("post", "action.std", 7),
    "action_q01": ("post", "action.q01", 7),
    "action_q99": ("post", "action.q99", 7),
}


def map_lora_prefix(prefix: str) -> str:
    if prefix in DIRECT_MAP:
        return DIRECT_MAP[prefix]
    match = EXPERT_RE.match(prefix)
    if match:
        layer, proj = match.groups()
        return f"aex.blk.{layer}.attn_{proj}.weight"
    raise ValueError(f"Unmapped LoRA module prefix: {prefix}")


def copy_kv(reader: gguf.GGUFReader, writer: gguf.GGUFWriter) -> None:
    for key, field in reader.fields.items():
        if key in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        val_type = field.types[0]
        if val_type == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[1]
            arr = field.contents()
            writer.add_array(key, arr)
            _ = sub_type
        elif val_type == gguf.GGUFValueType.STRING:
            writer.add_string(key, field.contents())
        elif val_type == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.contents()))
        elif val_type == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.contents()))
        elif val_type == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.contents()))
        elif val_type == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.contents()))
        elif val_type == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(field.contents()))
        else:
            raise ValueError(f"Unsupported KV type {val_type} for key {key}")


def to_f32_2d(tensor) -> np.ndarray:
    shape = tuple(int(x) for x in tensor.shape[::-1])
    if len(shape) != 2:
        raise ValueError(f"Expected 2D tensor for {tensor.name}, got shape {shape}")
    if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.asarray(tensor.data, dtype=np.float32).reshape(shape).copy()
    if tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
        u16 = np.ascontiguousarray(tensor.data).view(np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape).copy()
    raise ValueError(f"Cannot merge LoRA into non-float tensor {tensor.name} ({tensor.tensor_type.name})")


def f32_to_bf16_nearest_even(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-gguf", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--out-gguf", type=Path, required=True)
    args = ap.parse_args()

    if args.out_gguf.exists():
        raise FileExistsError(f"Refusing to overwrite existing {args.out_gguf}")

    cfg = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("base_model_name_or_path") != "lerobot/pi05_libero_base":
        raise ValueError(f"Unexpected base model: {cfg.get('base_model_name_or_path')}")
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("fan_in_fan_out"):
        raise ValueError(f"Unsupported LoRA configuration: {cfg}")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])

    pairs: dict[str, dict[str, np.ndarray]] = {}
    with safe_open(str(args.adapter_dir / "adapter_model.safetensors"), framework="numpy") as f:
        for key in sorted(f.keys()):
            if key.endswith(".lora_A.weight"):
                prefix, side = key[: -len(".lora_A.weight")], "A"
            elif key.endswith(".lora_B.weight"):
                prefix, side = key[: -len(".lora_B.weight")], "B"
            else:
                raise ValueError(f"Unexpected adapter tensor key: {key}")
            pairs.setdefault(prefix, {})[side] = np.asarray(f.get_tensor(key), dtype=np.float32)

    deltas: dict[str, np.ndarray] = {}
    for prefix, ab in pairs.items():
        if set(ab.keys()) != {"A", "B"}:
            raise ValueError(f"Incomplete LoRA pair for {prefix}: {list(ab.keys())}")
        gguf_name = map_lora_prefix(prefix)
        if gguf_name in deltas:
            raise ValueError(f"Duplicate GGUF target {gguf_name}")
        delta = scale * (ab["B"] @ ab["A"])
        if not np.isfinite(delta).all() or float(np.abs(delta).max()) == 0.0:
            raise ValueError(f"Invalid delta for {gguf_name}")
        deltas[gguf_name] = delta

    pre_path = args.adapter_dir / "policy_preprocessor_step_2_normalizer_processor.safetensors"
    post_path = args.adapter_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    new_stats: dict[str, np.ndarray] = {}
    with safe_open(str(pre_path), framework="numpy") as f_pre, safe_open(str(post_path), framework="numpy") as f_post:
        sources = {"pre": f_pre, "post": f_post}
        for gguf_name, (src_tag, key, width) in STAT_MAP.items():
            arr = np.asarray(sources[src_tag].get_tensor(key), dtype=np.float32).reshape(-1)[:width].copy()
            if arr.shape != (width,) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid stat {gguf_name} from {key}: {arr}")
            new_stats[gguf_name] = arr

    reader = gguf.GGUFReader(str(args.base_gguf))
    arch = reader.fields["general.architecture"].contents()
    if arch != "pi05":
        raise ValueError(f"Expected pi05 GGUF, got {arch}")
    tensor_names = {t.name for t in reader.tensors}
    missing = sorted((set(deltas) | set(new_stats)) - tensor_names)
    if missing:
        raise ValueError(f"Targets missing from base GGUF: {missing}")

    writer = gguf.GGUFWriter(str(args.out_gguf), arch)
    copy_kv(reader, writer)

    expected_merged: dict[str, tuple[np.ndarray, gguf.GGMLQuantizationType]] = {}
    max_delta_abs = 0.0
    stats_diff: dict[str, float] = {}
    for t in reader.tensors:
        if t.name in deltas:
            base = to_f32_2d(t)
            delta = deltas[t.name]
            if base.shape != delta.shape:
                raise ValueError(f"Shape mismatch for {t.name}: base={base.shape} delta={delta.shape}")
            merged = base + delta
            if not np.isfinite(merged).all():
                raise ValueError(f"Non-finite merged tensor: {t.name}")
            max_delta_abs = max(max_delta_abs, float(np.abs(delta).max()))
            if t.tensor_type == gguf.GGMLQuantizationType.F32:
                writer.add_tensor(t.name, merged, raw_dtype=gguf.GGMLQuantizationType.F32)
            else:
                writer.add_tensor(t.name, f32_to_bf16_nearest_even(merged), raw_dtype=gguf.GGMLQuantizationType.BF16)
            expected_merged[t.name] = (merged, t.tensor_type)
        elif t.name in new_stats:
            old = np.asarray(t.data, dtype=np.float32).reshape(-1)
            upd = new_stats[t.name]
            if old.shape != upd.shape:
                raise ValueError(f"Stat shape mismatch for {t.name}: {old.shape} vs {upd.shape}")
            stats_diff[t.name] = float(np.abs(upd - old).max())
            writer.add_tensor(t.name, upd, raw_dtype=gguf.GGMLQuantizationType.F32)
            expected_merged[t.name] = (upd, gguf.GGMLQuantizationType.F32)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Post-write readback verification.
    check = gguf.GGUFReader(str(args.out_gguf))
    checked = 0
    for t in check.tensors:
        if t.name in expected_merged:
            exp, dt = expected_merged[t.name]
            if t.name in new_stats:
                got = np.asarray(t.data, dtype=np.float32).reshape(-1)
                tol = 1e-6
            else:
                got = to_f32_2d(t)
                tol = 1e-5 if dt == gguf.GGMLQuantizationType.F32 else 1e-2
            err = float(np.abs(got - exp).max())
            if err > tol:
                raise RuntimeError(f"Verification failed for {t.name}: max_err={err} > tol={tol}")
            checked += 1

    summary = {
        "base_gguf": str(args.base_gguf),
        "adapter_dir": str(args.adapter_dir),
        "out_gguf": str(args.out_gguf),
        "scale": scale,
        "merged_lora_tensors": len(deltas),
        "updated_stat_tensors": len(new_stats),
        "verified_tensors": checked,
        "max_delta_abs": max_delta_abs,
        "stats_max_abs_diff": stats_diff,
        "out_bytes": args.out_gguf.stat().st_size,
        "out_sha256": sha256_file(args.out_gguf),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
