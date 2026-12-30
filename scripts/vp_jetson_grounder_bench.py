"""Benchmark System 2 VisualPromptGrounder on Jetson Orin NX (standalone or co-resident with C++ server)."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import torch

from scripts.vp_eval_grounders import apply_ood_image_and_masks, mask_metrics
from scripts.vp_eval_memory_grounder import SYNONYM_CHECKS
from scripts.vp_grounder import VisualPromptGrounder


def _proc_rss_mib() -> dict:
    out = {}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="ascii").splitlines():
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM"):
                out[f"{k}_mib"] = round(int(v.split()[0]) / 1024.0, 1)
    return out


def _sys_mem_mib() -> dict:
    info = {}
    mem = Path("/proc/meminfo")
    if mem.exists():
        for line in mem.read_text(encoding="ascii").splitlines():
            parts = line.split()
            if parts[0] in ("MemTotal:", "MemAvailable:", "MemFree:"):
                info[parts[0][:-1]] = round(int(parts[1]) / 1024.0, 1)
        if "MemTotal" in info and "MemAvailable" in info:
            info["MemUsed"] = round(info["MemTotal"] - info["MemAvailable"], 1)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--check-server-url", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    server_health = None
    if args.check_server_url:
        with urlopen(args.check_server_url, timeout=10) as resp:
            server_health = json.loads(resp.read().decode("utf-8"))
        print("CO_RESIDENT_SERVER:", json.dumps({k: server_health.get(k) for k in ("runtime", "denoising_steps", "torch_imported", "cold_load_seconds")}), flush=True)

    mem_before = _sys_mem_mib()
    torch.cuda.reset_peak_memory_stats()
    grounder = VisualPromptGrounder(args.gallery, clip_on_cpu=True)

    # 1) Synonyms check.
    syn_ok = 0
    syn_rows = []
    for phrase, expected in SYNONYM_CHECKS:
        _, routed, score = grounder.route_text(f"pick up the {phrase} and place it in the basket")
        ok = routed == expected
        syn_ok += int(ok)
        syn_rows.append({"phrase": phrase, "expected": expected, "routed": routed, "score": round(score, 4), "ok": ok})

    # 2) Clean (46) + OOD (45) offline benchmark.
    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    scene_rgb, scene_masks = {}, {}
    for sid, meta in manifest["scenes"].items():
        bgr = cv2.imread(str(args.pack / meta["upright_png"]))
        scene_rgb[sid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(str(args.pack / meta["masks_npz"])) as npz:
            scene_masks[sid] = {k: npz[k].astype(bool) for k in npz.files}

    # Warmup
    c0 = manifest["cases"][0]
    grounder.ground(scene_rgb[c0["scene_id"]], c0["prompt"])

    def _run(cases):
        ok_exact, ok_8 = 0, 0
        tot_ms, prop_ms, match_ms = [], [], []
        for c in cases:
            rgb, masks = apply_ood_image_and_masks(scene_rgb[c["scene_id"]], scene_masks[c["scene_id"]], c["ood"])
            res = grounder.ground(rgb, c["prompt"])
            m = mask_metrics(res["box_xyxy"], masks[c["target"]], masks, c["target"])
            ok_exact += int(m["hit_exact"])
            ok_8 += int(m["hit_8px"])
            tot_ms.append(res["total_ms"])
            prop_ms.append(res["prop_ms"])
            match_ms.append(res["match_ms"])
        return {
            "n": len(cases),
            "hit_exact": ok_exact,
            "hit_exact_pct": round(100.0 * ok_exact / len(cases), 1),
            "hit_8px": ok_8,
            "hit_8px_pct": round(100.0 * ok_8 / len(cases), 1),
            "mean_ms": round(float(np.mean(tot_ms)), 1),
            "p95_ms": round(float(np.percentile(tot_ms, 95)), 1),
            "prop_ms_mean": round(float(np.mean(prop_ms)), 1),
            "match_ms_mean": round(float(np.mean(match_ms)), 1),
        }

    clean = _run(manifest["cases"])
    ood = _run(manifest["ood_cases"])
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "co_resident_server": server_health is not None,
        "server_health_excerpt": {k: server_health.get(k) for k in ("runtime", "denoising_steps", "torch_imported")} if server_health else None,
        "synonyms_ok": syn_ok,
        "synonyms_n": len(SYNONYM_CHECKS),
        "synonyms": syn_rows,
        "clean": clean,
        "ood": ood,
        "grounder_rss": _proc_rss_mib(),
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        "sys_mem_before_mib": mem_before,
        "sys_mem_after_mib": _sys_mem_mib(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GROUNDER_JETSON_DONE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
