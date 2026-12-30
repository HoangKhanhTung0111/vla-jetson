"""Plan B1 Phase 1 preflight: Qwen2.5-VL-3B-Instruct zero-shot grounding on LIBERO pack.

Runs in WSL ($HOME/.venvs/vla-phase5/bin/python).
Uses ONLY the 256x256 upright RGB image from the frozen pack (no privileged high-res render).
"""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.vp_eval_grounders import (
    apply_ood_image_and_masks,
    extract_target_phrase,
    make_vis_grid,
    mask_metrics,
    summarize_records,
)


def parse_bbox(text: str, img_w: int, img_h: int):
    """Parse Qwen2.5-VL bbox_2d [x1, y1, x2, y2] in input pixel space."""
    m = re.search(r"\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?", text)
    if not m:
        return None
    vals = [float(m.group(i)) for i in range(1, 5)]
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    # Scale back to 256x256 pack coordinates.
    sx, sy = 256.0 / img_w, 256.0 / img_h
    return [vals[0] * sx, vals[1] * sy, vals[2] * sx, vals[3] * sy]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/vp-vla/phase1"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--upscale", type=int, default=512)
    parser.add_argument("--include-ood", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--label", default="qwen25vl-3b")
    args = parser.parse_args()

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    scene_rgb = {}
    scene_masks = {}
    for sid, meta in manifest["scenes"].items():
        bgr = cv2.imread(str(args.pack / meta["upright_png"]))
        scene_rgb[sid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(str(args.pack / meta["masks_npz"])) as npz:
            scene_masks[sid] = {k: npz[k].astype(bool) for k in npz.files}

    print(f"Loading {args.model}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory={0: "4.6GiB", "cpu": "16GiB"},
    ).eval()
    print(f"Loaded on device_map={getattr(model, 'hf_device_map', 'single')}", flush=True)

    cases = list(manifest["cases"])
    if args.include_ood:
        cases += list(manifest["ood_cases"])
    if args.limit > 0:
        cases = cases[: args.limit]

    records = []
    vis_tiles = []
    torch.cuda.reset_peak_memory_stats()

    for idx, case in enumerate(cases):
        sid = case["scene_id"]
        target = case["target"]
        rgb, masks = apply_ood_image_and_masks(scene_rgb[sid], scene_masks[sid], case["ood"])
        query = extract_target_phrase(case["prompt"])

        pil = Image.fromarray(rgb)
        if args.upscale and args.upscale != rgb.shape[0]:
            pil = pil.resize((args.upscale, args.upscale), Image.BICUBIC)
        w, h = pil.size

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {
                        "type": "text",
                        "text": f"Locate the {query} on the table in this image. Return only the bounding box coordinates as JSON: {{\"bbox_2d\": [x1, y1, x2, y2]}}.",
                    },
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[pil], return_tensors="pt", padding=True).to(model.device)
        t0 = perf_counter()
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        ms = (perf_counter() - t0) * 1000.0
        trimmed = gen[:, inputs.input_ids.shape[1] :]
        out_txt = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        box = parse_bbox(out_txt, w, h)
        m = mask_metrics(box, masks[target], masks, target)
        rec = dict(case) | m | {"query": query, "raw_output": out_txt, "latency_ms": round(ms, 2), "box_xyxy": box}
        records.append(rec)

        if idx < 5 or (idx + 1) % 10 == 0:
            print(
                f"  [{idx+1}/{len(cases)}] {case['suite']} {target} ood={case['ood']} "
                f"hit={m['hit_exact']} err={m['landed_on']} {ms:.0f}ms raw={out_txt[:60]}",
                flush=True,
            )

        show = (case["suite"] == "S0" and case["state"] == 0) or (case["suite"] == "S2" and case["state"] == 0) or (case["suite"] == "S2_FREEFORM" and case["state"] == 0 and case.get("prompt_idx") == 1)
        if show:
            tile = rgb.copy()
            contours, _ = cv2.findContours(masks[target].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tile, contours, -1, (0, 255, 255), 1)
            color = (0, 255, 0) if m["hit_exact"] else ((255, 200, 0) if m["hit_8px"] else (255, 50, 50))
            if box is not None:
                cv2.rectangle(tile, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
                cx, cy = m["pred_center"]
                cv2.circle(tile, (cx, cy), 4, color, -1)
            tile = cv2.copyMakeBorder(tile, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            status = "HIT" if m["hit_exact"] else ("8PX" if m["hit_8px"] else f"ERR:{m['landed_on'][:8]}")
            cv2.putText(tile, f"{case['suite']} {target.replace('_1','')[:12]}", (4, 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{status} {query[:18]}", (4, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
            vis_tiles.append(tile)

    make_vis_grid(vis_tiles, args.output / f"vis_{args.label}.png", cols=4)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    suites = {}
    for sname in ("S0", "S2", "S2_FREEFORM", "CANONICAL_10", "OOD"):
        sub = [r for r in records if r["suite"] == sname]
        if sub:
            suites[sname] = summarize_records(sub)
    clean_all = [r for r in records if r["suite"] != "OOD"]
    ood_by_cond = {
        cond: summarize_records([r for r in records if r["suite"] == "OOD" and r["ood"] == cond])
        for cond in manifest["ood_conditions"]
        if any(r["suite"] == "OOD" and r["ood"] == cond for r in records)
    }

    res = {
        "label": args.label,
        "model_id": args.model,
        "upscale": args.upscale,
        "peak_vram_mib": peak_vram,
        "clean_overall": summarize_records(clean_all),
        "suites": suites,
        "ood_by_condition": ood_by_cond,
        "records": records,
    }
    out_json = args.output / "grounder_preflight.json"
    all_results = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    all_results[args.label] = res
    out_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

    print(
        f"RESULT [{args.label}] clean_exact={res['clean_overall']['hit_exact']}/{res['clean_overall']['n']} "
        f"({res['clean_overall']['hit_exact_pct']}%) 8px={res['clean_overall']['hit_8px_pct']}% "
        f"S0={suites.get('S0',{}).get('hit_exact')}/{suites.get('S0',{}).get('n')} "
        f"S2={suites.get('S2',{}).get('hit_exact')}/{suites.get('S2',{}).get('n')} "
        f"FF={suites.get('S2_FREEFORM',{}).get('hit_exact')}/{suites.get('S2_FREEFORM',{}).get('n')} "
        f"C10={suites.get('CANONICAL_10',{}).get('hit_exact')}/{suites.get('CANONICAL_10',{}).get('n')} "
        f"ms={res['clean_overall']['mean_ms']} vram={peak_vram}MiB conf={res['clean_overall']['confusions']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
