"""Phase 1 Open-Vocabulary Grounder preflight on real LIBERO images + GT masks.

Runs in WSL ($HOME/.venvs/vla-phase5/bin/python) on RTX 4050.
Evaluates:
  - IDEA-Research/grounding-dino-tiny
  - google/owlv2-base-patch16-ensemble
Supports both extracted object phrase queries and full-prompt queries,
plus optional Plan B candidates (grounding-dino-base, competitive multi-label scoring).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from scripts.eval_ood_robustness import perturb_rgb


_LEAD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:pick\s+up|pick|grab|fetch|bring|take|get|put|move|place)\s+(?:the\s+)?",
    re.IGNORECASE,
)
_TAIL_RE = re.compile(
    r"\s+(?:and\s+(?:place|put|set|drop)\s+(?:it\s+)?(?:in|into|inside|on|onto)\s+.*|to\s+the\s+basket.*|in(?:to|side)?\s+the\s+basket.*|on\s+the\s+.*)\s*$",
    re.IGNORECASE,
)


def extract_target_phrase(prompt: str) -> str:
    """Deterministically extract the target object phrase from a pick-and-place instruction."""
    text = prompt.strip().rstrip(".")
    text = _LEAD_RE.sub("", text)
    text = _TAIL_RE.sub("", text)
    text = re.sub(r"^(?:a|an|the)\s+", "", text.strip(), flags=re.IGNORECASE)
    return text.strip().lower()


def shift_mask_edge(mask: np.ndarray, dy: int = 8, dx: int = 8) -> np.ndarray:
    """Shift a 2D boolean mask identically to perturb_rgb(..., 'shift_8px')."""
    return np.pad(mask, ((dy, 0), (dx, 0)), mode="edge")[: mask.shape[0], : mask.shape[1]]


def mask_metrics(pred_box_xyxy, target_mask: np.ndarray, all_masks: dict[str, np.ndarray], target_name: str):
    """Compute exact mask hit, 8px tolerance hit, center error, IoU, and confusion label."""
    if pred_box_xyxy is None:
        return {"hit_exact": False, "hit_8px": False, "center_err_px": None, "iou": 0.0, "landed_on": "NONE"}

    h, w = target_mask.shape
    x1, y1, x2, y2 = [float(v) for v in pred_box_xyxy]
    cx = int(np.clip(round((x1 + x2) * 0.5), 0, w - 1))
    cy = int(np.clip(round((y1 + y2) * 0.5), 0, h - 1))

    hit_exact = bool(target_mask[cy, cx])

    # Distance from (cx, cy) to target mask and all other masks (for hit_8px tie-break).
    tgt_ys, tgt_xs = np.nonzero(target_mask)
    if len(tgt_xs) == 0:
        return {"hit_exact": False, "hit_8px": False, "center_err_px": None, "iou": 0.0, "landed_on": "EMPTY_GT"}
    gt_cx, gt_cy = float(tgt_xs.mean()), float(tgt_ys.mean())
    center_err = float(np.hypot(((x1 + x2) * 0.5) - gt_cx, ((y1 + y2) * 0.5) - gt_cy))

    dist_map_tgt = ndimage.distance_transform_edt(~target_mask)
    d_tgt = float(dist_map_tgt[cy, cx])

    landed_on = target_name if hit_exact else "BACKGROUND"
    min_other_d = float("inf")
    for oname, omask in all_masks.items():
        if oname == target_name or oname == "basket_1" or not omask.any():
            continue
        if omask[cy, cx] and not hit_exact:
            landed_on = oname
        d_other = float(ndimage.distance_transform_edt(~omask)[cy, cx])
        if d_other < min_other_d:
            min_other_d = d_other
    hit_8px = hit_exact or (d_tgt <= 8.0 and d_tgt <= min_other_d)

    # Box IoU vs GT mask bounding box.
    gx1, gy1, gx2, gy2 = int(tgt_xs.min()), int(tgt_ys.min()), int(tgt_xs.max()), int(tgt_ys.max())
    ix1, iy1 = max(x1, gx1), max(y1, gy1)
    ix2, iy2 = min(x2, gx2), min(y2, gy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_p = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_g = max(0.0, float(gx2 - gx1)) * max(0.0, float(gy2 - gy1))
    iou = float(inter / (area_p + area_g - inter)) if (area_p + area_g - inter) > 0 else 0.0

    return {
        "hit_exact": hit_exact,
        "hit_8px": hit_8px,
        "center_err_px": round(center_err, 2),
        "iou": round(iou, 4),
        "landed_on": landed_on,
        "pred_center": [cx, cy],
        "dist_to_target_px": round(d_tgt, 2),
    }


def apply_ood_image_and_masks(rgb: np.ndarray, masks: dict[str, np.ndarray], ood: str, seed: int = 42):
    if ood == "clean":
        return rgb, masks
    perturbed = perturb_rgb(rgb.tobytes(), ood, seed=seed, step=0, cam_idx=0)
    rgb_out = np.frombuffer(perturbed, dtype=np.uint8).reshape(rgb.shape).copy()
    if ood == "shift_8px":
        masks_out = {k: shift_mask_edge(v, 8, 8) for k, v in masks.items()}
    else:
        masks_out = masks
    return rgb_out, masks_out


class GroundingDINOWrapper:
    def __init__(self, model_id: str, device: str = "cuda"):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.model_id = model_id
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray, query: str):
        pil = Image.fromarray(rgb)
        text = query.strip().lower()
        if not text.endswith("."):
            text += "."
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
        torch.cuda.synchronize()
        t0 = perf_counter()
        outputs = self.model(**inputs)
        torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000.0
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.05,
            text_threshold=0.05,
            target_sizes=[pil.size[::-1]],
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        if len(scores) == 0:
            return None, 0.0, ms
        best = int(np.argmax(scores))
        return boxes[best].tolist(), float(scores[best]), ms


class OWLv2Wrapper:
    def __init__(self, model_id: str, device: str = "cuda", prompt_template: str = "a photo of {}"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.model_id = model_id
        self.device = device
        self.prompt_template = prompt_template
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray, query: str):
        pil = Image.fromarray(rgb)
        text = self.prompt_template.format(query.strip().lower())
        inputs = self.processor(text=[[text]], images=pil, return_tensors="pt").to(self.device)
        torch.cuda.synchronize()
        t0 = perf_counter()
        outputs = self.model(**inputs)
        torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000.0
        target_sizes = torch.tensor([pil.size[::-1]], device=self.device)
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=0.01
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        if len(scores) == 0:
            return None, 0.0, ms
        best = int(np.argmax(scores))
        return boxes[best].tolist(), float(scores[best]), ms


class MultiLabelOWLv2Wrapper:
    """Plan B2: pass all visible object names in one query and pick the highest-scoring box for target."""

    def __init__(self, model_id: str, device: str = "cuda"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.model_id = f"{model_id}#multilabel"
        self.device = device
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray, query: str, candidate_labels: list[str] | None = None):
        pil = Image.fromarray(rgb)
        target_txt = query.strip().lower()
        labels = list(dict.fromkeys([target_txt] + (candidate_labels or [])))
        texts = [f"a photo of {lbl}" for lbl in labels]
        inputs = self.processor(text=[texts], images=pil, return_tensors="pt").to(self.device)
        torch.cuda.synchronize()
        t0 = perf_counter()
        outputs = self.model(**inputs)
        torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000.0
        target_sizes = torch.tensor([pil.size[::-1]], device=self.device)
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=0.01
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        pred_labels = results["labels"].detach().cpu().numpy()
        if len(scores) == 0:
            return None, 0.0, ms
        # Deduplicate spatially: keep only boxes whose highest-scoring label is the target (index 0).
        tgt_idx = [i for i in range(len(scores)) if int(pred_labels[i]) == 0]
        if not tgt_idx:
            return None, 0.0, ms
        best = max(tgt_idx, key=lambda i: float(scores[i]))
        return boxes[best].tolist(), float(scores[best]), ms


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {}
    errs = [r["center_err_px"] for r in records if r["center_err_px"] is not None]
    confusions = Counter(r["landed_on"] for r in records if not r["hit_exact"])
    return {
        "n": n,
        "hit_exact": sum(1 for r in records if r["hit_exact"]),
        "hit_exact_pct": round(100.0 * sum(1 for r in records if r["hit_exact"]) / n, 1),
        "hit_8px": sum(1 for r in records if r["hit_8px"]),
        "hit_8px_pct": round(100.0 * sum(1 for r in records if r["hit_8px"]) / n, 1),
        "mean_center_err_px": round(float(np.mean(errs)), 2) if errs else None,
        "mean_iou": round(float(np.mean([r["iou"] for r in records])), 4),
        "mean_ms": round(float(np.mean([r["latency_ms"] for r in records])), 2),
        "confusions": dict(confusions.most_common(6)),
    }


def make_vis_grid(tiles: list[np.ndarray], out_path: Path, cols: int = 4) -> None:
    if not tiles:
        return
    h, w, c = tiles[0].shape
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * h, cols * w, c), 24, dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, col = divmod(i, cols)
        canvas[r * h : (r + 1) * h, col * w : (col + 1) * w] = t
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def evaluate_model(label: str, wrapper, manifest: dict, pack_dir: Path, query_mode: str, vis_out: Path) -> dict:
    # Load all scenes once.
    scene_rgb = {}
    scene_masks = {}
    for sid, meta in manifest["scenes"].items():
        bgr = cv2.imread(str(pack_dir / meta["upright_png"]))
        scene_rgb[sid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(str(pack_dir / meta["masks_npz"])) as npz:
            scene_masks[sid] = {k: npz[k].astype(bool) for k in npz.files}

    # Warmup
    first_sid = next(iter(scene_rgb))
    if isinstance(wrapper, MultiLabelOWLv2Wrapper):
        wrapper.detect(scene_rgb[first_sid], "alphabet soup", ["cream cheese", "milk"])
    else:
        wrapper.detect(scene_rgb[first_sid], "alphabet soup")

    torch.cuda.reset_peak_memory_stats()
    all_cases = manifest["cases"] + manifest["ood_cases"]
    records = []
    vis_tiles = []

    for idx, case in enumerate(all_cases):
        sid = case["scene_id"]
        target = case["target"]
        rgb, masks = apply_ood_image_and_masks(scene_rgb[sid], scene_masks[sid], case["ood"])
        query = extract_target_phrase(case["prompt"]) if query_mode == "phrase" else case["prompt"]

        if isinstance(wrapper, MultiLabelOWLv2Wrapper):
            cands = [k.replace("_1", "").replace("_", " ") for k in masks.keys() if k != "basket_1"]
            box, score, ms = wrapper.detect(rgb, query, cands)
        else:
            box, score, ms = wrapper.detect(rgb, query)

        m = mask_metrics(box, masks[target], masks, target)
        rec = dict(case) | m | {"query": query, "score": round(score, 4), "latency_ms": round(ms, 2), "box_xyxy": box}
        records.append(rec)

        # Render diagnostic tiles for S0 state 0 (6) + S2 state 0 stock/swap (5) + 1 freeform.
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
            status = "HIT" if m["hit_exact"] else (f"8PX" if m["hit_8px"] else f"ERR:{m['landed_on'][:8]}")
            cv2.putText(tile, f"{case['suite']} {target.replace('_1','')[:12]}", (4, 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{status} s={score:.2f} {query[:16]}", (4, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
            vis_tiles.append(tile)

    make_vis_grid(vis_tiles, vis_out, cols=4)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    suites = {}
    for sname in ("S0", "S2", "S2_FREEFORM", "CANONICAL_10", "OOD"):
        suites[sname] = summarize_records([r for r in records if r["suite"] == sname])
    clean_all = [r for r in records if r["suite"] != "OOD"]
    ood_by_cond = {
        cond: summarize_records([r for r in records if r["suite"] == "OOD" and r["ood"] == cond])
        for cond in manifest["ood_conditions"]
    }
    res = {
        "label": label,
        "model_id": wrapper.model_id,
        "query_mode": query_mode,
        "peak_vram_mib": peak_vram,
        "clean_overall": summarize_records(clean_all),
        "suites": suites,
        "ood_by_condition": ood_by_cond,
        "records": records,
    }
    print(
        f"RESULT [{label}] clean_exact={res['clean_overall']['hit_exact']}/{res['clean_overall']['n']} "
        f"({res['clean_overall']['hit_exact_pct']}%) 8px={res['clean_overall']['hit_8px_pct']}% "
        f"S0={suites['S0']['hit_exact']}/{suites['S0']['n']} S2={suites['S2']['hit_exact']}/{suites['S2']['n']} "
        f"FF={suites['S2_FREEFORM']['hit_exact']}/{suites['S2_FREEFORM']['n']} "
        f"C10={suites['CANONICAL_10']['hit_exact']}/{suites['CANONICAL_10']['n']} "
        f"OOD={suites['OOD']['hit_exact']}/{suites['OOD']['n']} "
        f"ms={res['clean_overall']['mean_ms']} vram={peak_vram}MiB conf={res['clean_overall']['confusions']}",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/vp-vla/phase1"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gdino-tiny", "owlv2-base"],
        choices=["gdino-tiny", "gdino-tiny-full", "gdino-base", "owlv2-base", "owlv2-base-full", "owlv2-multi"],
    )
    args = parser.parse_args()

    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    out_json = args.output / "grounder_preflight.json"
    all_results = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    for key in args.models:
        torch.cuda.empty_cache()
        if key == "gdino-tiny":
            w = GroundingDINOWrapper("IDEA-Research/grounding-dino-tiny")
            qmode = "phrase"
        elif key == "gdino-tiny-full":
            w = GroundingDINOWrapper("IDEA-Research/grounding-dino-tiny")
            qmode = "full"
        elif key == "gdino-base":
            w = GroundingDINOWrapper("IDEA-Research/grounding-dino-base")
            qmode = "phrase"
        elif key == "owlv2-base":
            w = OWLv2Wrapper("google/owlv2-base-patch16-ensemble")
            qmode = "phrase"
        elif key == "owlv2-base-full":
            w = OWLv2Wrapper("google/owlv2-base-patch16-ensemble")
            qmode = "full"
        elif key == "owlv2-multi":
            w = MultiLabelOWLv2Wrapper("google/owlv2-base-patch16-ensemble")
            qmode = "phrase"
        all_results[key] = evaluate_model(key, w, manifest, args.pack, qmode, args.output / f"vis_{key}.png")
        del w
        torch.cuda.empty_cache()
        out_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

    print("PREFLIGHT_SAVED:", str(out_json), flush=True)


if __name__ == "__main__":
    main()
