"""Phase 1B: Class-Agnostic Object Proposals + Zero-Shot SigLIP vs 1-Shot Visual Memory.

Strictly held-out 1-shot reference gallery captured from libero_object task_id=0..9, state=5
(disjoint from all test states 0, 2, 4 in artifacts/vp-vla/phase1/pack/).
NO ground-truth boxes are used at test time.
"""

import argparse
import json
from pathlib import Path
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

GENERIC_OWLV2_QUERIES = ["a bottle", "a can", "a box", "a carton", "a jar", "a food package", "a basket"]
GENERIC_GDINO_QUERY = "bottle. can. box. carton. jar. container. basket."
SYNONYM_CHECKS = [
    ("red pasta sauce can", "tomato sauce"),
    ("dairy carton", "milk"),
    ("yellow butter stick", "butter"),
    ("ranch bottle", "salad dressing"),
    ("soup tin", "alphabet soup"),
]


def crop_with_pad(rgb: np.ndarray, box_xyxy, pad: int = 4) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return rgb
    return rgb[y1:y2, x1:x2]


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return float(inter / u) if u > 0 else 0.0


def nms_boxes(boxes: list, scores: list[float], labels: list[str], iou_thr: float = 0.45):
    order = np.argsort(scores)[::-1]
    keep = []
    for idx in order:
        cand = boxes[idx]
        if any(box_iou(cand, boxes[k]) > iou_thr for k in keep):
            continue
        keep.append(int(idx))
    return [(boxes[k], float(scores[k]), labels[k]) for k in keep]


def cmd_capture_gallery(args: argparse.Namespace) -> None:
    from scripts.vp_benchmark_contract import render_agentview_and_masks
    from vla_jetson.libero_rollout import make_env
    from vla_jetson.libero_wire import SIZE

    out = args.gallery
    out.mkdir(parents=True, exist_ok=True)
    items = []
    tiles = []

    for tid in range(10):
        env, _ = make_env("libero_object", task_id=tid, init_state=args.state)
        try:
            env.reset(seed=42 + args.state)
            native = env._env.env
            _, goal_obj, _ = native.parsed_problem["goal_state"][0]
            rendered = render_agentview_and_masks(env, SIZE, SIZE)
            info = rendered["objects"][goal_obj]
            raw_mask = rendered["masks"][goal_obj].astype(np.uint8)
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
            if n_lbl > 1:
                best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                x, y, bw, bh = [int(stats[best_lbl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
                bbox = [x, y, x + bw - 1, y + bh - 1]
                px_cnt = int(stats[best_lbl, cv2.CC_STAT_AREA])
            else:
                bbox = info["bbox_xyxy"]
                px_cnt = info["pixel_count"]
            crop = crop_with_pad(rendered["mj_rgb"], bbox, pad=3)
            sku = goal_obj[:-2] if goal_obj.endswith("_1") else goal_obj
            crop_file = f"{tid:02d}_{sku}.png"
            cv2.imwrite(str(out / crop_file), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            items.append({
                "task_id": tid,
                "state": args.state,
                "object_name": goal_obj,
                "sku": sku,
                "sku_text": sku.replace("_", " "),
                "crop_file": crop_file,
                "bbox_xyxy": bbox,
                "pixel_count": info["pixel_count"],
            })
            vis = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC)
            vis = cv2.copyMakeBorder(vis, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(vis, sku[:13], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(vis)
            print(f"GALLERY {tid}: {sku} box={bbox} px={info['pixel_count']}", flush=True)
        finally:
            env.close()

    (out / "gallery.json").write_text(json.dumps({"state": args.state, "items": items}, indent=2) + "\n", encoding="utf-8")
    make_vis_grid(tiles, out / "gallery_grid.png", cols=5)
    print("GALLERY_DONE:", len(items), flush=True)


def filter_table_proposals(raw_items, max_area: float = 2200.0, min_cy: float = 85.0):
    filtered = []
    for box, score, label in raw_items:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        area = w * h
        cy = 0.5 * (y1 + y2)
        if "basket" in label.lower():
            continue
        if area > max_area or area < 35.0 or cy < min_cy:
            continue
        if w > 80 or h > 110:
            continue
        filtered.append((box, score, label))
    return filtered


class OWLv2Proposer:
    def __init__(self, model_id: str = "google/owlv2-base-patch16-ensemble", score_thr: float = 0.05):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.name = "owlv2-generic"
        self.score_thr = score_thr
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to("cuda").eval()

    @torch.inference_mode()
    def propose(self, rgb: np.ndarray):
        pil = Image.fromarray(rgb)
        inputs = self.processor(text=[GENERIC_OWLV2_QUERIES], images=pil, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = perf_counter()
        outputs = self.model(**inputs)
        torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000.0
        target_sizes = torch.tensor([pil.size[::-1]], device="cuda")
        res = self.processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=self.score_thr
        )[0]
        boxes = res["boxes"].detach().cpu().numpy().tolist()
        scores = res["scores"].detach().cpu().numpy().tolist()
        labels = [GENERIC_OWLV2_QUERIES[int(i)] for i in res["labels"].detach().cpu().numpy().tolist()]
        kept = nms_boxes(boxes, scores, labels, iou_thr=0.45)
        kept = filter_table_proposals(kept)
        return kept, ms


class GDINOProposer:
    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-tiny", score_thr: float = 0.20):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = "gdino-tiny-generic"
        self.score_thr = score_thr
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to("cuda").eval()

    @torch.inference_mode()
    def propose(self, rgb: np.ndarray):
        pil = Image.fromarray(rgb)
        inputs = self.processor(images=pil, text=GENERIC_GDINO_QUERY, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = perf_counter()
        outputs = self.model(**inputs)
        torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000.0
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.score_thr, text_threshold=0.18, target_sizes=[pil.size[::-1]]
        )[0]
        boxes = res["boxes"].detach().cpu().numpy().tolist()
        scores = res["scores"].detach().cpu().numpy().tolist()
        labels = [str(x) for x in res.get("text_labels", res.get("labels", ["object"] * len(boxes)))]
        kept = nms_boxes(boxes, scores, labels, iou_thr=0.45)
        kept = filter_table_proposals(kept)
        return kept, ms


def proposal_recall(proposals_by_key: dict, cases: list[dict], scene_rgb: dict, scene_masks: dict):
    hit = 0
    hit8 = 0
    counts = []
    for case in cases:
        key = (case["scene_id"], case["ood"])
        props = proposals_by_key[key]
        counts.append(len(props))
        _, masks = apply_ood_image_and_masks(scene_rgb[case["scene_id"]], scene_masks[case["scene_id"]], case["ood"])
        tmask = masks[case["target"]]
        any_exact = False
        any_8 = False
        for box, _, _ in props:
            m = mask_metrics(box, tmask, masks, case["target"])
            if m["hit_exact"]:
                any_exact = True
            if m["hit_8px"]:
                any_8 = True
        hit += int(any_exact)
        hit8 += int(any_8)
    n = len(cases)
    return {
        "n": n,
        "recall_exact": hit,
        "recall_exact_pct": round(100.0 * hit / n, 1),
        "recall_8px": hit8,
        "recall_8px_pct": round(100.0 * hit8 / n, 1),
        "mean_proposals": round(float(np.mean(counts)), 2),
    }


def load_gallery_crops(gallery_dir: Path):
    meta = json.loads((gallery_dir / "gallery.json").read_text(encoding="utf-8"))
    items = []
    for item in meta["items"]:
        bgr = cv2.imread(str(gallery_dir / item["crop_file"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        items.append(item | {"rgb": rgb})
    return items


class CLIPEncoder:
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPProcessor

        self.model_id = model_id
        self.processor = CLIPProcessor.from_pretrained(model_id)
        try:
            self.model = CLIPModel.from_pretrained(model_id, use_safetensors=True).to("cuda").eval()
        except Exception:
            if model_id == "openai/clip-vit-base-patch32":
                self.model = CLIPModel.from_pretrained(model_id, revision="refs/pr/66", use_safetensors=True).to("cuda").eval()
            else:
                self.model = CLIPModel.from_pretrained(model_id).to("cuda").eval()

    @torch.inference_mode()
    def encode_images(self, rgbs: list[np.ndarray]) -> np.ndarray:
        pils = [Image.fromarray(r) for r in rgbs]
        inputs = self.processor(images=pils, return_tensors="pt").to("cuda")
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feats.detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, padding=True, return_tensors="pt").to("cuda")
        feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feats.detach().cpu().numpy().astype(np.float32)


class SigLIPEncoder:
    def __init__(self, model_id: str = "google/siglip-base-patch16-224"):
        from transformers import AutoModel, AutoProcessor

        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to("cuda").eval()

    @torch.inference_mode()
    def encode_images(self, rgbs: list[np.ndarray]) -> np.ndarray:
        pils = [Image.fromarray(r) for r in rgbs]
        inputs = self.processor(images=pils, return_tensors="pt").to("cuda")
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feats.detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, padding="max_length", return_tensors="pt").to("cuda")
        feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feats.detach().cpu().numpy().astype(np.float32)


class DINOv2Encoder:
    def __init__(self, model_id: str = "facebook/dinov2-small"):
        from transformers import AutoImageProcessor, AutoModel

        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to("cuda").eval()

    @torch.inference_mode()
    def encode_images(self, rgbs: list[np.ndarray]) -> np.ndarray:
        pils = [Image.fromarray(r) for r in rgbs]
        inputs = self.processor(images=pils, return_tensors="pt").to("cuda")
        out = self.model(**inputs)
        # CLS + mean patch pooling improves small-object SKU matching.
        cls = out.last_hidden_state[:, 0]
        mean_p = out.last_hidden_state[:, 1:].mean(dim=1)
        feat = torch.cat([cls, mean_p], dim=-1)
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feat.detach().cpu().numpy().astype(np.float32)


def zscore_select(sim_matrix: np.ndarray, sku_idx: int) -> int:
    """Given [N_props, N_skus] similarities, column-wise z-score prevents one object hijacking every SKU."""
    mu = sim_matrix.mean(axis=0, keepdims=True)
    sd = sim_matrix.std(axis=0, keepdims=True) + 1e-6
    z = (sim_matrix - mu) / sd
    # Subtract row max among OTHER SKUs (margin competition) if enough props exist.
    other = np.delete(z, sku_idx, axis=1)
    score = z[:, sku_idx] - 0.5 * other.max(axis=1)
    return int(np.argmax(score))


def eval_variant(label, all_cases, proposals_by_key, prop_ms_by_key, scene_rgb, scene_masks, score_fn, vis_out: Path | None = None):
    records = []
    vis_tiles = []
    for case in all_cases:
        key = (case["scene_id"], case["ood"])
        rgb, masks = apply_ood_image_and_masks(scene_rgb[case["scene_id"]], scene_masks[case["scene_id"]], case["ood"])
        props = proposals_by_key[key]
        query = extract_target_phrase(case["prompt"])
        t0 = perf_counter()
        best_box, best_score, extra = score_fn(key, rgb, props, query)
        cls_ms = (perf_counter() - t0) * 1000.0
        total_ms = prop_ms_by_key[key] + cls_ms
        m = mask_metrics(best_box, masks[case["target"]], masks, case["target"])
        rec = dict(case) | m | {"query": query, "score": round(float(best_score), 4), "latency_ms": round(total_ms, 2), "box_xyxy": best_box} | extra
        records.append(rec)

        show = (case["suite"] == "S0" and case["state"] == 0) or (case["suite"] == "S2" and case["state"] == 0) or (case["suite"] == "S2_FREEFORM" and case["state"] == 0 and case.get("prompt_idx") == 1)
        if vis_out is not None and show:
            tile = rgb.copy()
            for pbox, _, _ in props:
                cv2.rectangle(tile, (int(pbox[0]), int(pbox[1])), (int(pbox[2]), int(pbox[3])), (140, 140, 140), 1)
            contours, _ = cv2.findContours(masks[case["target"]].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tile, contours, -1, (0, 255, 255), 1)
            color = (0, 255, 0) if m["hit_exact"] else ((255, 200, 0) if m["hit_8px"] else (255, 50, 50))
            if best_box is not None:
                cv2.rectangle(tile, (int(best_box[0]), int(best_box[1])), (int(best_box[2]), int(best_box[3])), color, 2)
                cx, cy = m["pred_center"]
                cv2.circle(tile, (cx, cy), 4, color, -1)
            tile = cv2.copyMakeBorder(tile, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            status = "HIT" if m["hit_exact"] else ("8PX" if m["hit_8px"] else f"ERR:{m['landed_on'][:8]}")
            cv2.putText(tile, f"{case['suite']} {case['target'].replace('_1','')[:12]}", (4, 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{status} s={best_score:.2f} ->{extra.get('routed_sku','')[:8]}", (4, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.31, color, 1, cv2.LINE_AA)
            vis_tiles.append(tile)

    if vis_out is not None:
        make_vis_grid(vis_tiles, vis_out, cols=4)

    suites = {s: summarize_records([r for r in records if r["suite"] == s]) for s in ("S0", "S2", "S2_FREEFORM", "CANONICAL_10", "OOD")}
    clean = [r for r in records if r["suite"] != "OOD"]
    ood_by_cond = {
        cond: summarize_records([r for r in records if r["suite"] == "OOD" and r["ood"] == cond])
        for cond in sorted({r["ood"] for r in records if r["suite"] == "OOD"})
    }
    res = {
        "label": label,
        "clean_overall": summarize_records(clean),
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
        f"OOD={suites['OOD']['hit_exact']}/{suites['OOD']['n']} ({suites['OOD']['hit_exact_pct']}%) "
        f"ms={res['clean_overall']['mean_ms']} conf={res['clean_overall']['confusions']}",
        flush=True,
    )
    return res


def cmd_eval(args: argparse.Namespace) -> None:
    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    gallery = load_gallery_crops(args.gallery)
    sku_names = [g["sku_text"] for g in gallery]

    scene_rgb = {}
    scene_masks = {}
    for sid, meta in manifest["scenes"].items():
        bgr = cv2.imread(str(args.pack / meta["upright_png"]))
        scene_rgb[sid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(str(args.pack / meta["masks_npz"])) as npz:
            scene_masks[sid] = {k: npz[k].astype(bool) for k in npz.files}

    all_cases = manifest["cases"] + manifest["ood_cases"]
    unique_keys = sorted({(c["scene_id"], c["ood"]) for c in all_cases})

    # Step 2: Benchmark both class-agnostic proposers.
    proposer_reports = {}
    best_props = None
    best_prop_ms = None
    best_score = -1.0
    for proposer_cls in (OWLv2Proposer, GDINOProposer):
        torch.cuda.empty_cache()
        proposer = proposer_cls()
        # Warmup
        proposer.propose(scene_rgb[unique_keys[0][0]])
        props_map = {}
        ms_map = {}
        for sid, ood in unique_keys:
            rgb, _ = apply_ood_image_and_masks(scene_rgb[sid], scene_masks[sid], ood)
            p, ms = proposer.propose(rgb)
            props_map[(sid, ood)] = p
            ms_map[(sid, ood)] = ms
        rec_clean = proposal_recall(props_map, manifest["cases"], scene_rgb, scene_masks)
        rec_ood = proposal_recall(props_map, manifest["ood_cases"], scene_rgb, scene_masks)
        proposer_reports[proposer.name] = {"clean": rec_clean, "ood": rec_ood, "mean_ms": round(float(np.mean(list(ms_map.values()))), 2)}
        print(f"PROPOSER [{proposer.name}] clean_recall={rec_clean['recall_exact']}/{rec_clean['n']} ({rec_clean['recall_exact_pct']}%) ood_recall={rec_ood['recall_exact']}/{rec_ood['n']} ({rec_ood['recall_exact_pct']}%) mean_props={rec_clean['mean_proposals']} ms={proposer_reports[proposer.name]['mean_ms']}", flush=True)
        if rec_clean["recall_exact_pct"] + 0.5 * rec_ood["recall_exact_pct"] > best_score:
            best_score = rec_clean["recall_exact_pct"] + 0.5 * rec_ood["recall_exact_pct"]
            best_props = props_map
            best_prop_ms = ms_map
            best_prop_name = proposer.name
        del proposer
        torch.cuda.empty_cache()

    print(f"SELECTED_PROPOSER: {best_prop_name}", flush=True)

    # Step 3: Load text-vision encoder (SigLIP if sentencepiece installed, else CLIP zero-install).
    try:
        import sentencepiece  # noqa: F401
        vlm_enc = SigLIPEncoder()
        enc_tag = "siglip"
    except ImportError:
        vlm_enc = CLIPEncoder("openai/clip-vit-base-patch32")
        enc_tag = "clip-b32"
    print(f"LOADED_VLM_ENCODER: {enc_tag} ({vlm_enc.model_id})", flush=True)
    sku_text_embs = vlm_enc.encode_texts([f"a photo of {s}" for s in sku_names])
    sku_img_embs = vlm_enc.encode_images([g["rgb"] for g in gallery])

    # Check unseen freeform synonym routing.
    syn_results = []
    for phrase, expected in SYNONYM_CHECKS:
        q_emb = vlm_enc.encode_texts([f"a photo of {phrase}"])[0]
        sims = sku_text_embs @ q_emb
        pred = sku_names[int(np.argmax(sims))]
        syn_results.append({"phrase": phrase, "expected": expected, "predicted": pred, "ok": pred == expected, "score": round(float(sims.max()), 4)})
    print("SYNONYM_ROUTING:", json.dumps(syn_results), flush=True)

    # Pre-encode all proposed crops once per unique (scene_id, ood) key.
    siglip_crop_embs = {}
    siglip_crop_ms = {}
    for sid, ood in unique_keys:
        rgb, _ = apply_ood_image_and_masks(scene_rgb[sid], scene_masks[sid], ood)
        props = best_props[(sid, ood)]
        if props:
            crops = [crop_with_pad(rgb, b, pad=3) for b, _, _ in props]
            torch.cuda.synchronize()
            t0 = perf_counter()
            siglip_crop_embs[(sid, ood)] = vlm_enc.encode_images(crops)
            torch.cuda.synchronize()
            siglip_crop_ms[(sid, ood)] = (perf_counter() - t0) * 1000.0
        else:
            siglip_crop_embs[(sid, ood)] = np.zeros((0, sku_img_embs.shape[1]), dtype=np.float32)
            siglip_crop_ms[(sid, ood)] = 0.0

    q_emb_cache = {}
    def get_q_emb(q):
        if q not in q_emb_cache:
            q_emb_cache[q] = vlm_enc.encode_texts([f"a photo of {q}"])[0]
        return q_emb_cache[q]

    def route_sku(q):
        sims = sku_text_embs @ get_q_emb(q)
        idx = int(np.argmax(sims))
        return idx, sku_names[idx]

    # Option B: Zero-Shot SigLIP text-to-crop
    def score_siglip_zs(key, rgb, props, q):
        if not props:
            return None, 0.0, {}
        sims = siglip_crop_embs[key] @ get_q_emb(q)
        bi = int(np.argmax(sims))
        return props[bi][0], float(sims[bi]), {"routed_sku": q[:10]}

    # Option A1: 1-Shot SigLIP direct argmax
    def score_siglip_1s_raw(key, rgb, props, q):
        if not props:
            return None, 0.0, {}
        s_idx, s_name = route_sku(q)
        sims = siglip_crop_embs[key] @ sku_img_embs[s_idx]
        bi = int(np.argmax(sims))
        return props[bi][0], float(sims[bi]), {"routed_sku": s_name}

    # Option A1-z: 1-Shot SigLIP cross-SKU margin competition
    def score_siglip_1s_z(key, rgb, props, q):
        if not props:
            return None, 0.0, {}
        s_idx, s_name = route_sku(q)
        sim_mat = siglip_crop_embs[key] @ sku_img_embs.T
        bi = zscore_select(sim_mat, s_idx) if len(props) >= 2 else int(np.argmax(sim_mat[:, s_idx]))
        return props[bi][0], float(sim_mat[bi, s_idx]), {"routed_sku": s_name}

    # Merge prop + crop encoding latency for fair end-to-end timing.
    eff_ms_siglip = {k: best_prop_ms[k] + siglip_crop_ms[k] for k in unique_keys}

    results = {}
    results[f"prop+{enc_tag}-zs"] = eval_variant(f"prop+{enc_tag}-zs", all_cases, best_props, eff_ms_siglip, scene_rgb, scene_masks, score_siglip_zs)
    results[f"prop+{enc_tag}-1shot-raw"] = eval_variant(f"prop+{enc_tag}-1shot-raw", all_cases, best_props, eff_ms_siglip, scene_rgb, scene_masks, score_siglip_1s_raw)
    results[f"prop+{enc_tag}-1shot-z"] = eval_variant(f"prop+{enc_tag}-1shot-z", all_cases, best_props, eff_ms_siglip, scene_rgb, scene_masks, score_siglip_1s_z)
    siglip_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    del vlm_enc
    torch.cuda.empty_cache()

    # Option A2: DINOv2-small 1-Shot (with SigLIP text router already cached in route_sku!)
    dino = DINOv2Encoder()
    torch.cuda.reset_peak_memory_stats()
    dino_img_embs = dino.encode_images([g["rgb"] for g in gallery])
    dino_crop_embs = {}
    dino_crop_ms = {}
    for sid, ood in unique_keys:
        rgb, _ = apply_ood_image_and_masks(scene_rgb[sid], scene_masks[sid], ood)
        props = best_props[(sid, ood)]
        if props:
            crops = [crop_with_pad(rgb, b, pad=3) for b, _, _ in props]
            torch.cuda.synchronize()
            t0 = perf_counter()
            dino_crop_embs[(sid, ood)] = dino.encode_images(crops)
            torch.cuda.synchronize()
            dino_crop_ms[(sid, ood)] = (perf_counter() - t0) * 1000.0
        else:
            dino_crop_embs[(sid, ood)] = np.zeros((0, dino_img_embs.shape[1]), dtype=np.float32)
            dino_crop_ms[(sid, ood)] = 0.0
    eff_ms_dino = {k: best_prop_ms[k] + dino_crop_ms[k] for k in unique_keys}

    def score_dino_1s_raw(key, rgb, props, q):
        if not props:
            return None, 0.0, {}
        s_idx, s_name = route_sku(q)
        sims = dino_crop_embs[key] @ dino_img_embs[s_idx]
        bi = int(np.argmax(sims))
        return props[bi][0], float(sims[bi]), {"routed_sku": s_name}

    def score_dino_1s_z(key, rgb, props, q):
        if not props:
            return None, 0.0, {}
        s_idx, s_name = route_sku(q)
        sim_mat = dino_crop_embs[key] @ dino_img_embs.T
        bi = zscore_select(sim_mat, s_idx) if len(props) >= 2 else int(np.argmax(sim_mat[:, s_idx]))
        return props[bi][0], float(sim_mat[bi, s_idx]), {"routed_sku": s_name}

    results["prop+dinov2-1shot-raw"] = eval_variant("prop+dinov2-1shot-raw", all_cases, best_props, eff_ms_dino, scene_rgb, scene_masks, score_dino_1s_raw)
    results["prop+dinov2-1shot-z"] = eval_variant("prop+dinov2-1shot-z", all_cases, best_props, eff_ms_dino, scene_rgb, scene_masks, score_dino_1s_z)
    dino_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    # Re-render vis_best_memory.png for the winner!
    best_key = max(results, key=lambda k: (results[k]["clean_overall"]["hit_exact_pct"], results[k]["suites"]["OOD"]["hit_exact_pct"]))
    print(f"BEST_MEMORY_GROUNDER: {best_key} clean={results[best_key]['clean_overall']['hit_exact_pct']}% ood={results[best_key]['suites']['OOD']['hit_exact_pct']}%", flush=True)

    scorer_map = {
        f"prop+{enc_tag}-zs": (eff_ms_siglip, score_siglip_zs),
        f"prop+{enc_tag}-1shot-raw": (eff_ms_siglip, score_siglip_1s_raw),
        f"prop+{enc_tag}-1shot-z": (eff_ms_siglip, score_siglip_1s_z),
        "prop+dinov2-1shot-raw": (eff_ms_dino, score_dino_1s_raw),
        "prop+dinov2-1shot-z": (eff_ms_dino, score_dino_1s_z),
    }
    em, sf = scorer_map[best_key]
    eval_variant(best_key, all_cases, best_props, em, scene_rgb, scene_masks, sf, vis_out=args.output / "vis_best_memory.png")

    payload = {
        "proposers": proposer_reports,
        "selected_proposer": best_prop_name,
        "synonym_routing": syn_results,
        "siglip_peak_vram_mib": siglip_vram,
        "dinov2_peak_vram_mib": dino_vram,
        "best_variant": best_key,
        "results": results,
    }
    out_json = args.output / "memory_grounder_preflight.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", str(out_json), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture-gallery")
    p.add_argument("--gallery", type=Path, default=Path("artifacts/vp-vla/phase1/gallery_state5"))
    p.add_argument("--state", type=int, default=5)
    p.set_defaults(func=cmd_capture_gallery)

    p = sub.add_parser("eval")
    p.add_argument("--pack", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    p.add_argument("--gallery", type=Path, default=Path("artifacts/vp-vla/phase1/gallery_state5"))
    p.add_argument("--output", type=Path, default=Path("artifacts/vp-vla/phase1"))
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
