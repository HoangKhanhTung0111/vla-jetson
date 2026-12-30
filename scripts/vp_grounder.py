"""Reusable open-vocabulary Visual Prompt Grounder (OWLv2 + CLIP router + DINOv2-small 1-shot).

Gallery is strictly held out from libero_object state=5 (disjoint from all test states 0, 2, 4).
NO ground-truth boxes are used at inference time.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from scripts.vp_eval_grounders import apply_ood_image_and_masks, extract_target_phrase, mask_metrics
from scripts.vp_eval_memory_grounder import (
    CLIPEncoder,
    DINOv2Encoder,
    OWLv2Proposer,
    SYNONYM_CHECKS,
    crop_with_pad,
    load_gallery_crops,
    zscore_select,
)
from scripts.vp_visual_prompt import upright_to_wire_uv
from vla_jetson.libero_wire import SIZE

# Multi-descriptor category prototypes averaged in normalized CLIP text embedding space.
# Uses general visual/product descriptions (no test-prompt string lookup).
SKU_DESCRIPTORS: dict[str, list[str]] = {
    "alphabet soup": [
        "a photo of alphabet soup",
        "a tin can of alphabet soup",
        "a metal soup tin",
        "a canned soup container",
    ],
    "bbq sauce": [
        "a photo of bbq sauce",
        "a bottle of barbecue sauce",
        "a dark brown sauce bottle",
    ],
    "butter": [
        "a photo of butter",
        "a yellow butter stick",
        "a small butter box",
        "a dairy butter package",
    ],
    "chocolate pudding": [
        "a photo of chocolate pudding",
        "a box of chocolate pudding mix",
        "a brown pudding box",
    ],
    "cream cheese": [
        "a photo of cream cheese",
        "a small blue cream cheese box",
        "a rectangular cheese spread package",
    ],
    "ketchup": [
        "a photo of ketchup",
        "a red ketchup bottle",
        "a tomato ketchup squeeze bottle",
    ],
    "milk": [
        "a photo of milk",
        "a milk carton",
        "a dairy carton",
        "a tall red and white milk box",
    ],
    "orange juice": [
        "a photo of orange juice",
        "an orange juice carton",
        "a yellow citrus juice box",
    ],
    "salad dressing": [
        "a photo of salad dressing",
        "a ranch bottle",
        "a bottle of vinaigrette or salad dressing",
        "a green glass dressing bottle",
    ],
    "tomato sauce": [
        "a photo of tomato sauce",
        "a red pasta sauce can",
        "a tin can of marinara or tomato sauce",
        "a canned tomato sauce",
    ],
}


class VisualPromptGrounder:
    """Two-stage slow grounder: runs once per new language prompt."""

    def __init__(
        self,
        gallery_dir: Path = Path("artifacts/vp-vla/phase1/gallery_state5"),
        *,
        proposer_score_thr: float = 0.05,
        clip_on_cpu: bool = True,
    ):
        self.gallery_dir = Path(gallery_dir)
        self.gallery = load_gallery_crops(self.gallery_dir)
        self.sku_names = [g["sku_text"] for g in self.gallery]
        self.proposer = OWLv2Proposer(score_thr=proposer_score_thr)
        self.dino = DINOv2Encoder("facebook/dinov2-small")
        self.clip = CLIPEncoder("openai/clip-vit-base-patch32")
        if clip_on_cpu:
            # Keep CLIP lightweight on CPU to leave maximum VRAM for OWLv2 + SmolVLA on 6GB GPUs.
            self.clip.model.to("cpu")
            self._clip_device = "cpu"
        else:
            self._clip_device = "cuda"

        # Precompute multi-descriptor normalized CLIP text prototypes.
        protos = []
        for sku in self.sku_names:
            phrases = SKU_DESCRIPTORS.get(sku, [f"a photo of {sku}"])
            embs = self._encode_texts(phrases)
            proto = embs.mean(axis=0)
            proto = proto / max(float(np.linalg.norm(proto)), 1e-6)
            protos.append(proto.astype(np.float32))
        self.sku_text_protos = np.stack(protos, axis=0)  # [N_skus, D]

        # Precompute strictly held-out state=5 DINOv2-small 1-shot gallery embeddings.
        self.gallery_embs = self.dino.encode_images([g["rgb"] for g in self.gallery])  # [N_skus, D]

    @torch.inference_mode()
    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.clip.processor(text=texts, padding=True, return_tensors="pt").to(self._clip_device)
        feats = self.clip.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return feats.detach().cpu().numpy().astype(np.float32)

    def route_text(self, prompt: str) -> tuple[int, str, float]:
        query = extract_target_phrase(prompt)
        q_emb = self._encode_texts([f"a photo of {query}"])[0]
        sims = self.sku_text_protos @ q_emb
        idx = int(np.argmax(sims))
        return idx, self.sku_names[idx], float(sims[idx])

    def ground(self, upright_rgb: np.ndarray, prompt: str) -> dict:
        t_start = perf_counter()
        sku_idx, routed_sku, route_score = self.route_text(prompt)
        props, prop_ms = self.proposer.propose(upright_rgb)

        t_match = perf_counter()
        if not props:
            return {
                "box_xyxy": None,
                "center_uv_upright": None,
                "center_uv_wire": None,
                "routed_sku": routed_sku,
                "route_score": round(route_score, 4),
                "match_score": 0.0,
                "prop_ms": round(prop_ms, 2),
                "match_ms": 0.0,
                "total_ms": round((perf_counter() - t_start) * 1000.0, 2),
                "n_proposals": 0,
            }

        crops = [crop_with_pad(upright_rgb, b, pad=4) for b, _, _ in props]
        prop_embs = self.dino.encode_images(crops)
        sim_matrix = prop_embs @ self.gallery_embs.T  # [N_props, N_skus]
        best_i = zscore_select(sim_matrix, sku_idx)
        best_box = [float(v) for v in props[best_i][0]]
        match_score = float(sim_matrix[best_i, sku_idx])
        match_ms = (perf_counter() - t_match) * 1000.0

        u_up = 0.5 * (best_box[0] + best_box[2])
        v_up = 0.5 * (best_box[1] + best_box[3])
        u_w, v_w = upright_to_wire_uv(u_up, v_up, SIZE)

        return {
            "box_xyxy": best_box,
            "center_uv_upright": [round(u_up, 2), round(v_up, 2)],
            "center_uv_wire": [round(u_w, 2), round(v_w, 2)],
            "routed_sku": routed_sku,
            "route_score": round(route_score, 4),
            "match_score": round(match_score, 4),
            "prop_ms": round(prop_ms, 2),
            "match_ms": round(match_ms, 2),
            "total_ms": round((perf_counter() - t_start) * 1000.0, 2),
            "n_proposals": len(props),
        }


def cmd_selftest(args: argparse.Namespace) -> None:
    grounder = VisualPromptGrounder(args.gallery)

    # 1) Unseen freeform synonym routing check.
    syn_ok = 0
    syn_rows = []
    for phrase, expected in SYNONYM_CHECKS:
        _, routed, score = grounder.route_text(f"pick up the {phrase} and place it in the basket")
        ok = routed == expected
        syn_ok += int(ok)
        syn_rows.append({"phrase": phrase, "expected": expected, "routed": routed, "score": round(score, 4), "ok": ok})
        print(f"SYNONYM [{('OK' if ok else 'FAIL')}] {phrase!r} -> {routed!r} (expected {expected!r}, s={score:.3f})", flush=True)
    print(f"SYNONYMS_TOTAL: {syn_ok}/{len(SYNONYM_CHECKS)}", flush=True)

    # 2) Offline recall check on frozen Phase 0 pack (clean 46 + OOD 45).
    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    scene_rgb = {}
    scene_masks = {}
    for sid, meta in manifest["scenes"].items():
        bgr = cv2.imread(str(args.pack / meta["upright_png"]))
        scene_rgb[sid] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with np.load(str(args.pack / meta["masks_npz"])) as npz:
            scene_masks[sid] = {k: npz[k].astype(bool) for k in npz.files}

    # Warmup
    first_c = manifest["cases"][0]
    grounder.ground(scene_rgb[first_c["scene_id"]], first_c["prompt"])

    def _run_set(cases):
        ok_exact = 0
        ok_8px = 0
        ms_list = []
        misses = []
        for c in cases:
            rgb, masks = apply_ood_image_and_masks(scene_rgb[c["scene_id"]], scene_masks[c["scene_id"]], c["ood"])
            res = grounder.ground(rgb, c["prompt"])
            m = mask_metrics(res["box_xyxy"], masks[c["target"]], masks, c["target"])
            ok_exact += int(m["hit_exact"])
            ok_8px += int(m["hit_8px"])
            ms_list.append(res["total_ms"])
            if not m["hit_exact"]:
                misses.append({"suite": c["suite"], "scene": c["scene_id"], "ood": c["ood"], "target": c["target"], "routed": res["routed_sku"], "landed": m["landed_on"]})
        return {
            "exact": f"{ok_exact}/{len(cases)}",
            "exact_pct": round(100.0 * ok_exact / len(cases), 1),
            "hit_8px": f"{ok_8px}/{len(cases)}",
            "mean_ms": round(float(np.mean(ms_list)), 1),
            "misses": misses,
        }

    clean_res = _run_set(manifest["cases"])
    ood_res = _run_set(manifest["ood_cases"])
    out = {"synonyms_ok": syn_ok, "synonyms_n": len(SYNONYM_CHECKS), "synonyms": syn_rows, "clean": clean_res, "ood": ood_res}
    print("SELFTEST_SUMMARY:", json.dumps(out, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--gallery", type=Path, default=Path("artifacts/vp-vla/phase1/gallery_state5"))
    parser.add_argument("--pack", type=Path, default=Path("artifacts/vp-vla/phase1/pack"))
    args = parser.parse_args()
    if args.selftest:
        cmd_selftest(args)


if __name__ == "__main__":
    main()
