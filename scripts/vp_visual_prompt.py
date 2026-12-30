"""Shared Visual Prompt contract reused across Phase 2 data gen, eval, and Jetson serving.

Verified in Phase 0:
  - Upright MuJoCo render (geomgroup[1]) matches native[::-1, :] with MAE = 0.0003-0.0060.
  - LeRobot wire camera1 image is native[::-1, ::-1] == mj_rgb[:, ::-1].
  - Therefore upright (u, v) maps to wire (size - 1 - u, v).
"""

import cv2
import numpy as np

FIXED_VP_PROMPT = "pick up the marked object and place it in the basket"


def upright_to_wire_uv(u: float, v: float, size: int = 256) -> tuple[float, float]:
    """Convert upright agentview pixel (u, v) to LeRobot wire camera1 pixel."""
    return (float(size - 1) - float(u), float(v))


def wire_to_upright_uv(u: float, v: float, size: int = 256) -> tuple[float, float]:
    """Convert LeRobot wire camera1 pixel back to upright agentview pixel."""
    return (float(size - 1) - float(u), float(v))


def draw_visual_prompt(
    rgb: np.ndarray,
    u: float,
    v: float,
    box_xyxy=None,
    *,
    ring_radius: int = 11,
    ring_thickness: int = 2,
    dot_radius: int = 3,
) -> np.ndarray:
    """Draw a high-contrast magenta ring + bright green center dot on uint8 RGB camera1.

    Designed to survive 512x512 bilinear resize and Vision SmoothQuant W8A8 quantization cleanly.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) RGB image, got shape={rgb.shape} dtype={rgb.dtype}")
    h, w = rgb.shape[:2]
    out = rgb.copy()
    cx = int(np.clip(round(u), 0, w - 1))
    cy = int(np.clip(round(v), 0, h - 1))

    if box_xyxy is not None:
        x1, y1, x2, y2 = [int(round(val)) for val in box_xyxy]
        x1 = int(np.clip(x1, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        x2 = int(np.clip(x2, 0, w - 1))
        y2 = int(np.clip(y2, 0, h - 1))
        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 255), 1, cv2.LINE_AA)

    cv2.circle(out, (cx, cy), ring_radius, (255, 0, 255), ring_thickness, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), dot_radius, (0, 255, 0), -1, cv2.LINE_AA)
    return out
