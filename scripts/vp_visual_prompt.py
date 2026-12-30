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


def _camera_intrinsics(fovy_deg: float, size: int = 256) -> tuple[float, float, float, float]:
    fy = 0.5 * size / float(np.tan(np.deg2rad(fovy_deg) * 0.5))
    c = (size - 1) * 0.5
    return fy, fy, c, c


def backproject_upright_pixel(
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    u_up: float,
    v_up: float,
    depth_m: float,
    *,
    size: int = 256,
    ray_inset_m: float = 0.015,
) -> np.ndarray:
    """Back-project upright MuJoCo pixel (u_up, v_up) + metric depth into world 3D."""
    fx, fy, cx, cy = _camera_intrinsics(fovy_deg, size)
    d_eff = float(depth_m) + float(ray_inset_m)
    p_cam = np.array(
        [(float(u_up) - cx) / fx * d_eff, -(float(v_up) - cy) / fy * d_eff, -d_eff],
        dtype=np.float64,
    )
    return np.asarray(cam_pos, dtype=np.float64) + np.asarray(cam_mat, dtype=np.float64).reshape(3, 3) @ p_cam


def project_world_to_wire(
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    p_world: np.ndarray,
    *,
    size: int = 256,
) -> tuple[tuple[float, float] | None, float]:
    """Project world 3D point into wire camera pixel (u_wire, v_wire), returning depth_m."""
    fx, fy, cx, cy = _camera_intrinsics(fovy_deg, size)
    p_cam = np.asarray(cam_mat, dtype=np.float64).reshape(3, 3).T @ (
        np.asarray(p_world, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    )
    depth_m = float(-p_cam[2])
    if depth_m <= 0.025:
        return None, depth_m
    u_up = cx + fx * (p_cam[0] / depth_m)
    v_up = cy - fy * (p_cam[1] / depth_m)
    return upright_to_wire_uv(u_up, v_up, size), depth_m


def draw_wrist_prompt_if_visible(
    cam2_wire: np.ndarray,
    sim,
    p_est: np.ndarray | None,
    eef_z: float,
    has_descended: bool,
    *,
    size: int = 256,
    cam_name: str = "robot0_eye_in_hand",
) -> tuple[np.ndarray, bool]:
    """Project estimated 3D target onto wrist camera2 if visible and not yet lifted away."""
    if p_est is None:
        return cam2_wire, False
    # Zero-GT stop rule: hide wrist marker once the arm lifts back up after descending.
    if has_descended and float(eef_z) > float(p_est[2]) + 0.085:
        return cam2_wire, False
    cid = sim.model.camera_name2id(cam_name)
    uv2, depth_m = project_world_to_wire(
        sim.data.cam_xpos[cid],
        sim.data.cam_xmat[cid],
        float(sim.model.cam_fovy[cid]),
        p_est,
        size=size,
    )
    if uv2 is None or depth_m <= 0.025:
        return cam2_wire, False
    u2, v2 = uv2
    if 4.0 <= u2 <= size - 5.0 and 4.0 <= v2 <= size - 5.0:
        return draw_visual_prompt(cam2_wire, u2, v2, ring_radius=12, ring_thickness=2, dot_radius=3), True
    return cam2_wire, False
