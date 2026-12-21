"""Canonical world->image projection utilities for LIBERO camera diagnostics.

This module codifies the validated projection form from diagnostic_plumb_libero variant B:
  - R_w2c = cam_xmat.T
  - denom = -z_cam
  - u = fx * (x_cam / denom) + cx
  - v = fy * (y_cam / denom) + cy
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def intrinsics_from_fov(
    fov_deg: float,
    H: int,
    W: int,
    *,
    convention: str = "vertical",
) -> Tuple[float, float, float, float]:
    """Return ``(fx, fy, cx, cy)`` from vertical FoV only."""
    fov_rad = float(fov_deg) * np.pi / 180.0
    conv = str(convention).strip().lower()
    if conv != "vertical":
        raise ValueError(
            f"Only vertical FoV is supported; got convention={convention!r}. "
            "Use MuJoCo cam_fovy semantics."
        )
    fy = 0.5 * float(H) / np.tan(0.5 * fov_rad)
    fx = fy
    cx = 0.5 * float(W)
    cy = 0.5 * float(H)
    return float(fx), float(fy), float(cx), float(cy)


def project_world_points_form_b(
    points_world: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_xmat_3x3: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Project Nx3 world points with canonical Form B into native image pixels."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    cam_pos = np.asarray(cam_pos_world, dtype=np.float64).reshape(3)
    M = np.asarray(cam_xmat_3x3, dtype=np.float64).reshape(3, 3)
    R = M.T
    t = -R @ cam_pos
    p = (R @ pts.T).T + t[None, :]
    denom = -p[:, 2]
    out = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
    valid = denom > 1e-6
    if np.any(valid):
        out[valid, 0] = float(fx) * (p[valid, 0] / denom[valid]) + float(cx)
        out[valid, 1] = float(fy) * (p[valid, 1] / denom[valid]) + float(cy)
    return out.astype(np.float32)


def native_uv_to_vlm_uv(
    u_native: float,
    v_native: float,
    H: int,
    W: int,
    *,
    out: int = 224,
) -> Tuple[float, float]:
    """Map native agentview UV -> VLM UV with same flip+resize_with_pad geometry."""
    u_flip = (float(W) - 1.0) - float(u_native)
    v_flip = (float(H) - 1.0) - float(v_native)
    ratio = max(float(W) / float(out), float(H) / float(out))
    rw = int(float(W) / ratio)
    rh = int(float(H) / ratio)
    pad_w = max(0, (int(out) - rw) // 2)
    pad_h = max(0, (int(out) - rh) // 2)
    u_r = 0.0 if W <= 1 else u_flip * float(rw - 1) / float(W - 1)
    v_r = 0.0 if H <= 1 else v_flip * float(rh - 1) / float(H - 1)
    return float(pad_w) + u_r, float(pad_h) + v_r


def project_world_points_to_vlm224(
    points_world: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_xmat_3x3: np.ndarray,
    *,
    fov_deg: float,
    H: int,
    W: int,
    fov_convention: str = "vertical",
    out: int = 224,
) -> np.ndarray:
    """Project Nx3 world points directly into VLM canvas coordinates."""
    fx, fy, cx, cy = intrinsics_from_fov(fov_deg, H, W, convention=fov_convention)
    uv_native = project_world_points_form_b(
        points_world,
        cam_pos_world,
        cam_xmat_3x3,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )
    out_uv = np.full_like(uv_native, np.nan, dtype=np.float32)
    for i in range(uv_native.shape[0]):
        if np.isfinite(uv_native[i]).all():
            u, v = native_uv_to_vlm_uv(float(uv_native[i, 0]), float(uv_native[i, 1]), H, W, out=out)
            out_uv[i, 0] = float(u)
            out_uv[i, 1] = float(v)
    return out_uv
