"""World–image mapping for depth plumb overlay (gripper → table along gravity in world XY).

**How the overlay is built (geometric path)**:
1. ``eef_pos_world[:3]`` = current gripper Cartesian position (same source as ``obs_to_qpos`` / ``robot0_eef_pos``).
2. ``table_surface_z_world(sim)`` estimates the tabletop *contact* height in **world Z** (see below).
3. World segment: EEF ``(x,y,z_ee)`` → table-foot ``(x,y,z_table)`` (same XY, vertical plumb in world frame).
4. Both endpoints are projected with MuJoCo ``cam_xmat`` / ``cam_fovy`` into **native** ``agentview_image`` pixels.
5. Native UV are mapped to the **224×224** Pi0/VLM canvas via the same flip + ``resize_with_pad`` impulse warp as ``obs_to_vlm_input``.
6. Optional **blue** left/right, up/down, and forward/back (toward table) guides through the gripper pixel;
    green disks mark the **two finger pads** when MuJoCo exposes ``finger*_pad`` geoms (else the grip-site anchor);
    red marks the table foot. Which of these render is controlled by
    ``show_crosshair`` / ``show_plumb_line`` / ``show_green_dot`` / ``show_red_dot`` (see
   ``examples.vlm_steering.core.depth_plumb_layers_to_flags`` / ``coerce_depth_plumb_layers``).

Table height: LIBERO scenes expose tabletop collision **boxes** (e.g. ``coffee_table_collision``). We prefer the **maximum world-Z** of box corners over fragile MuJoCo sites / the old numeric default ``0.82``, which often sat **below** the physical tabletop and made printed ``eef_z`` look “below” ``tbl_z`` while the gripper was still visibly above the wood surface.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .world_to_image import (
    intrinsics_from_fov,
    native_uv_to_vlm_uv,
    project_world_points_form_b,
)

def robot0_grip_site_world(sim) -> Optional[np.ndarray]:
    """Return ``robot0_grip_site`` world xyz if available, else ``None``."""
    try:
        m = getattr(sim.model, "model", sim.model)
        d = getattr(sim.data, "data", sim.data)
        if hasattr(m, "_model"):
            m = m._model
        if hasattr(d, "_data"):
            d = d._data
        sid = m.site_name2id("robot0_grip_site")
        return np.asarray(d.site_xpos[sid], dtype=np.float64).reshape(3)
    except Exception:
        return None


def _mj_model_data(sim):
    m = getattr(sim.model, "model", sim.model)
    d = getattr(sim.data, "data", sim.data)
    if hasattr(m, "_model"):
        m = m._model
    if hasattr(d, "_data"):
        d = d._data
    return m, d


def parallel_jaw_pad_world_xyz_pair(sim) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """World XYZ for the two Panda parallel-jaw **pad** contact centers (finger tips).

    Robosuite's ``panda_gripper.xml`` names pad geoms ``finger1_pad_collision`` / ``finger2_pad_collision``;
    LIBERO prefixes instances (e.g. ``gripper0_``). If pads are missing, uses ``finger_joint1_tip`` /
    ``finger_joint2_tip`` bodies.
    """
    import mujoco

    m, d = _mj_model_data(sim)

    def _closest_pair_xyz(
        idx_a: List[int],
        idx_b: List[int],
        xyzGetter,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not idx_a or not idx_b:
            return None
        if len(idx_a) == 1 and len(idx_b) == 1:
            pa = np.asarray(xyzGetter(idx_a[0]), dtype=np.float64).reshape(3)
            pb = np.asarray(xyzGetter(idx_b[0]), dtype=np.float64).reshape(3)
            return pa, pb
        best = None
        best_d = 1e9
        for ia in idx_a:
            pa = np.asarray(xyzGetter(ia), dtype=np.float64).reshape(3)
            for ib in idx_b:
                pb = np.asarray(xyzGetter(ib), dtype=np.float64).reshape(3)
                dist = float(np.linalg.norm(pa - pb))
                if 1e-6 < dist < best_d:
                    best_d = dist
                    best = (pa, pb)
        return best if best_d < 0.5 else None

    pads1: List[int] = []
    pads2: List[int] = []
    for gid in range(int(m.ngeom)):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if nm is None:
            continue
        nl = nm.lower()
        if "finger1" in nl and "pad" in nl:
            pads1.append(gid)
        elif "finger2" in nl and "pad" in nl:
            pads2.append(gid)

    gp = _closest_pair_xyz(pads1, pads2, lambda gid: d.geom_xpos[int(gid)])
    if gp is not None:
        return gp

    tips1: List[int] = []
    tips2: List[int] = []
    for bid in range(int(m.nbody)):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
        if nm is None:
            continue
        nl = nm.lower()
        if "finger_joint1_tip" in nl:
            tips1.append(bid)
        elif "finger_joint2_tip" in nl:
            tips2.append(bid)

    return _closest_pair_xyz(tips1, tips2, lambda bid: d.body_xpos[int(bid)])


def _resolve_eef_anchor_world(sim, eef_pos_world: np.ndarray) -> np.ndarray:
    """Use the exact diagnostic anchor ``robot0_grip_site`` when available."""
    eef = np.asarray(eef_pos_world, dtype=np.float64).reshape(-1)[:3]
    grip = robot0_grip_site_world(sim)
    if grip is not None:
        return grip
    return eef


def _box_geom_world_z_max(sim, gid: int) -> float:
    """Largest world Z among the 8 corners of a BOX geom (top of a horizontal slab when that is the upper face)."""
    import mujoco

    # Robosuite/MuJoCo wrapper handling
    m = getattr(sim.model, "model", sim.model)
    d = getattr(sim.data, "data", sim.data)
    if hasattr(m, "_model"): # Older robosuite
        m = m._model
    if hasattr(d, "_data"):
        d = d._data
    hs = np.array(
        [float(m.geom_size[gid][0]), float(m.geom_size[gid][1]), float(m.geom_size[gid][2])],
        dtype=np.float64,
    )
    if int(m.geom_type[gid]) != mujoco.mjtGeom.mjGEOM_BOX:
        return float(d.geom_xpos[gid, 2])
    R = np.asarray(d.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    p = np.asarray(d.geom_xpos[gid], dtype=np.float64).reshape(3)
    zm = -1e18
    for sx in (-hs[0], hs[0]):
        for sy in (-hs[1], hs[1]):
            for sz in (-hs[2], hs[2]):
                zm = max(zm, float(p[2] + (R @ np.array([sx, sy, sz], dtype=np.float64))[2]))
    return zm


def _table_z_from_collision_boxes(sim) -> Optional[float]:
    """Prefer tabletop collision BOX geoms (LIBERO coffee/study layouts name these explicitly)."""
    import mujoco

    m = getattr(sim.model, "model", sim.model)
    d = getattr(sim.data, "data", sim.data)
    if hasattr(m, "_model"):
        m = m._model
    if hasattr(d, "_data"):
        d = d._data
    zs: list[float] = []
    for gid in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
        # If the geom is unnamed, check the body name.
        if nm is None:
            bid = m.geom_bodyid[gid]
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)

        if nm is None:
            continue

        nml = nm.lower()
        if int(m.geom_type[gid]) != mujoco.mjtGeom.mjGEOM_BOX:
            continue

        if not (
            ("collision" in nml and "table" in nml)
            or ("table_collision" in nml)
            or ("coffee_table" in nml)
            or ("kitchen_table" in nml)
            or ("living_room_table" in nml)
            or ("study_table" in nml)
            or ("workspace" in nml)
            or ("table_link" in nml)
        ):
            continue

        # In some scenes, the table 'box' is actually the whole room or a tall pedestal.
        # We still take the top surface, but we check if it's within a reasonable workspace range.
        z_max = _box_geom_world_z_max(sim, gid)
        if 0.0 < z_max < 1.2:
            zs.append(z_max)

    if not zs:
        return None
    return float(max(zs))


def table_surface_z_world(sim) -> float:
    """Best-effort tabletop **world Z** for the vertical plumb foot (same XY as gripper).

    Order: collision **box** tops (most reliable in LIBERO) → MuJoCo sites named ``table_top`` → named sites/bodies → legacy default."""
    z_box = _table_z_from_collision_boxes(sim)
    if z_box is not None:
        return z_box

    try:
        import mujoco

        m = getattr(sim.model, "model", sim.model)
        d = getattr(sim.data, "data", sim.data)
        if hasattr(m, "_model"):
            m = m._model
        if hasattr(d, "_data"):
            d = d._data

        for i in range(m.nsite):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i)
            if nm and "table_top" in nm:
                return float(d.site_xpos[i, 2])
    except Exception:
        pass

    m = getattr(sim.model, "model", sim.model)
    d = getattr(sim.data, "data", sim.data)
    if hasattr(m, "_model"):
        m = m._model
    if hasattr(d, "_data"):
        d = d._data

    for cand in ("table_top", "main_table", "coffee_table", "study_table", "workspace", "table_link", "base_table"):
        try:
            sid = m.site_name2id(cand)
            return float(d.site_xpos[sid, 2])
        except Exception:
            pass
        try:
            bid = m.body_name2id(cand)
            # Standard Robosuite table bodies have the origin at the bottom; offset to top.
            return float(d.body_xpos[bid, 2]) + 0.02
        except Exception:
            pass
    return 0.82


def project_world_points_to_agentview_pixels(
    points_world: np.ndarray,
    sim,
    H: int,
    W: int,
    *,
    camera_name: str = "agentview",
    fov_convention: str = "vertical",
    fov_degrees_override: Optional[float] = None,
) -> np.ndarray:
    """Project Nx3 world points to float (u, v) in **native** ``obs['agentview_image']** pixel coords."""
    pts = np.asarray(points_world, dtype=np.float32).reshape(-1, 3)

    def _camera_id(sim_obj, name: str) -> int:
        try:
            return int(sim_obj.model.camera_name2id(name))
        except Exception:
            import mujoco

            return int(mujoco.mj_name2id(sim_obj.model, mujoco.mjtObj.mjOBJ_CAMERA, name))

    cid = _camera_id(sim, camera_name)

    # Robosuite/MuJoCo wrapper handling
    m = getattr(sim.model, "model", sim.model)
    d = getattr(sim.data, "data", sim.data)
    if hasattr(m, "_model"):
        m = m._model
    if hasattr(d, "_data"):
        d = d._data

    fov_deg = float(fov_degrees_override) if fov_degrees_override is not None else float(m.cam_fovy[cid])
    fx, fy, cx, cy = intrinsics_from_fov(fov_deg, H, W, convention=str(fov_convention))
    cam_pos_world = np.array(d.cam_xpos[cid], dtype=np.float64)
    cam_xmat = np.array(d.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    return project_world_points_form_b(
        pts,
        cam_pos_world,
        cam_xmat,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    ).astype(np.float32)


def _splat_bilinear_uv_native(
    impulse_f: np.ndarray,
    u: float,
    v: float,
    chan: int,
    *,
    peak: float = 255.0,
) -> None:
    """Accumulate bilinear weights at fractional pixel (u=column, v=row) onto native ``impulse_f[..., chan]``.

    Uses up to four neighboring pixels so slow EE motion updates projections frame-to-frame instead of
    snapping to one pixel (which froze the visualized plumb when only Z moved slowly).
    """
    H, W = int(impulse_f.shape[0]), int(impulse_f.shape[1])
    u = float(np.clip(u, 0.0, max(W - 1, 0.0)))
    v = float(np.clip(v, 0.0, max(H - 1, 0.0)))
    x0 = int(np.floor(u))
    y0 = int(np.floor(v))
    x1 = min(x0 + 1, W - 1)
    y1 = min(y0 + 1, H - 1)
    alpha = u - float(x0)
    beta = v - float(y0)

    xs_idx = [x0]
    wx = np.array([1.0], dtype=np.float64)
    if x1 > x0:
        xs_idx = [x0, x1]
        wx = np.array([1.0 - alpha, alpha], dtype=np.float64)

    ys_idx = [y0]
    wy = np.array([1.0], dtype=np.float64)
    if y1 > y0:
        ys_idx = [y0, y1]
        wy = np.array([1.0 - beta, beta], dtype=np.float64)

    for i, xi in enumerate(xs_idx):
        wi = float(wx[i])
        for j, yi in enumerate(ys_idx):
            wj = float(wy[j])
            impulse_f[yi, xi, chan] += peak * wi * wj


def _native_agentview_to_vlm224(
    u: float, v: float, H: int, W: int, out: int = 224
) -> Tuple[float, float]:
    """Legacy analytic map (u,v) native agentview → VLM canvas; prefer :func:`_native_uv_pair_to_vlm224_via_obs_pipeline`."""
    u_f = float(W - 1) - u
    v_f = float(H - 1) - v
    th = tw = out
    cur_w, cur_h = W, H
    ratio = max(cur_w / tw, cur_h / th)
    rw = int(cur_w / ratio)
    rh = int(cur_h / ratio)
    pad_w = max(0, (tw - rw) // 2)
    pad_h = max(0, (th - rh) // 2)
    if cur_w <= 1:
        u_r = 0.0
    else:
        u_r = u_f * (rw - 1) / (cur_w - 1)
    if cur_h <= 1:
        v_r = 0.0
    else:
        v_r = v_f * (rh - 1) / (cur_h - 1)
    return pad_w + u_r, pad_h + v_r


def _gripper_blue_image_axis_segments(
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    w: int,
    h: int,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Through-gripper segments in **image** space: LR = horizontal, UD = vertical, FB = toward table plumb."""
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = [
        ((0.0, v0), (float(w - 1), v0)),
        ((u0, 0.0), (u0, float(h - 1))),
    ]
    du = float(u0 - u1)
    dv = float(v0 - v1)
    dist = (du * du + dv * dv) ** 0.5
    if dist > 2.0:
        du /= dist
        dv /= dist
        span = float(max(w, h)) * 1.25
        segs.append(((u0 - du * span, v0 - dv * span), (u0 + du * span, v0 + dv * span)))
    return segs


def _blend_pil_rgba_segments_on_rgb(
    img_hw3: np.ndarray,
    *,
    width: int,
    height: int,
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    color_rgb: Tuple[int, int, int],
    line_alpha: float,
    stroke_width: int,
) -> np.ndarray:
    """Alpha-composite blue (or ``color_rgb``) line segments onto ``img_hw3`` (uint8 RGB)."""
    from PIL import Image, ImageDraw

    over = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    drw = ImageDraw.Draw(over)
    ca, cb, cc = int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2])
    a_line = int(255 * min(0.95, max(0.1, line_alpha)))
    sw = max(1, int(stroke_width))
    for p, q in segments:
        drw.line([p, q], fill=(ca, cb, cc, a_line), width=sw)
    oa = np.array(over, dtype=np.float32) / 255.0
    alpha = oa[:, :, 3:4]
    out = img_hw3.astype(np.float32)
    out = out * (1.0 - alpha) + oa[:, :, :3] * 255.0 * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def blend_gripper_axis_crosshair_on_rgb(
    img_hw3: np.ndarray,
    *,
    u_grip: float,
    v_grip: float,
    u_table: float,
    v_table: float,
    color_rgb: Tuple[int, int, int],
    line_alpha: float,
    enabled: bool = True,
) -> np.ndarray:
    """Draw LR / UD / FB blue guides through the gripper pixel; no-op if ``enabled`` is false."""
    if not enabled:
        return img_hw3
    h, w = int(img_hw3.shape[0]), int(img_hw3.shape[1])
    stroke = max(2, min(w, h) // 112)
    segs = _gripper_blue_image_axis_segments(u_grip, v_grip, u_table, v_table, w, h)
    return _blend_pil_rgba_segments_on_rgb(
        img_hw3,
        width=w,
        height=h,
        segments=segs,
        color_rgb=color_rgb,
        line_alpha=line_alpha,
        stroke_width=stroke,
    )


def _stamp_disk_rgb(
    img_hw3: np.ndarray,
    cx: float,
    cy: float,
    radius_px: int,
    rgb: Tuple[int, int, int],
) -> None:
    """Draw an opaque RGB disk on ``img_hw3`` (PIL coords: ``cx`` = column, ``cy`` = row)."""
    H, W = int(img_hw3.shape[0]), int(img_hw3.shape[1])
    r = max(1, int(radius_px))
    rr, gg, bb = int(rgb[0]), int(rgb[1]), int(rgb[2])
    yy, xx = np.ogrid[:H, :W]
    mask = (xx.astype(np.float64) - cx) ** 2 + (yy.astype(np.float64) - cy) ** 2 <= float(r * r)
    img_hw3[mask] = np.array([rr, gg, bb], dtype=np.uint8)


def overlay_depth_plumb_geometric(
    image_rgb: np.ndarray,
    eef_pos_world: np.ndarray,
    sim,
    obs: dict,
    *,
    camera_name: str = "agentview",
    draw_mode: str = "dots",
    color_rgb: Tuple[int, int, int] = (40, 120, 255),
    line_alpha: float = 0.42,
    endpoint_dot_radius_px: Optional[int] = None,
    eef_dot_rgb: Tuple[int, int, int] = (35, 200, 85),
    table_dot_rgb: Tuple[int, int, int] = (230, 45, 45),
    show_crosshair: bool = True,
    show_plumb_line: bool = True,
    show_green_dot: bool = True,
    show_red_dot: bool = True,
    fov_convention: str = "vertical",
    fov_degrees_override: Optional[float] = None,
) -> np.ndarray:
    """
    Depth-plumb visualization on the VLM 224 canvas (same pipeline as ``obs_to_vlm_input``).

    * ``draw_mode='dots'`` (default): **green** disks on **both finger pads** (when available) / red disk and optional **blue** LR/UD/FB axis lines;
      each is drawn only if the corresponding ``show_*`` flag is true (see
      :func:`examples.vlm_steering.core.depth_plumb_layers_to_flags`).
    * ``draw_mode='line'``: optional **blue** segment (``show_plumb_line``) plus the same crosshair/dot toggles.
    """
    from PIL import Image, ImageDraw

    img = np.asarray(image_rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image_rgb must be (H, W, 3) uint8")
    eef = _resolve_eef_anchor_world(sim, eef_pos_world)
    av = obs.get("agentview_image")
    if av is None:
        raise ValueError("obs must contain 'agentview_image' for geometric plumb")
    H, W = int(av.shape[0]), int(av.shape[1])
    th, tw = int(img.shape[0]), int(img.shape[1])
    if th != 224 or tw != 224:
        raise ValueError("overlay_depth_plumb_geometric expects VLM 224x224 image")

    z_t = table_surface_z_world(sim)
    p0 = eef.astype(np.float64)
    p1 = np.array([float(eef[0]), float(eef[1]), z_t], dtype=np.float64)
    pix = project_world_points_to_agentview_pixels(
        np.stack([p0, p1], axis=0),
        sim,
        H,
        W,
        camera_name=camera_name,
        fov_convention=fov_convention,
        fov_degrees_override=fov_degrees_override,
    )
    if not np.isfinite(pix).all():
        raise ValueError("EEF or table plumb not visible in agentview (behind camera)")

    u0, v0 = native_uv_to_vlm_uv(float(pix[0, 0]), float(pix[0, 1]), H, W, out=th)
    u1, v1 = native_uv_to_vlm_uv(float(pix[1, 0]), float(pix[1, 1]), H, W, out=th)

    finger_pair_w = parallel_jaw_pad_world_xyz_pair(sim)
    green_uvs: List[Tuple[float, float]] = [(u0, v0)]
    if finger_pair_w is not None:
        pix_f = project_world_points_to_agentview_pixels(
            np.stack([finger_pair_w[0], finger_pair_w[1]], axis=0),
            sim,
            H,
            W,
            camera_name=camera_name,
            fov_convention=fov_convention,
            fov_degrees_override=fov_degrees_override,
        )
        if np.isfinite(pix_f).all():
            ul = native_uv_to_vlm_uv(float(pix_f[0, 0]), float(pix_f[0, 1]), H, W, out=th)
            ur = native_uv_to_vlm_uv(float(pix_f[1, 0]), float(pix_f[1, 1]), H, W, out=th)
            green_uvs = [ul, ur]

    h, w = th, tw
    dm = (draw_mode or "dots").strip().lower()
    if dm == "dots":
        out_u8 = img.copy()
        if show_crosshair:
            out_u8 = blend_gripper_axis_crosshair_on_rgb(
                out_u8,
                u_grip=u0,
                v_grip=v0,
                u_table=u1,
                v_table=v1,
                color_rgb=color_rgb,
                line_alpha=line_alpha,
                enabled=True,
            )
        dot_r = int(endpoint_dot_radius_px) if endpoint_dot_radius_px is not None else max(6, min(w, h) // 38)
        dot_r = max(3, dot_r)
        if show_green_dot:
            gr = max(3, int(round(dot_r * 0.88))) if len(green_uvs) > 1 else dot_r
            for gu, gv in green_uvs:
                _stamp_disk_rgb(out_u8, float(gu), float(gv), gr, eef_dot_rgb)
        if show_red_dot:
            _stamp_disk_rgb(out_u8, u1, v1, dot_r, table_dot_rgb)
        return out_u8
    if dm != "line":
        raise ValueError(f"draw_mode must be 'dots' or 'line', got {draw_mode!r}")

    out_u8 = np.asarray(img, dtype=np.uint8).copy()
    if show_plumb_line:
        over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        drw = ImageDraw.Draw(over)
        ca, cb, cc = int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2])
        a_line = int(255 * min(0.95, max(0.1, line_alpha)))
        # Make the plumb stroke easier to see during interactive steering.
        thick = max(2, min(w, h) // 50)
        drw.line([(u0, v0), (u1, v1)], fill=(ca, cb, cc, a_line), width=thick)
        oa = np.array(over, dtype=np.float32) / 255.0
        alpha = oa[:, :, 3:4]
        out = out_u8.astype(np.float32)
        out = out * (1.0 - alpha) + oa[:, :, :3] * 255.0 * alpha
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if show_crosshair:
        out_u8 = blend_gripper_axis_crosshair_on_rgb(
            out_u8,
            u_grip=u0,
            v_grip=v0,
            u_table=u1,
            v_table=v1,
            color_rgb=color_rgb,
            line_alpha=line_alpha,
            enabled=True,
        )
    if show_green_dot or show_red_dot:
        dot_r = int(endpoint_dot_radius_px) if endpoint_dot_radius_px is not None else max(6, min(w, h) // 38)
        dot_r = max(3, dot_r)
        if show_green_dot:
            gr = max(3, int(round(dot_r * 0.88))) if len(green_uvs) > 1 else dot_r
            for gu, gv in green_uvs:
                _stamp_disk_rgb(out_u8, float(gu), float(gv), gr, eef_dot_rgb)
        if show_red_dot:
            _stamp_disk_rgb(out_u8, u1, v1, dot_r, table_dot_rgb)
    return out_u8
