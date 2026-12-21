"""
Core VLM steering implementation for ``examples.vlm_steering``.

Canonical location; ``examples/vlm_steering_core`` re-exports this module for backward compatibility.

VLM steering for DSRL: query a vision-language model for per-axis movement needs (JSON booleans),
sum into a 3D steering unit vector (Libero EE frame), and select best noise from a grid.
The model reply must be parseable JSON with the four planar axis keys; see ``direction_text_to_unit_vector``.
Used when no successes have been recorded yet (cold start).

**Vertical** (up/down in JSON, if present) is **ignored** — steering is planar only (left/right/closer/farther).

Libero EE deltas (first 3 action dims):
  Axis 0: + = forward (away from robot); - = backward
  Axis 1: + = robot's right; - = robot's left
  Axis 2: + = up; - = down

  The prompt asks for ``closer``/``farther`` **to the camera** (view axis). The JSON keys map to **robot**
  axis 0 with ``closer`` → ``+x`` and ``farther`` → ``-x`` (see ``_STEERING_BOOL_AXIS_TO_UNIT``). That is only
  correct if **+robot x** matches “decrease distance to the agentview camera” in your layout; if depth looks
  inverted in sim, swap those two vectors or verify with ``teleop.libero_action_axes_viz``.

The VLM is prompted in **camera / image** terms for ``left``/``right`` (and reasons in that space);
``direction_text_to_unit_vector`` swaps left↔right when mapping to robot EE (see prompt).
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import pathlib
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

_STEERING_NORM_EPS = 1e-8


_STEERING_BOOL_AXIS_TO_UNIT: dict[str, np.ndarray] = {
    "up": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "down": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    "left": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "right": np.array([0.0, -1.0, 0.0], dtype=np.float32),
    "closer": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "farther": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
}

# VLM steering uses only the horizontal / view-plane axes (no up-down EE component from the model).
_STEERING_AXES_PLANAR = frozenset({"left", "right", "closer", "farther"})


def _depth_plumb_layer_token_key(tok: str) -> Optional[str]:
    """Map a user/config token to ``crosshair`` | ``line`` | ``green`` | ``red``."""
    t = str(tok).replace("-", "_").strip().lower()
    if not t:
        return None
    if t in ("crosshair", "axis", "gripper_crosshair", "eef_crosshair", "lr_ud_fb"):
        return "crosshair"
    if t in ("line", "plumb_line", "segment", "plumb"):
        return "line"
    if t in ("green_dot", "green", "eef_dot", "gripper_dot", "tool_dot"):
        return "green"
    if t in ("red_dot", "red", "table_dot", "foot", "table"):
        return "red"
    return None


def _parse_depth_plumb_layers_input(raw: Any) -> list[str]:
    """Normalize explicit YAML/CLI input to a token list (possibly empty)."""
    if isinstance(raw, str):
        return [s.strip() for s in raw.replace(",", " ").split() if s.strip()]
    try:
        seq = list(raw)
    except TypeError:
        return []
    return [str(x).strip() for x in seq if str(x).strip()]


def coerce_depth_plumb_layers(raw: Any) -> list[str]:
    """Normalize ``script.depth_plumb_layers``.

    * ``None`` (YAML key absent): ``[]`` — no plumb overlay on the VLM image.
    * Non-empty list / string: token whitelist (``plumb_line`` selects the blue-segment renderer; otherwise
      the two-dot renderer). See :func:`depth_plumb_layers_to_flags`.
    """
    if raw is None:
        return []
    return _parse_depth_plumb_layers_input(raw)


def depth_plumb_layers_to_flags(layers: Any) -> tuple[bool, bool, bool, bool]:
    """Return ``(show_crosshair, show_plumb_line, show_green_dot, show_red_dot)`` from a token sequence."""
    keys: set[str] = set()
    for tok in layers:
        k = _depth_plumb_layer_token_key(str(tok))
        if k:
            keys.add(k)
    return (
        "crosshair" in keys,
        "line" in keys,
        "green" in keys,
        "red" in keys,
    )

# Camera / image "left" and "right" (viewer) map to opposite robot-EE lateral keys; see ``direction_text_to_unit_vector``.
CAMERA_LATERAL_TO_STEERING_KEY: dict[str, str] = {
    "left": "right",
    "right": "left",
}


def _strict_json_bool(value: Any, *, key: str) -> bool:
    """Require JSON-style booleans (or string 'true'/'false'); raise if invalid."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    raise ValueError(
        f"VLM steering: key {key!r} must be JSON true or false (bool or string), got {value!r}"
    )


def _normalize_steering_axis_key(key: str) -> Optional[str]:
    k = str(key).strip().lower().strip('"').strip("'")
    if k == "back":
        k = "backward"
    return k if k in _STEERING_BOOL_AXIS_TO_UNIT else None


def steering_bool_dict_to_unit_vector(d: dict) -> Optional[np.ndarray]:
    """Combine true axes into one unit 3-vector; None if all false or net vector ~0.

    Only planar keys (``left``/``right``/``closer``/``farther``) contribute; ``up``/``down`` are ignored.
    """
    acc = np.zeros(3, dtype=np.float32)
    for raw_k, raw_v in d.items():
        nk = _normalize_steering_axis_key(raw_k)
        if nk is None or nk not in _STEERING_AXES_PLANAR:
            continue
        if _strict_json_bool(raw_v, key=str(raw_k)):
            acc += _STEERING_BOOL_AXIS_TO_UNIT[nk]
    n = float(np.linalg.norm(acc))
    if n < 1e-8:
        return None
    return steering_vector_xyz_unit((acc / n).astype(np.float32))


def _extract_dict_from_vlm_text(text: str) -> Optional[dict]:
    """Parse a JSON object from model output, preferring the last valid dict block."""
    if not text or not text.strip():
        return None
    s = text.strip()
    if "```" in s:
        chunks = s.split("```")
        for ch in chunks:
            ch = ch.strip()
            if ch.lower().startswith("json"):
                ch = ch[4:].lstrip()
            if ch.startswith("{") and "}" in ch:
                s = ch
                break

    starts = [i for i, c in enumerate(s) if c == "{"]
    if not starts:
        return None
    decoder = json.JSONDecoder()
    best_obj = None
    best_start = -1
    for start in starts:
        tail = s[start:]
        try:
            obj, _ = decoder.raw_decode(tail)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and start >= best_start:
            best_obj = obj
            best_start = start
    return best_obj


def verb_coords_dict_to_unit_vector(d: dict) -> Optional[np.ndarray]:
    """Parse ``{"verb": "manipulate"|"grasp"|"move", "coords": [x,y]}`` with ``x,y ∈ {-1,0,1}``.

    * ``manipulate`` or ``grasp`` (alias) → ``None`` (no in-plane steering cell; caller uses base / unguided policy).
    * ``move`` → unit 3-vector in the same **pre-** :func:`fix_libero_vlm_lateral_direction` frame
      as planar steering: ``x`` is viewer left (−1) / center (0) / right (+1); ``y`` is depth
      along the view axis with **−1 = closer to the camera**, **+1 = farther**, **0 = none**.

    Raises:
        ValueError: invalid ``verb``, missing ``coords`` for ``move``, or coords outside ``{-1,0,1}``.
    """
    verb_raw = d.get("verb")
    if verb_raw is None:
        raise ValueError("JSON must include string key 'verb'.")
    verb = str(verb_raw).strip().lower()
    if verb in ("manipulate", "grasp"):
        return None
    if verb != "move":
        raise ValueError(f"verb must be 'manipulate', 'grasp', or 'move', got {verb_raw!r}")
    coords = d.get("coords")
    if coords is None:
        raise ValueError("verb 'move' requires key 'coords' with two values in -1, 0, 1 each.")
    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
        raise ValueError("coords must be a two-element array [x, y].")

    def _tri(v: Any) -> int:
        t = int(round(float(v)))
        if t not in (-1, 0, 1):
            raise ValueError(f"each coord must be -1, 0, or 1; got {v!r}")
        return t

    x, y = _tri(coords[0]), _tri(coords[1])
    acc = np.zeros(3, dtype=np.float32)
    if x == -1:
        ra = CAMERA_LATERAL_TO_STEERING_KEY["left"]
        acc += _STEERING_BOOL_AXIS_TO_UNIT[ra]
    elif x == 1:
        ra = CAMERA_LATERAL_TO_STEERING_KEY["right"]
        acc += _STEERING_BOOL_AXIS_TO_UNIT[ra]
    if y == -1:
        acc += _STEERING_BOOL_AXIS_TO_UNIT["closer"]
    elif y == 1:
        acc += _STEERING_BOOL_AXIS_TO_UNIT["farther"]
    n = float(np.linalg.norm(acc))
    if n < 1e-8:
        return None
    return steering_vector_xyz_unit((acc / n).astype(np.float32))


def _overlay_gripper_depth_plumb_line_heuristic(
    image_rgb: np.ndarray,
    eef_pos_world: np.ndarray,
    *,
    show_crosshair: bool = True,
    show_plumb_line: bool = True,
    show_green_dot: bool = True,
    show_red_dot: bool = True,
    color_rgb: Tuple[int, int, int] = (40, 120, 255),
    line_alpha: float = 0.42,
    endpoint_dot_radius_px: Optional[int] = None,
    eef_dot_rgb: Tuple[int, int, int] = (35, 200, 85),
    table_dot_rgb: Tuple[int, int, int] = (230, 45, 45),
) -> np.ndarray:
    """Heuristic fallback: vertical column in image space (no camera model)."""
    from PIL import Image, ImageDraw

    from examples.vlm_steering.geometry.libero_plumb import (
        _stamp_disk_rgb,
        blend_gripper_axis_crosshair_on_rgb,
    )

    img = np.asarray(image_rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image_rgb must be (H, W, 3) uint8")
    p = np.asarray(eef_pos_world, dtype=np.float64).reshape(-1)
    if p.size < 2:
        raise ValueError("eef_pos_world must have at least 2 elements")
    h, w = int(img.shape[0]), int(img.shape[1])
    ex, ey = float(p[0]), float(p[1])
    ez = float(p[2]) if p.size > 2 else 0.0
    u = 0.5 * w - 40.0 * ey + 28.0 * ex
    u = int(np.clip(u, 4, w - 5))
    y0 = int(0.10 * h + 25.0 * max(0.0, 0.4 - min(0.4, -ez * 0.5 + 0.2)))
    y0 = int(np.clip(y0, 4, h // 2))
    y1 = h - 6
    dm = "line" if show_plumb_line else "dots"
    if dm == "dots":
        out_u8 = img.copy()
        if show_crosshair:
            out_u8 = blend_gripper_axis_crosshair_on_rgb(
                out_u8,
                u_grip=float(u),
                v_grip=float(y0),
                u_table=float(u),
                v_table=float(y1),
                color_rgb=color_rgb,
                line_alpha=line_alpha,
                enabled=True,
            )
        dot_r = int(endpoint_dot_radius_px) if endpoint_dot_radius_px is not None else max(6, min(w, h) // 38)
        dot_r = max(3, dot_r)
        if show_green_dot:
            sep = max(4.0, min(float(w), float(h)) * 0.034)
            gr = max(3, int(round(dot_r * 0.88)))
            _stamp_disk_rgb(out_u8, float(u) - 0.5 * sep, float(y0), gr, eef_dot_rgb)
            _stamp_disk_rgb(out_u8, float(u) + 0.5 * sep, float(y0), gr, eef_dot_rgb)
        if show_red_dot:
            _stamp_disk_rgb(out_u8, float(u), float(y1), dot_r, table_dot_rgb)
        return out_u8

    out_u8 = img.copy()
    if show_plumb_line:
        thick = max(2, min(w, h) // 100)
        over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        drw = ImageDraw.Draw(over)
        ca, cb, cc = int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2])
        a_line = int(255 * min(0.95, max(0.1, line_alpha)))
        drw.line([(u, y0), (u, y1)], fill=(ca, cb, cc, a_line), width=thick)
        oa = np.array(over, dtype=np.float32) / 255.0
        alpha = oa[:, :, 3:4]
        out = out_u8.astype(np.float32)
        out = out * (1.0 - alpha) + oa[:, :, :3] * 255.0 * alpha
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if show_crosshair:
        out_u8 = blend_gripper_axis_crosshair_on_rgb(
            out_u8,
            u_grip=float(u),
            v_grip=float(y0),
            u_table=float(u),
            v_table=float(y1),
            color_rgb=color_rgb,
            line_alpha=line_alpha,
            enabled=True,
        )

    if show_green_dot or show_red_dot:
        dot_r = int(endpoint_dot_radius_px) if endpoint_dot_radius_px is not None else max(6, min(w, h) // 38)
        dot_r = max(3, dot_r)
        if show_green_dot:
            sep = max(4.0, min(float(w), float(h)) * 0.034)
            gr = max(3, int(round(dot_r * 0.88)))
            _stamp_disk_rgb(out_u8, float(u) - 0.5 * sep, float(y0), gr, eef_dot_rgb)
            _stamp_disk_rgb(out_u8, float(u) + 0.5 * sep, float(y0), gr, eef_dot_rgb)
        if show_red_dot:
            _stamp_disk_rgb(out_u8, float(u), float(y1), dot_r, table_dot_rgb)
    return out_u8


def overlay_gripper_depth_plumb_line(
    image_rgb: np.ndarray,
    eef_pos_world: np.ndarray,
    *,
    depth_plumb_sim: Any = None,
    depth_plumb_obs: Optional[Dict[str, Any]] = None,
    color_rgb: Tuple[int, int, int] = (40, 120, 255),
    line_alpha: float = 0.42,
    endpoint_dot_radius_px: Optional[int] = None,
    eef_dot_rgb: Tuple[int, int, int] = (35, 200, 85),
    table_dot_rgb: Tuple[int, int, int] = (230, 45, 45),
    depth_plumb_layers: Any = None,
) -> np.ndarray:
    """Depth cue from gripper to table along world-vertical (same XY).

    **Overlay** is enabled only when ``depth_plumb_layers`` resolves to a non-empty token list after
    :func:`coerce_depth_plumb_layers`. The ``plumb_line`` / ``line`` / … token selects the translucent
    blue-segment renderer; otherwise the two-dot renderer is used. FoV uses MuJoCo vertical semantics
    with simulator ``cam_fovy`` (no overrides).

    When ``depth_plumb_sim`` and ``depth_plumb_obs`` (with ``agentview_image``) are set, use MuJoCo
    **agentview** projection + the same flip and ``resize_with_pad(224)`` math as
    :func:`examples.vlm_steering._common.image_pipeline.obs_to_vlm_input`. Otherwise use a legacy
    heuristic column in the image.
    """
    layers = coerce_depth_plumb_layers(depth_plumb_layers)
    if not layers:
        return np.asarray(image_rgb, dtype=np.uint8).copy()
    sc, sl, sg, sr = depth_plumb_layers_to_flags(layers)
    if not (sc or sl or sg or sr):
        return np.asarray(image_rgb, dtype=np.uint8).copy()
    geom_draw_mode = "line" if sl else "dots"
    if depth_plumb_sim is not None and depth_plumb_obs is not None and "agentview_image" in depth_plumb_obs:
        try:
            from examples.vlm_steering.geometry.libero_plumb import overlay_depth_plumb_geometric

            return overlay_depth_plumb_geometric(
                image_rgb,
                eef_pos_world,
                depth_plumb_sim,
                depth_plumb_obs,
                draw_mode=geom_draw_mode,
                color_rgb=color_rgb,
                line_alpha=line_alpha,
                endpoint_dot_radius_px=endpoint_dot_radius_px,
                eef_dot_rgb=eef_dot_rgb,
                table_dot_rgb=table_dot_rgb,
                show_crosshair=sc,
                show_plumb_line=sl,
                show_green_dot=sg,
                show_red_dot=sr,
                fov_convention="vertical",
                fov_degrees_override=None,
            )
        except Exception as e:
            warnings.warn(
                f"Geometric depth-plumb overlay failed ({e!r}); using heuristic overlay (often misaligned).",
                stacklevel=2,
            )
    return _overlay_gripper_depth_plumb_line_heuristic(
        image_rgb,
        eef_pos_world,
        show_crosshair=sc,
        show_plumb_line=sl,
        show_green_dot=sg,
        show_red_dot=sr,
        color_rgb=color_rgb,
        line_alpha=line_alpha,
        endpoint_dot_radius_px=endpoint_dot_radius_px,
        eef_dot_rgb=eef_dot_rgb,
        table_dot_rgb=table_dot_rgb,
    )


def extract_reasoning_and_direction_dict(text: str) -> tuple[str, Optional[dict]]:
    """
    Return (reasoning_text, direction_dict).

    Reasoning is all non-JSON text before the last valid JSON dict candidate.
    """
    if not text:
        return "", None
    s = text.strip()
    d = _extract_dict_from_vlm_text(s)
    if d is None:
        return s, None

    # Try to locate the same dict by raw-decoding from every '{' and taking the last matching dict.
    starts = [i for i, c in enumerate(s) if c == "{"]
    decoder = json.JSONDecoder()
    best_start = -1
    for start in starts:
        tail = s[start:]
        try:
            obj, _ = decoder.raw_decode(tail)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj == d and start >= best_start:
            best_start = start
    reasoning = s[:best_start].strip() if best_start >= 0 else ""
    return reasoning, d


def overlay_previous_action_arrow(
    image_rgb: np.ndarray,
    action_first3: np.ndarray,
    *,
    arrow_color: Tuple[int, int, int] = (0, 220, 255),
    min_norm: float = 1e-4,
) -> np.ndarray:
    """Draw a 2D arrow on the image approximating previous EE delta in robot frame."""
    from PIL import Image, ImageDraw, ImageFont

    img = np.asarray(image_rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image_rgb must be (H,W,3) uint8 RGB")
    v = np.asarray(action_first3, dtype=np.float64).reshape(-1)[:3]
    pil = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(pil)
    h, w = img.shape[0], img.shape[1]
    cx, cy = w // 2, int(h * 0.52)
    norm = float(np.linalg.norm(v))
    if norm < min_norm:
        return np.array(pil, dtype=np.uint8)

    # Map robot delta to image-plane direction (pixels: +x right, +y down).
    # Callers may pass an image flipped in both axes; projection matches that convention.
    sx = float(v[1])
    sy = float(v[0]) - 0.45 * float(v[2])
    sh = math.hypot(sx, sy)
    if sh < 1e-8:
        sx, sy, sh = 0.0, -1.0, 1.0
    sx /= sh
    sy /= sh
    L = float(min(w, h)) * min(0.22, 0.04 + 0.12 * min(norm, 1.0))
    x1, y1 = cx + sx * L, cy + sy * L
    draw.line([(cx, cy), (x1, y1)], fill=arrow_color, width=max(3, min(w, h) // 120))
    ah = max(8, int(L * 0.22))
    for sign in (-1.0, 1.0):
        bx = x1 + sign * sy * ah * 0.5 - sx * ah
        by = y1 - sign * sx * ah * 0.5 - sy * ah
        draw.line([(x1, y1), (bx, by)], fill=arrow_color, width=max(2, min(w, h) // 160))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    # draw.text((max(4, cx - 44), max(4, cy - 36)), "prev delta", fill=arrow_color, font=font)
    return np.array(pil, dtype=np.uint8)


def _build_vlm_prompt(
    task_description: Optional[str] = None,
    *,
    previous_action_json: Optional[str] = None,
) -> str:
    task_part = ""
    if task_description and task_description.strip():
        task_part = f"The task is: {task_description.strip()}\n\n"

    # Optional: include previous action JSON + arrow note (disabled — do not pass previous_action_json).
    # previous_action_part = (
    #     "Previous action context (JSON):\n"
    #     f"{previous_action_json}\n\n"
    #     "The image includes a cyan arrow indicating this previous action's first-3 motion direction.\n\n"
    #     if previous_action_json
    #     else ""
    # )
    previous_action_part = ""

    example = '{"left": false, "right": false, "closer": false, "farther": false}'

    return (
        f"{task_part}{previous_action_part}"
        "Consider what actions to take from the **camera POV** (horizontal / in-image plane only — do not suggest vertical motion):\n"
        "- `left` / `right`: viewer's left and right in the image (not the robot's left/right).\n"
        "- `closer` / `farther`: closer or farther to the camera (along the view axis).\n\n"
        "Output three sentences reasoning about where the gripper needs to move to make progress. Then, on the next line, "
        "output ONLY a single JSON object (valid JSON, double-quoted keys) with **exactly these four keys** "
        '(all keys must appear; use false when that direction does not apply): '
        '"left", "right", "closer", "farther". '
        "Do not include `up`, `down`, or any other keys. "
        "Each value must be the literal `true` or `false` (lowercase).\n\n"
        f"Example (replace booleans as needed):\n{example}\n\n"
        "No markdown fences and no additional keys.\n"
    )


def query_vlm_direction(
    image: np.ndarray,
    host: str = "localhost",
    port: int = 8000,
    model: str = "",
    timeout: float = 15.0,
    task_description: Optional[str] = None,
    previous_action: Optional[np.ndarray] = None,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
    min_p: float = 0.0,
    return_vis: bool = False,
    return_reasoning: bool = False,
    *,
    prompt_style: str = "planar",
    eef_pos_world: Optional[np.ndarray] = None,
    depth_plumb_sim: Any = None,
    depth_plumb_obs: Optional[dict] = None,
    depth_plumb_layers: Any = None,
) -> Union[str, tuple[str, np.ndarray], tuple[str, str], tuple[str, np.ndarray, str]]:
    """
    Send the current RGB image (and optional task language) to a VLM served by vllm (OpenAI-compatible API).

    image: (H, W, 3) uint8 RGB.
    task_description: if provided, included in the prompt so the VLM knows what task to steer toward.
    previous_action: optional; overlay + prompt injection disabled (call below commented out).
    return_vis: if True, also return the exact image sent to the VLM.
    return_reasoning: if True, also return extracted non-JSON reasoning text.

    ``prompt_style``: ``"planar"`` (default) or ``"verb_coords"`` / ``"verb_coords_one_stage"``
    (``verb``/``coords`` JSON; see :func:`verb_coords_dict_to_unit_vector`).
    Non-empty ``depth_plumb_layers`` (after :func:`coerce_depth_plumb_layers`) plus ``eef_pos_world``
    draws :func:`overlay_gripper_depth_plumb_line`. For LIBERO, pass ``depth_plumb_sim`` and
    ``depth_plumb_obs`` for a camera-consistent plumb.

    Sampling defaults follow Qwen-VL guidance (temperature, top_p, top_k, min_p); no repetition penalty.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required for VLM steering: pip install openai")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    vis = image
    _plumb_layers = coerce_depth_plumb_layers(depth_plumb_layers)
    _use_plumb_overlay = eef_pos_world is not None and len(_plumb_layers) > 0
    if _use_plumb_overlay:
        vis = overlay_gripper_depth_plumb_line(
            np.asarray(vis, dtype=np.uint8),
            eef_pos_world,
            depth_plumb_sim=depth_plumb_sim,
            depth_plumb_obs=depth_plumb_obs,
            depth_plumb_layers=_plumb_layers,
        )
    previous_action_json = None
    # if previous_action is not None:
    #     pa = np.asarray(previous_action, dtype=np.float64).reshape(-1)
    #     if pa.size >= 3:
    #         vis = overlay_previous_action_arrow(image, pa[:3])
    #         previous_action_json = json.dumps(
    #             {"previous_action": [float(x) for x in pa.tolist()]},
    #             separators=(",", ":"),
    #         )

    buf = io.BytesIO()
    from PIL import Image
    Image.fromarray(vis).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    base_url = f"http://{host}:{port}/v1"
    client = OpenAI(api_key="EMPTY", base_url=base_url)
    model_name = model or "default"
    ps = (prompt_style or "planar").strip().lower()
    if ps in (
        "verb_coords",
        "verb_coords_one_stage",
    ):
        from examples.vlm_steering.vlm_client.prompts import build_prompt as _build_registry_prompt

        prompt = _build_registry_prompt(
            ps,
            task_description,
            previous_action_json=None,
            overlay_depth_plumb=_use_plumb_overlay,
        )
    else:
        prompt = _build_vlm_prompt(task_description, previous_action_json=None)
    # Qwen-VL: temperature=0.6, top_p=0.95, min_p=0, top_k=40; no repetition penalty (omit).
    _common = dict(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        timeout=timeout,
    )
    try:
        response = client.chat.completions.create(
            **_common,
            extra_body={"top_k": top_k, "min_p": min_p},
        )
    except TypeError:
        response = client.chat.completions.create(**_common)
    text = (response.choices[0].message.content or "").strip()
    reasoning, _ = extract_reasoning_and_direction_dict(text)
    vis_uint8 = np.asarray(vis, dtype=np.uint8)
    if return_vis and return_reasoning:
        return text, vis_uint8, reasoning
    if return_vis:
        return text, vis_uint8
    if return_reasoning:
        return text, reasoning
    return text


def direction_text_to_unit_vector(text: str) -> Optional[np.ndarray]:
    """
    Parse the VLM reply as JSON, supporting two schemas:

    1) **Planar** — keys ``left``, ``right``, ``closer``, ``farther`` (booleans). See module docstring.

    2) **verb/coords** — ``{"verb": "manipulate"|"grasp"|"move", "coords": [x,y]`` with ``x,y ∈ {-1,0,1}`` if
       ``move``; see :func:`verb_coords_dict_to_unit_vector`.

    If the top-level object contains a ``verb`` key, the verb/coords path is used exclusively.

    Returns:
        Unit 3-vector, or ``None`` if the net intent is "no in-plane move" (planar all-false, move with
        ``[0,0]``, or ``verb`` is ``manipulate`` / ``grasp``).

    Raises:
        ValueError: Empty reply, unparseable JSON, duplicate keys (planar), or invalid verb/coords.
    """
    if not (text or "").strip():
        raise ValueError("VLM steering: empty model reply (expected JSON object).")
    _, d = extract_reasoning_and_direction_dict(text)
    if d is None:
        raise ValueError(
            "VLM steering: could not parse a JSON object from model reply:\n---\n"
            f"{text[:4000]}\n---"
        )

    if "verb" in d:
        try:
            return verb_coords_dict_to_unit_vector(d)
        except ValueError as err:
            raise ValueError("VLM steering: " + str(err)) from err

    # Map normalized axis -> raw key (for error messages) and value (planar only; up/down ignored)
    axis_to_entry: dict[str, tuple[str, Any]] = {}
    for raw_k, raw_v in d.items():
        nk = _normalize_steering_axis_key(raw_k)
        if nk is None:
            continue
        if nk not in _STEERING_AXES_PLANAR:
            continue
        if nk in axis_to_entry:
            raise ValueError(
                f"VLM steering: duplicate axis {nk!r} (keys {axis_to_entry[nk][0]!r} and {raw_k!r})."
            )
        axis_to_entry[nk] = (str(raw_k), raw_v)

    missing = _STEERING_AXES_PLANAR - set(axis_to_entry.keys())
    if missing:
        warnings.warn(
            "VLM steering: model JSON omitted some planar axis keys "
            f"{sorted(missing)}; treating them as false. Parsed keys: {list(d.keys())}.",
            stacklevel=2,
        )

    acc = np.zeros(3, dtype=np.float32)
    for axis in _STEERING_AXES_PLANAR:
        if axis not in axis_to_entry:
            continue
        raw_k, raw_v = axis_to_entry[axis]
        if _strict_json_bool(raw_v, key=raw_k):
            if axis in CAMERA_LATERAL_TO_STEERING_KEY:
                robot_axis = CAMERA_LATERAL_TO_STEERING_KEY[axis]
            else:
                robot_axis = axis
            acc += _STEERING_BOOL_AXIS_TO_UNIT[robot_axis]
    n = float(np.linalg.norm(acc))
    if n < 1e-8:
        return None
    return steering_vector_xyz_unit((acc / n).astype(np.float32))


def steering_vector_xyz_unit(direction: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Keep only the first three components, then L2-normalize. ``None`` stays ``None``; ~zero → ``None``."""
    if direction is None:
        return None
    v = np.asarray(direction, dtype=np.float32).reshape(-1)[:3]
    n = float(np.linalg.norm(v))
    if n < _STEERING_NORM_EPS:
        return None
    return (v / n).astype(np.float32)


def maybe_invert_steering_direction(direction: Optional[np.ndarray], invert: bool) -> Optional[np.ndarray]:
    """If ``invert`` is True, negate the steering unit vector (opposite VLM intent). ``None`` unchanged."""
    if direction is None or not invert:
        return direction
    return steering_vector_xyz_unit(-np.asarray(direction, dtype=np.float32))


def fix_libero_vlm_lateral_direction(direction: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Negate Libero EE axis 1 (lateral: + = robot right) on the parsed steering unit vector.

    ``obs_to_vlm_rgb`` applies a 180° flip (``[::-1, ::-1]``) before the VLM sees the image. Together
    with the camera↔EE left-right mapping in ``direction_text_to_unit_vector``, lateral deltas can
    appear left/right reversed in sim; negating axis 1 aligns motion with viewer intent for typical
    LIBERO agentview setups.

    Call after ``direction_text_to_unit_vector`` (and before scaling into env actions). Returns
    ``None`` if ``direction`` is ``None``.
    """
    if direction is None:
        return None
    out = np.asarray(direction, dtype=np.float32).reshape(-1)[:3].copy()
    out[1] *= -1.0
    return steering_vector_xyz_unit(out)


def build_noise_grid_unit_vectors(include_diagonals: bool = True) -> List[np.ndarray]:
    """
    Positive and negative unit vectors along axes (and optionally diagonals) for the first 3 dims.
    Returns list of (3,) float32 arrays, L2-normalized.
    """
    axes = [
        [1, 0, 0], [ -1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
    ]
    if include_diagonals:
        axes.extend([
            [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0],
            [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1],
            [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
        ])
    out = []
    for a in axes:
        v = np.array(a, dtype=np.float32)
        n = np.linalg.norm(v)
        if n > 1e-6:
            v = v / n
        out.append(v)
    return out


def build_steering_noise_seeds(
    grid_vectors: List[np.ndarray],
    horizon: int,
    noise_dim: int = 32,
    scale: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Build noise array of shape (n_seeds, 1, horizon, noise_dim).
    First 3 dimensions of each seed are set to scale * grid_vector; remaining dims are small random or zero.
    """
    n = len(grid_vectors)
    noise = np.zeros((n, 1, horizon, noise_dim), dtype=np.float32)
    for i, v in enumerate(grid_vectors):
        noise[i, 0, :, :3] = scale * v
        if noise_dim > 3 and rng is not None:
            noise[i, 0, :, 3:] = rng.standard_normal((horizon, noise_dim - 3)).astype(np.float32) * 0.1
    return noise


def steering_direction_to_pi0_initial_noise(
    direction: np.ndarray,
    *,
    horizon: int,
    noise_dim: int = 32,
    scale: float = 1.0,
) -> np.ndarray:
    """Map a 3D steering vector (typically unit) to Pi0 policy noise ``(1, horizon, noise_dim)``.

    The first three noise features at every timestep are ``scale * direction``; remaining features are zero.
    The denoising / ``infer`` forward then maps this structured noise to an action chunk.
    """
    noise = np.zeros((1, horizon, noise_dim), dtype=np.float32)
    d = np.asarray(direction, dtype=np.float32).reshape(3) * np.float32(scale)
    noise[0, :, :3] = d
    return noise


def build_steering_noise_seeds_random_dims(
    noise_dim: int,
    num_dims: int = 4,
    horizon: int = 50,
    scale: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sample widely in noise space: unit vectors along a random set of `num_dims` dimensions.
    For each chosen dimension we put +scale or -scale (2 seeds per dim), so n_seeds = 2 * num_dims.

    Returns noise with layout matching Policy.infer:
        (n_seeds, batch=1, action_horizon, noise_feature_dim)
    i.e. same as stacking n_seeds copies of (1, horizon, noise_dim) for Pi0 / openpi.
    """
    if rng is None:
        rng = np.random.default_rng()
    dims = rng.choice(noise_dim, size=min(num_dims, noise_dim), replace=False)
    n_seeds = 2 * len(dims)
    # (seed, batch, time, feature) — time = action_horizon, feature = 32-dim noise
    noise = np.zeros((n_seeds, 1, horizon, noise_dim), dtype=np.float32)
    for i, d in enumerate(dims):
        noise[2 * i, 0, :, d] = scale
        noise[2 * i + 1, 0, :, d] = -scale
    if rng is not None:
        # Small random on non-steering dims; assign on 2D slice so order is (horizon, k) not transposed
        other_mask = np.ones(noise_dim, dtype=bool)
        other_mask[dims] = False
        cols = np.flatnonzero(other_mask)
        k = len(cols)
        for i in range(n_seeds):
            rand_block = rng.standard_normal((horizon, k)).astype(np.float32) * 0.05
            # noise[i, 0] is (horizon, noise_dim); avoid noise[i, 0, :, cols] on 4D (can swap axes)
            noise[i, 0][:, cols] = rand_block
    return noise


# Best-of-N + IID noise batching live in ``noise_steering/`` (single implementation).
# Load by file path so we never ``import examples.vlm_steering`` package ``__init__`` from here during
# submodule load (avoids circular imports).
_sbon_path = pathlib.Path(__file__).resolve().parent / "noise_steering" / "steering_best_of_n.py"
_sbon_spec = importlib.util.spec_from_file_location(
    "_vlm_steering_best_of_n_exec", _sbon_path
)
if _sbon_spec is None or _sbon_spec.loader is None:
    raise RuntimeError(f"Cannot load steering_best_of_n from {_sbon_path}")
_sbon_mod = importlib.util.module_from_spec(_sbon_spec)
_sbon_spec.loader.exec_module(_sbon_mod)
build_iid_gaussian_noise_batch = _sbon_mod.build_iid_gaussian_noise_batch
select_best_noise_by_direction = _sbon_mod.select_best_noise_by_direction
infer_pi0_best_of_n_gaussian_noise = _sbon_mod.infer_pi0_best_of_n_gaussian_noise
