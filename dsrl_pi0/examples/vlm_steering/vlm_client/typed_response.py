"""Caller-labeled envelopes ``{type, response}``; ``type`` is set by the client, not the model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from examples.vlm_steering.core import (
    CAMERA_LATERAL_TO_STEERING_KEY,
    direction_text_to_unit_vector,
    fix_libero_vlm_lateral_direction,
    maybe_invert_steering_direction,
    steering_bool_dict_to_unit_vector,
    steering_vector_xyz_unit,
)

from .reply_parse import _extract_dict_from_vlm_text

__all__ = [
    "VLM_RESPONSE_TYPE_PLANAR_DIRECTION_CORE",
    "VLM_RESPONSE_TYPE_PLANAR_DIRECTION_PACKAGED",
    "VLM_RESPONSE_TYPE_TWO_AXIS_PACKAGED",
    "ParsedSteeringAction",
    "libero_steering_gripper_only_merge_base",
    "libero_steering_parse_base_kwargs",
    "make_vlm_response_envelope",
    "merge_masked_steering_with_base",
    "parse_steering_from_raw_response",
    "parse_vlm_steering_envelope",
    "qpos_to_libero_merge_base",
    "sample_libero_base_action",
]

VLM_RESPONSE_TYPE_PLANAR_DIRECTION_PACKAGED = "planar_direction_packaged"
VLM_RESPONSE_TYPE_PLANAR_DIRECTION_CORE = "planar_direction_core"
VLM_RESPONSE_TYPE_TWO_AXIS_PACKAGED = "two_axis_packaged"

_PLANAR = frozenset(
    {VLM_RESPONSE_TYPE_PLANAR_DIRECTION_PACKAGED, VLM_RESPONSE_TYPE_PLANAR_DIRECTION_CORE}
)
_TWO_AXIS = frozenset({VLM_RESPONSE_TYPE_TWO_AXIS_PACKAGED})


@dataclass
class ParsedSteeringAction:
    envelope: dict[str, Any]
    masked_action: np.ndarray
    final_action: np.ndarray
    unit_direction: Optional[np.ndarray]
    use_base_only: bool


def make_vlm_response_envelope(response_type: str, raw_model_text: str) -> dict[str, Any]:
    return {"type": response_type, "response": {"raw": raw_model_text}}


def sample_libero_base_action(
    action_dim: int,
    rng: Optional[np.random.Generator] = None,
    *,
    position_scale: float = 0.0,
) -> np.ndarray:
    """LIBERO 7-D template: position deltas 0; gripper **0** = hold (see module note on PandaGripper)."""
    a = np.zeros(action_dim, dtype=np.float32)
    if position_scale > 0.0 and rng is not None:
        a[: min(3, action_dim)] = rng.standard_normal(3).astype(np.float32) * np.float32(position_scale)
    # Gripper: robosuite ``PandaGripper.format_action`` applies ``speed * np.sign(action)`` per step;
    # ``np.sign(0) == 0`` → no change to internal gripper command → **hold**. Not raw qpos, not a
    # static inverse from ``robot0_gripper_qpos`` (joint space). See ``robosuite/models/grippers/panda_gripper.py``.
    if action_dim >= 7:
        a[6] = 0.0
    return a


def qpos_to_libero_merge_base(qpos: np.ndarray, action_dim: int) -> np.ndarray:
    """Fill a Libero-sized action merge template from ``obs_to_qpos``-style **proprio** (pose + gripper qpos).

    Copies the first six components (EEF pos + axis-angle) into the leading action dims. The gripper
    **policy** slot is set to **0** (hold this control tick under robosuite incremental gripper control),
    never raw ``robot0_gripper_qpos`` values.
    """
    q = np.asarray(qpos, dtype=np.float32).reshape(-1)
    ad = int(action_dim)
    out = sample_libero_base_action(ad, None, position_scale=0.0)
    if q.size <= 0:
        return out
    n_pose = min(6, ad, int(q.size))
    if n_pose > 0:
        out[:n_pose] = q[:n_pose]
    if ad >= 1:
        out[ad - 1] = np.float32(0.0)
    return out


def libero_steering_gripper_only_merge_base(qpos_vec: np.ndarray, action_dim: int) -> np.ndarray:
    """Merge base: zeros for non-gripper dims; gripper policy dim **0** (hold), not qpos.

    ``qpos_vec`` is kept for API compatibility with callers that already pass ``obs_to_qpos``; only
    pose components could be merged in future; gripper remains **hold** per robosuite semantics.
    """
    _ = qpos_vec
    ad = int(action_dim)
    base = sample_libero_base_action(ad, None, position_scale=0.0)
    if ad >= 1:
        base[ad - 1] = np.float32(0.0)
    return base


def merge_masked_steering_with_base(masked: np.ndarray, base: np.ndarray) -> np.ndarray:
    out = np.asarray(base, dtype=np.float32).copy()
    m = np.asarray(masked, dtype=np.float32).reshape(-1)
    for i in range(min(out.size, m.size)):
        if m[i] != -1.0:
            out[i] = m[i]
    return out


def _invalid(action_dim: int) -> tuple[np.ndarray, None]:
    return np.full(action_dim, -1.0, dtype=np.float32), None


def _masked_from_unit(
    direction: Optional[np.ndarray], action_dim: int, steer_scale: float, invert: bool
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    inv = _invalid(action_dim)
    if direction is None:
        return inv
    try:
        direction = fix_libero_vlm_lateral_direction(direction)
        direction = steering_vector_xyz_unit(direction)
        direction = maybe_invert_steering_direction(direction, invert)
        if direction is None:
            return inv
        d = np.asarray(direction, dtype=np.float32).reshape(3)
    except ValueError:
        return inv
    masked = np.full(action_dim, -1.0, dtype=np.float32)
    masked[:3] = d * np.float32(steer_scale)
    if action_dim >= 7:
        masked[6] = -1.0
    return masked, d


def _planar_masked(
    raw: str, action_dim: int, steer_scale: float, invert: bool
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    try:
        direction = direction_text_to_unit_vector(raw)
    except ValueError:
        return _invalid(action_dim)
    return _masked_from_unit(direction, action_dim, steer_scale, invert)


def _two_axis_raw_to_unit(raw: str) -> Optional[np.ndarray]:
    d = _extract_dict_from_vlm_text(raw)
    if d is None:
        return None
    ax1_v = ax2_v = None
    for k, v in d.items():
        lk = str(k).strip().lower()
        if lk == "ax1":
            ax1_v = v
        elif lk == "ax2":
            ax2_v = v
    if ax1_v is None or ax2_v is None:
        return None
    ax1 = str(ax1_v).strip().lower()
    ax2 = str(ax2_v).strip().lower()
    if ax1 not in frozenset({"left", "right", "none"}) or ax2 not in frozenset(
        {"closer", "farther", "none"}
    ):
        return None
    # Same camera→EE lateral swap as ``direction_text_to_unit_vector`` (planar JSON).
    bd: dict[str, bool] = {}
    if ax1 in CAMERA_LATERAL_TO_STEERING_KEY:
        bd[CAMERA_LATERAL_TO_STEERING_KEY[ax1]] = True
    if ax2 == "closer":
        bd["closer"] = True
    elif ax2 == "farther":
        bd["farther"] = True
    return steering_bool_dict_to_unit_vector(bd)


def _two_axis_masked(
    raw: str, action_dim: int, steer_scale: float, invert: bool
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    return _masked_from_unit(_two_axis_raw_to_unit(raw), action_dim, steer_scale, invert)


def parse_vlm_steering_envelope(
    envelope: dict[str, Any],
    *,
    action_dim: int,
    steer_scale: float,
    invert_steering: bool = False,
    base_action: Optional[np.ndarray] = None,
    base_from_qpos: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    base_position_jitter: float = 0.0,
) -> ParsedSteeringAction:
    if base_action is not None and base_from_qpos is not None:
        raise ValueError("Pass at most one of base_action and base_from_qpos.")
    if base_action is None and base_from_qpos is not None:
        base = qpos_to_libero_merge_base(base_from_qpos, int(action_dim))
    elif base_action is None:
        base = sample_libero_base_action(action_dim, rng, position_scale=base_position_jitter)
    else:
        base = np.asarray(base_action, dtype=np.float32).reshape(-1).copy()
    if base.size != action_dim:
        raise ValueError(f"base_action dim {base.size} != action_dim {action_dim}")

    typ = envelope.get("type")
    payload = envelope.get("response")
    raw = payload.get("raw") if isinstance(payload, dict) else None
    if not isinstance(raw, str):
        masked = np.full(action_dim, -1.0, dtype=np.float32)
        unit = None
    elif typ in _PLANAR:
        masked, unit = _planar_masked(raw, action_dim, steer_scale, invert_steering)
    elif typ in _TWO_AXIS:
        masked, unit = _two_axis_masked(raw, action_dim, steer_scale, invert_steering)
    else:
        masked = np.full(action_dim, -1.0, dtype=np.float32)
        unit = None
    use_base_only = bool(np.all(masked == -1.0))
    final = merge_masked_steering_with_base(masked, base)
    return ParsedSteeringAction(envelope, masked, final, unit, use_base_only)


def parse_steering_from_raw_response(
    *, response_type: str, raw_model_text: str, **kwargs: Any
) -> ParsedSteeringAction:
    return parse_vlm_steering_envelope(
        make_vlm_response_envelope(response_type, raw_model_text), **kwargs
    )


def libero_steering_parse_base_kwargs(
    *,
    steering_prompt_name: str,
    vlm_eef_state_base: bool,
    qpos_vec: np.ndarray,
    action_dim: int,
    rng: Optional[Any] = None,
) -> dict[str, Any]:
    """Build ``base_action`` for :func:`parse_vlm_steering_envelope` on LIBERO.

    When ``vlm_eef_state_base`` is true or the prompt is verb/coords, the merge base is
    :func:`libero_steering_gripper_only_merge_base`: non-gripper dims are zero; the last dim is
    **0** (robosuite PandaGripper **hold** for this tick — not ``robot0_gripper_qpos``). Otherwise
    the template is :func:`sample_libero_base_action` only.
    """
    from .prompts import VERB_COORDS_STYLE_PROMPTS

    pn = str(steering_prompt_name).strip().lower()
    use_gripper_from_state = bool(vlm_eef_state_base) or (pn in VERB_COORDS_STYLE_PROMPTS)
    if use_gripper_from_state:
        return {
            "base_action": libero_steering_gripper_only_merge_base(
                np.asarray(qpos_vec, dtype=np.float32), int(action_dim)
            )
        }
    return {"base_action": sample_libero_base_action(int(action_dim), rng, position_scale=0.0)}
