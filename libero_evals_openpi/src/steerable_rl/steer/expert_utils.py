"""Map expert action chunks to steering commands (7-D cumulative delta + gripper)."""

from __future__ import annotations

from typing import Any

import numpy as np

import steerable_rl.utils.vlm_utils as vlm_utils

_EPS = 1e-8


def gripper_absolute_from_chunk(
    gripper_col: np.ndarray,
    *,
    change_threshold: float = 1e-3,
) -> float:
    """Absolute gripper command for steering (dim 7).

    Matches steering-modularization / robosuite semantics: **0** = hold when the expert
    chunk does not meaningfully change gripper; otherwise use the terminal gripper target.
    """
    g = np.asarray(gripper_col, dtype=np.float64).reshape(-1)
    if g.size == 0:
        return 0.0
    if g.size == 1:
        return float(g[0])
    delta = float(g[-1] - g[0])
    if np.max(np.abs(np.diff(g))) < change_threshold and abs(delta) < change_threshold:
        return 0.0
    return float(g[-1])


def chunk_cumulative_to_7d(
    expert_chunk: np.ndarray,
    *,
    gripper_change_threshold: float = 1e-3,
) -> np.ndarray:
    """Cumulative expert motion as a 7-D vector (dims 0–5 delta, dim 6 absolute gripper)."""
    chunk = np.asarray(expert_chunk, dtype=np.float64)
    if chunk.ndim == 3:
        chunk = chunk[0]
    if chunk.ndim != 2 or chunk.shape[-1] < 7:
        raise ValueError(f"Expected expert chunk (H, 7+), got {chunk.shape}")

    pose_delta = np.sum(chunk[:, :6], axis=0)
    gripper = gripper_absolute_from_chunk(
        chunk[:, 6], change_threshold=gripper_change_threshold
    )
    out = np.zeros(7, dtype=np.float64)
    out[:6] = pose_delta
    out[6] = gripper
    return out


def translation_subspace_cosine(vec7: np.ndarray) -> float:
    """Cosine between the xyz translation subspace and the full 6-D pose delta.

    Equivalent to ``||translation|| / ||pose_6d||`` (projection energy ratio).
    """
    pose6 = np.asarray(vec7[:6], dtype=np.float64).reshape(6)
    trans = pose6[:3]
    n_pose = float(np.linalg.norm(pose6))
    n_trans = float(np.linalg.norm(trans))
    if n_pose < _EPS:
        return 0.0
    return n_trans / n_pose


def xyz_to_discrete_coords(xyz: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Map cumulative xyz delta to discrete ``{-1, 0, 1}`` steering coords."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(3)
    out = np.zeros(3, dtype=np.float64)
    for i, v in enumerate(xyz):
        if abs(v) < eps:
            out[i] = 0.0
        else:
            out[i] = float(np.sign(v))
    return out


def closest_cardinal_coords(xyz: np.ndarray) -> np.ndarray:
    """Discrete coords aligned with the closest cardinal direction."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(3)
    if np.linalg.norm(xyz) < _EPS:
        return np.zeros(3, dtype=np.float64)

    best_name = None
    best_cos = -1.0
    for name in ("forward", "backward", "left", "right", "up", "down"):
        d = vlm_utils.direction_to_vector(name)
        cos = float(np.dot(xyz, d) / (np.linalg.norm(xyz) * np.linalg.norm(d) + _EPS))
        if cos > best_cos:
            best_cos = cos
            best_name = name
    assert best_name is not None
    return vlm_utils.direction_to_vector(best_name)


def classify_expert_steering(
    expert_chunk: np.ndarray,
    *,
    manipulate_cosine_threshold: float,
    gripper_change_threshold: float = 1e-3,
    use_closest_cardinal: bool = True,
) -> tuple[bool, np.ndarray, np.ndarray, float]:
    """Return ``(manipulate, coords, vec7, subspace_cosine)``."""
    vec7 = chunk_cumulative_to_7d(
        expert_chunk, gripper_change_threshold=gripper_change_threshold
    )
    cos = translation_subspace_cosine(vec7)
    manipulate = cos >= manipulate_cosine_threshold
    if manipulate:
        coords = np.zeros(3, dtype=np.float64)
    elif use_closest_cardinal:
        coords = closest_cardinal_coords(vec7[:3])
    else:
        coords = xyz_to_discrete_coords(vec7[:3])
    return manipulate, coords, vec7, cos


def build_expert_steering_metadata(
  expert_chunk: np.ndarray,
  *,
  manipulate_cosine_threshold: float,
  gripper_change_threshold: float = 1e-3,
) -> dict[str, Any]:
    manipulate, coords, vec7, cos = classify_expert_steering(
        expert_chunk,
        manipulate_cosine_threshold=manipulate_cosine_threshold,
        gripper_change_threshold=gripper_change_threshold,
    )
    return {
        "manipulate": manipulate,
        "fine": manipulate,
        "coords": coords.tolist(),
        "cumulative_7d": vec7.tolist(),
        "subspace_cosine": cos,
    }
