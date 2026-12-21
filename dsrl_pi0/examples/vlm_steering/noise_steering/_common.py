"""
Shared Pi0 noise utilities for VLM steering (IID Gaussian batches + cosine scoring).

Defaults for call sites are documented per-method in ``vlm_steering/conf/noise/*.yaml``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def build_iid_gaussian_noise_batch(
    n_seeds: int,
    horizon: int,
    noise_dim: int = 32,
    *,
    scale: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """IID Gaussian noise per seed, shape ``(n_seeds, horizon, noise_dim)`` (OpenPI ``Policy.infer`` layout)."""
    if rng is None:
        rng = np.random.default_rng()
    return (
        rng.standard_normal((n_seeds, horizon, noise_dim)).astype(np.float32) * np.float32(scale)
    )


def _argmax_cosine_to_direction(vecs: np.ndarray, direction: np.ndarray) -> int:
    """``vecs`` is ``(n_seeds, 3)``. Pick seed index with highest cosine to ``direction``."""
    direction = np.asarray(direction, dtype=np.float32).reshape(3)
    v = np.asarray(vecs, dtype=np.float32)
    if v.ndim == 1:
        v = v[np.newaxis, :]
    norm_d = max(float(np.linalg.norm(direction)), 1e-8)
    norm_v = np.linalg.norm(v, axis=-1, keepdims=True)
    norm_v = np.where(norm_v > 1e-8, norm_v, 1.0)
    cos_sim = (v @ direction) / (norm_v.squeeze(-1) * norm_d)
    return int(np.argmax(cos_sim))


def select_best_noise_by_direction(
    all_actions: np.ndarray,
    current_eef_pos: np.ndarray,
    direction: np.ndarray,
    *,
    num_steps: int = 1,
    action_representation: str = "delta",
) -> int:
    """
    Pick the seed index whose EE motion best aligns (cosine) with ``direction``.

    ``all_actions``: ``(n_seeds, horizon, action_dim)``; first 3 dims are EE motion.
    """
    direction = np.asarray(direction, dtype=np.float32).reshape(3)
    current_eef_pos = np.asarray(current_eef_pos, dtype=np.float32).reshape(3)
    horizon = int(all_actions.shape[1])
    k = max(1, min(int(num_steps), horizon))

    if action_representation not in ("delta", "absolute"):
        raise ValueError(f"action_representation must be 'delta' or 'absolute', got {action_representation!r}")

    if k == 1:
        head = all_actions[:, 0, :3]
        if action_representation == "delta":
            vecs = head
        else:
            vecs = head - current_eef_pos[np.newaxis, :]
        return _argmax_cosine_to_direction(vecs, direction)

    if action_representation == "delta":
        step_deltas = np.asarray(all_actions[:, :k, :3], dtype=np.float32)
        total_delta = np.sum(step_deltas, axis=1)
        return _argmax_cosine_to_direction(total_delta, direction)

    positions = np.asarray(all_actions[:, :k, :3], dtype=np.float32)
    total_delta = positions[:, -1, :] - current_eef_pos[np.newaxis, :]
    return _argmax_cosine_to_direction(total_delta, direction)
