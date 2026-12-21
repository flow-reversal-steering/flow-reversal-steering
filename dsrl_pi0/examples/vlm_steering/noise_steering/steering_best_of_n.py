"""
Best-of-N Gaussian noise: sample multiple Pi0 noise rows, ``infer`` in one batch, pick the action
chunk whose EE motion best matches the VLM direction (cosine).

Loaded with ``importlib``-friendly imports (see ``_load_common``) so ``vlm_steering.core`` can bind
without importing the ``examples.vlm_steering`` package (avoids circular imports).

Defaults live in ``vlm_steering/conf/noise/best_of_n.yaml``.
"""
from __future__ import annotations

import importlib.util
import pathlib
from typing import Optional

import numpy as np


def _load_common():
    """Load ``_common.py`` by path (works when this file is exec'd standalone)."""
    root = pathlib.Path(__file__).resolve().parent
    path = root / "_common.py"
    spec = importlib.util.spec_from_file_location("vlm_noise_steering_common", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_COMMON = _load_common()
build_iid_gaussian_noise_batch = _COMMON.build_iid_gaussian_noise_batch
select_best_noise_by_direction = _COMMON.select_best_noise_by_direction


def infer_pi0_best_of_n_gaussian_noise(
    agent_dp,
    obs_pi_zero: dict,
    direction: np.ndarray,
    current_eef_pos: np.ndarray,
    *,
    n_seeds: int,
    horizon: int,
    noise_dim: int = 32,
    noise_scale: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    score_num_steps: int = 5,
    action_representation: str = "delta",
) -> np.ndarray:
    """
    Sample ``n_seeds`` IID Gaussian noise tensors, one batched ``Policy.infer``, then pick the chunk
    with highest endpoint–direction cosine (``score_num_steps`` for net displacement when > 1).

    Returns:
        ``(horizon, action_dim)`` float32 actions for the best seed.
    """
    if rng is None:
        rng = np.random.default_rng()
    direction = np.asarray(direction, dtype=np.float32).reshape(3)
    current_eef_pos = np.asarray(current_eef_pos, dtype=np.float32).reshape(3)
    noise = build_iid_gaussian_noise_batch(
        n_seeds, horizon, noise_dim, scale=noise_scale, rng=rng
    )
    out = agent_dp.infer(obs_pi_zero, noise=noise)
    act = np.asarray(out["actions"])
    if act.ndim == 2:
        stacked = act[np.newaxis, ...]
    else:
        stacked = act
    best_idx = select_best_noise_by_direction(
        stacked,
        current_eef_pos,
        direction,
        num_steps=score_num_steps,
        action_representation=action_representation,
    )
    return stacked[best_idx].astype(np.float32, copy=False)


__all__ = [
    "build_iid_gaussian_noise_batch",
    "infer_pi0_best_of_n_gaussian_noise",
    "select_best_noise_by_direction",
]
