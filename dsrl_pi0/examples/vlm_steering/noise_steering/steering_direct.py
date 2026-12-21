"""
**steering_direct**: use a full Pi0 action chunk from the VLM when provided; otherwise one IID
Gaussian noise sample + ``Policy.infer`` (see ``noise_inference.steering_direct`` in YAML).

Typical when a VLM emits ``(action_dim,)`` or ``(horizon, action_dim)`` actions; the JSON
direction-only path does not populate ``vlm_action_chunk``.
"""
from __future__ import annotations

from typing import Optional

import importlib.util
import pathlib

import numpy as np


def _load_common():
    root = pathlib.Path(__file__).resolve().parent
    path = root / "_common.py"
    spec = importlib.util.spec_from_file_location("vlm_noise_steering_common_sd", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_COMMON = _load_common()
build_iid_gaussian_noise_batch = _COMMON.build_iid_gaussian_noise_batch


def infer_pi0_steering_direct(
    agent_dp,
    obs_pi_zero: dict,
    vlm_action_chunk: Optional[np.ndarray],
    *,
    horizon: int,
    noise_dim: int = 32,
    noise_scale: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    If ``vlm_action_chunk`` is set and non-empty, return it as ``(horizon, action_dim)`` (tile/pad).

    If ``None`` or empty, sample Gaussian noise and return ``infer`` actions.
    """
    h = int(horizon)
    if h <= 0:
        raise ValueError(f"horizon must be positive, got {horizon!r}")

    if vlm_action_chunk is not None:
        a = np.asarray(vlm_action_chunk, dtype=np.float32)
        if a.size == 0:
            pass
        else:
            if a.ndim == 1:
                a = a.reshape(1, -1)
            if a.ndim != 2:
                raise ValueError(
                    f"vlm_action_chunk must be 1D or 2D after reshape, got shape {a.shape}"
                )
            n_t, _adim = a.shape
            if n_t >= h:
                return np.ascontiguousarray(a[:h], dtype=np.float32)
            if n_t == 1:
                return np.repeat(a, h, axis=0).astype(np.float32, copy=False)
            pad = h - n_t
            last = a[-1:]
            return np.concatenate([a, np.repeat(last, pad, axis=0)], axis=0).astype(
                np.float32, copy=False
            )

    if rng is None:
        rng = np.random.default_rng()
    noise = build_iid_gaussian_noise_batch(1, h, noise_dim, scale=noise_scale, rng=rng)
    out = agent_dp.infer(obs_pi_zero, noise=noise)
    act = np.asarray(out["actions"])
    if act.ndim == 2:
        return act.astype(np.float32, copy=False)
    if act.ndim == 3 and act.shape[0] == 1:
        return act[0].astype(np.float32, copy=False)
    raise RuntimeError(f"Unexpected infer actions shape: {act.shape}")


__all__ = ["infer_pi0_steering_direct"]
