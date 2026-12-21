"""
Steering via Pi0 **flow inversion**: build a synthetic delta-action chunk along the VLM direction,
run ``Policy.infer_inverted_noise``, then forward ``infer`` with the recovered latent noise.

Contrasts with ``steering_direction_to_pi0_initial_noise`` (noise_direct), which writes the direction
into the first three noise features without inverting the flow.

Requires a JAX Pi0 checkpoint where ``Policy.infer_inverted_noise`` / ``_reconstruct_noise`` exist.
"""
from __future__ import annotations

from typing import Any, Tuple, Union

import numpy as np

__all__ = ["infer_pi0_steering_via_inverted_noise"]


def _probe_action_shape(agent_dp: Any, obs_pi_zero: dict) -> tuple[int, int]:
    out = agent_dp.infer(obs_pi_zero)
    a = np.asarray(out["actions"])
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2:
        raise RuntimeError(f"Unexpected infer actions shape: {a.shape}")
    return int(a.shape[0]), int(a.shape[1])


def _synthetic_steering_chunk(
    direction: np.ndarray,
    *,
    horizon: int,
    action_dim: int,
    per_step_delta_scale: float,
) -> np.ndarray:
    """**Delta actions only** — each row’s first 3 dims are a constant EE delta; LIBERO / Pi0 default.

    A global ``action_representation`` flag does not apply here yet; to support ``absolute`` targets,
    this helper would need a different construction (position targets along the ray).
    """
    d = np.asarray(direction, dtype=np.float32).reshape(3)
    n = float(np.linalg.norm(d))
    if n < 1e-8:
        raise ValueError("steering direction must be non-zero")
    d = (d / n).astype(np.float32)
    h = int(horizon)
    adim = int(action_dim)
    chunk = np.zeros((h, adim), dtype=np.float32)
    chunk[:, :3] = d * np.float32(per_step_delta_scale)
    if adim >= 7:
        chunk[:, 6] = -1.0
    return chunk


def infer_pi0_steering_via_inverted_noise(
    agent_dp: Any,
    obs_pi_zero: dict,
    direction: np.ndarray,
    *,
    horizon: int,
    per_step_action_scale: float = 1.0,
    invert_num_steps: int = 10,
    return_noise: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Map VLM steering direction → synthetic action chunk → inverted noise → ``infer`` actions.

    The synthetic chunk uses a constant per-timestep EE delta (first 3 action dims) and open gripper
    (-1) when ``action_dim >= 7``, matching typical Libero delta-action layout.

    Args:
        agent_dp: Trained OpenPI policy with ``infer`` and ``infer_inverted_noise``.
        obs_pi_zero: Observation dict passed to ``infer`` (same keys as training).
        direction: Unit or non-zero 3-vector; normalized internally.
        horizon: Ignored for chunk length: the synthetic chunk always uses the policy's native action
            horizon from a probe ``infer`` (kept for call-site parity with other steering helpers).
        per_step_action_scale: Magnitude of delta position per timestep in the synthetic chunk.
        invert_num_steps: ODE / solver steps for ``infer_inverted_noise``.
        return_noise: If True, return ``(actions, noise)`` with noise shape ``(1, H, D)``.

    Returns:
        ``actions`` array ``(H, action_dim)``, or ``(actions, noise)`` if ``return_noise``.
    """
    if not hasattr(agent_dp, "infer_inverted_noise"):
        raise NotImplementedError(
            "infer_pi0_steering_via_inverted_noise requires Policy.infer_inverted_noise "
            "(JAX Pi0 checkpoint with reconstruct_noise)."
        )
    _ = int(horizon)
    h_policy, adim = _probe_action_shape(agent_dp, obs_pi_zero)
    chunk = _synthetic_steering_chunk(
        direction,
        horizon=h_policy,
        action_dim=adim,
        per_step_delta_scale=float(per_step_action_scale),
    )
    inv = agent_dp.infer_inverted_noise(
        obs_pi_zero, actions=chunk, num_steps=int(invert_num_steps)
    )
    noise = np.asarray(inv["inverted_noise"], dtype=np.float32)
    if noise.ndim == 2:
        noise_b = noise[np.newaxis, ...]
    elif noise.ndim == 3:
        noise_b = noise
    else:
        raise RuntimeError(f"Unexpected inverted_noise shape: {noise.shape}")
    out = agent_dp.infer(obs_pi_zero, noise=noise_b)
    actions = np.asarray(out["actions"], dtype=np.float32)
    if actions.ndim == 3:
        actions = actions[0]
    actions = actions.astype(np.float32, copy=False)
    if return_noise:
        return actions, noise_b.astype(np.float32, copy=False)
    return actions
