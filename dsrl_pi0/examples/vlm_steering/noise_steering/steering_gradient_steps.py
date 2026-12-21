"""
Finite-difference coordinate optimization in Pi0 noise space (sequential / “gradient” steering).

Mirrors ``vlm_steering/conf/noise/coord_opt.yaml`` (``pre_final_noise_std`` [legacy ``k``],
``fd_delta``, ``max_iters``, ``score_num_steps``, ``action_representation``).

The legacy module ``examples/vlm_noise_coordinate_optimize.py`` re-exports this implementation
for older imports.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np


def _endpoint_displacement(
    actions_1d: np.ndarray,
    current_eef_pos: np.ndarray,
    *,
    num_steps: int,
    action_representation: str,
) -> np.ndarray:
    """Net EE displacement over the first ``num_steps`` rows."""
    a = np.asarray(actions_1d, dtype=np.float32)
    horizon = int(a.shape[0])
    k = max(1, min(int(num_steps), horizon))
    eef = np.asarray(current_eef_pos, dtype=np.float32).reshape(3)

    if action_representation == "delta":
        return np.sum(a[:k, :3], axis=0).astype(np.float32)
    if action_representation == "absolute":
        return (a[k - 1, :3] - eef).astype(np.float32)
    raise ValueError(f"action_representation must be 'delta' or 'absolute', got {action_representation!r}")


def _scalar_cosine_to_direction(endpoint_delta: np.ndarray, direction: np.ndarray) -> float:
    u = np.asarray(endpoint_delta, dtype=np.float32).reshape(3)
    d = np.asarray(direction, dtype=np.float32).reshape(3)
    nu = float(np.linalg.norm(u))
    nd = float(np.linalg.norm(d))
    if nu < 1e-8 or nd < 1e-8:
        return 0.0
    return float(np.dot(u, d) / (nu * nd))


def _score_actions(
    actions_1d: np.ndarray,
    current_eef_pos: np.ndarray,
    direction: np.ndarray,
    *,
    score_num_steps: int,
    action_representation: str,
) -> float:
    disp = _endpoint_displacement(
        actions_1d,
        current_eef_pos,
        num_steps=score_num_steps,
        action_representation=action_representation,
    )
    return _scalar_cosine_to_direction(disp, direction)


def infer_pi0_coordinate_optimize_noise(
    agent_dp,
    obs_pi_zero: dict,
    direction: np.ndarray,
    current_eef_pos: np.ndarray,
    *,
    horizon: int,
    noise_dim: int = 32,
    fd_delta: float = 0.05,
    step_length: Optional[float] = None,
    max_iters: int = 2,
    pre_final_noise_std: float = 0.1,
    noise_sample_rng: Optional[np.random.Generator] = None,
    score_num_steps: int = 5,
    action_representation: str = "delta",
    debug_each_step: bool = False,
    debug_label: str = "",
    return_noise: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Optimize noise starting at zeros: central-difference gradient per noise axis, then
    ``max_iters`` normalized-gradient steps.  ``pre_final_noise_std`` (``σ``) couples (1) the
    default length of each normalized update as ``(1-σ)/2`` when ``step_length`` is None, and
    (2) optional i.i.d. ``N(0, σ)`` noise on the full tensor before the final ``infer`` if
    ``σ > 0``.
    """
    direction = np.asarray(direction, dtype=np.float32).reshape(3)
    current_eef_pos = np.asarray(current_eef_pos, dtype=np.float32).reshape(3)
    h = int(horizon)
    d = int(noise_dim)
    n_iters = max(1, int(max_iters))
    sigma = float(pre_final_noise_std)
    if step_length is None:
        step_length = float((1.0 - sigma) / 2.0)
    step_length = float(step_length)
    prefix = debug_label.strip() + " " if debug_label.strip() else ""

    noise = np.zeros((1, h, d), dtype=np.float32)

    def _print_step_cosine(step_1based: int, actions_1d: np.ndarray) -> None:
        cos = _score_actions(
            actions_1d,
            current_eef_pos,
            direction,
            score_num_steps=score_num_steps,
            action_representation=action_representation,
        )
        print(f"{prefix}[vlm_sequential] step {step_1based}/{n_iters} endpoint_cosine={cos:.6f}")

    for it in range(n_iters):
        n_batch = 1 + 2 * d
        batch = np.zeros((n_batch, h, d), dtype=np.float32)
        batch[0] = noise[0]
        for i in range(d):
            p = noise[0].copy()
            p[:, i] += np.float32(fd_delta)
            batch[1 + i] = p
            m = noise[0].copy()
            m[:, i] -= np.float32(fd_delta)
            batch[1 + d + i] = m

        out = agent_dp.infer(obs_pi_zero, noise=batch)
        act = np.asarray(out["actions"])
        if act.ndim == 2:
            act = act[np.newaxis, ...]

        grad = np.zeros(d, dtype=np.float32)
        denom = np.float32(2.0 * fd_delta)
        for i in range(d):
            s_plus = _score_actions(
                act[1 + i],
                current_eef_pos,
                direction,
                score_num_steps=score_num_steps,
                action_representation=action_representation,
            )
            s_minus = _score_actions(
                act[1 + d + i],
                current_eef_pos,
                direction,
                score_num_steps=score_num_steps,
                action_representation=action_representation,
            )
            grad[i] = np.float32((s_plus - s_minus) / float(denom))

        gn = float(np.linalg.norm(grad))
        if gn < 1e-8:
            if debug_each_step:
                _print_step_cosine(it + 1, act[0])
            break
        step = np.float32(step_length) / np.float32(gn)
        for i in range(d):
            noise[0, :, i] += step * grad[i]

        if debug_each_step:
            out_step = agent_dp.infer(obs_pi_zero, noise=noise)
            act_step = np.asarray(out_step["actions"])
            if act_step.ndim == 3:
                act_step = act_step[0]
            _print_step_cosine(it + 1, act_step)

    if sigma > 0.0:
        rng = noise_sample_rng if noise_sample_rng is not None else np.random.default_rng()
        noise = noise + rng.standard_normal(noise.shape).astype(np.float32) * np.float32(sigma)

    out_final = agent_dp.infer(obs_pi_zero, noise=noise)
    act_final = np.asarray(out_final["actions"])
    if act_final.ndim == 3:
        act_final = act_final[0]
    actions_out = act_final.astype(np.float32, copy=False)
    if return_noise:
        return actions_out, np.copy(noise)
    return actions_out


__all__ = ["infer_pi0_coordinate_optimize_noise"]
