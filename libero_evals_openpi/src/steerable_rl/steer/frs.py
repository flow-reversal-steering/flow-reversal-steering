"""Flow-reversal steering (FRS): noise from expert chunk, denoise to policy actions."""

from __future__ import annotations

from typing import Any

import numpy as np

from steerable_rl.steer.config import VlmSteeringConfig


def policy_action_horizon(policy) -> int:
    """Action chunk length the loaded policy was trained with."""
    model = policy._model
    horizon = getattr(model, "action_horizon", None)
    if horizon is None:
        raise AttributeError("Policy model has no action_horizon attribute")
    return int(horizon)


def align_expert_actions(actions: np.ndarray, horizon: int) -> np.ndarray:
    """Trim or pad expert actions to ``(batch, horizon, dim)`` for FRS."""
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.shape[1] > horizon:
        arr = arr[:, :horizon, ...]
    elif arr.shape[1] < horizon:
        pad = np.zeros((arr.shape[0], horizon - arr.shape[1], arr.shape[2]), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=1)
    return arr


def _noising_sample_kwargs(cfg: VlmSteeringConfig) -> dict[str, Any]:
    return {
        "num_steps": cfg.noising_num_steps,
        "t_start": cfg.noising_t_start,
        "t_end": cfg.noising_t_end,
    }


def reverse_infer_noises(
    policy,
    policy_obs: dict,
    unnormalized_expert_action: np.ndarray,
    cfg: VlmSteeringConfig,
) -> np.ndarray:
    """Recover noise by reverse-diffusing from a fixed expert action chunk."""
    horizon = policy_action_horizon(policy)
    obs_with_action = dict(policy_obs)
    actions = align_expert_actions(unnormalized_expert_action, horizon)
    obs_with_action["actions"] = actions
    result = policy.reverse_infer(
        obs_with_action,
        sample_kwargs=_noising_sample_kwargs(cfg),
    )
    return np.array(result["noise"])


def denoise_with_noise(
    policy,
    policy_obs: dict,
    noises: np.ndarray,
    cfg: VlmSteeringConfig,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Forward denoise from ``noises``; pad action dims 7+ with i.i.d. Gaussian noise."""
    horizon = policy_action_horizon(policy)
    noises = np.asarray(noises, dtype=np.float32)
    if noises.ndim == 2:
        noises = noises[np.newaxis, ...]
    if noises.shape[1] > horizon:
        noises = noises[:, :horizon, ...]
    elif noises.shape[1] < horizon:
        pad = np.zeros(
            (noises.shape[0], horizon - noises.shape[1], noises.shape[2]),
            dtype=noises.dtype,
        )
        noises = np.concatenate([noises, pad], axis=1)
    noises = noises.copy()
    if noises.shape[-1] > 7:
        noises[..., 7:] = rng.normal(size=noises[..., 7:].shape)
    # policy.infer merges **kwargs into sample_actions (no ``sample_kwargs=`` arg).
    outputs = policy.infer(
        policy_obs,
        noise=noises,
        num_steps=cfg.denoising_num_steps,
    )
    actions = np.asarray(outputs["actions"])
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    return actions


def _as_action_chunk(actions: np.ndarray) -> np.ndarray:
    arr = np.asarray(actions)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def partial_noise_and_denoise(
    policy,
    policy_obs: dict,
    unnormalized_expert_action: np.ndarray,
    cfg: VlmSteeringConfig,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Partial-noising baseline: interpolate the reference with Gaussian noise, then denoise.

    OpenPI uses t=1 for noise and t=0 for the action, so paper t=0.5 is the midpoint
    ``x = 0.5 * noise + 0.5 * normalized_action``. Denoising then runs ``partial_noise_num_steps``
    steps of size ``partial_noise_t / partial_noise_num_steps``.
    """
    horizon = policy_action_horizon(policy)
    actions = align_expert_actions(unnormalized_expert_action, horizon)
    obs_with_action = dict(policy_obs)
    obs_with_action["actions"] = actions
    normalized = np.asarray(policy.normalize_actions(obs_with_action), dtype=np.float32)
    if normalized.ndim == 2:
        normalized = normalized[np.newaxis, ...]
    noise = rng.normal(size=normalized.shape).astype(np.float32)
    t = float(cfg.partial_noise_t)
    partial = (t * noise + (1.0 - t) * normalized).astype(np.float32)
    outputs = policy.infer(
        policy_obs,
        noise=partial,
        num_steps=cfg.partial_noise_num_steps,
        t_start=t,
    )
    return _as_action_chunk(outputs["actions"]), partial


def cosine_scores(samples: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Cosine similarity of each sample action chunk to the VLM reference chunk."""
    samples = np.asarray(samples, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples[np.newaxis, ...]
    if reference.ndim == 3:
        reference = reference[0]
    ref = reference[..., :7].reshape(-1)
    ref_norm = float(np.linalg.norm(ref))
    scores = np.empty((samples.shape[0],), dtype=np.float32)
    for i, sample in enumerate(samples):
        vec = np.asarray(sample, dtype=np.float32)[..., :7].reshape(-1)
        n = min(vec.shape[0], ref.shape[0])
        denom = float(np.linalg.norm(vec[:n])) * ref_norm
        scores[i] = 0.0 if denom == 0.0 else float(np.dot(vec[:n], ref[:n]) / denom)
    return scores


def sample_and_rank(
    policy,
    policy_obs: dict,
    unnormalized_expert_action: np.ndarray,
    cfg: VlmSteeringConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample-and-rank baseline: draw N policy chunks and keep the one closest to the VLM action."""
    count = int(cfg.best_of_n_num_samples)
    outputs = policy.infer_multiple(
        policy_obs,
        count,
        num_steps=cfg.denoising_num_steps,
    )
    samples = np.asarray(outputs["actions"])
    if samples.ndim == 4 and samples.shape[1] == 1:
        samples = samples[:, 0]
    reference = align_expert_actions(unnormalized_expert_action, samples.shape[-2] if samples.ndim == 3 else policy_action_horizon(policy))
    scores = cosine_scores(samples, reference)
    best = int(np.argmax(scores))
    chosen = _as_action_chunk(samples[best])
    # Noise is not recovered by this baseline; store zeros so rollout logs stay shaped.
    horizon = policy_action_horizon(policy)
    noises = np.zeros((1, horizon, 32), dtype=np.float32)
    return chosen, noises, best
