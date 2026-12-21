"""Utilities for the 4-phase VLM-steered DSRL pipeline.

Phase 1 (mandatory) — **VLM steering stage**: roll out with ``vlm_steering_mode=noise_inversion``
  until ``target_successes`` successful trajectories have been recorded. Successful trajectories
  are inserted into ``online_replay_buffer`` and ``success_replay_buffer``. Failed trajectories are
  inserted into ``online_replay_buffer`` unless ``phase1_omit_failures_from_rl_buffer`` is set
  (then phase-1 failures are **not** added to either buffer, so they never feed DSBC / later RL).
  Optionally
  runs ``perform_control_eval`` every ``eval_interval_env_steps`` env steps as a baseline.

Phase 2 (optional, K=0 disables) — **DSBC**: K NLL gradient steps on the noise actor using
  ``success_replay_buffer`` (BC on the SAC actor in noise-space). Same loss as the BC penalty
  in Phase 4 (TanhNormal NLL via :func:`_tanh_normal_log_prob`), with a configurable scalar
  weight so the same JIT can serve both phases.

Phase 3 (optional, N=0 disables) — **Critic warmup on DSBC**: N critic-only updates on
  ``success_replay_buffer`` after DSBC, so the Q-function is informed before any actor SAC step.
  Uses ``PixelSACLearner.update_critic_only`` (actor / temperature frozen).

Phase 4 — **RL with BC weight (TD3+BC, "A minimalist approach")**: combined-loss SAC + BC actor
  step, exactly as in the TD3+BC paper (Fujimoto & Gu, 2021). Each gradient step optimises
  ``L_actor = L_SAC + bc_weight · L_BC_NLL`` in a *single* Adam update (so the two terms share
  optimiser state, unlike a chained two-step variant). The BC batch is sampled from
  ``success_replay_buffer`` (``bc_mode='success'``) or ``online_replay_buffer``
  (``bc_mode='all'``). Setting ``bc_weight=0`` recovers vanilla DSRL via the agent's own
  ``update`` method.

``collect_traj`` / ``add_online_data_to_buffer`` / ``perform_control_eval`` are local copies
in ``vlm_steering.training._rollout`` — this package is self-contained and intentionally has
**no** runtime dependency on ``examples.train_utils_sim_variable*`` or ``examples.train_bc_then_dsrl``.
"""
from __future__ import annotations

import functools
import os
from collections import deque
from typing import Optional

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from jaxrl2.data.augmentations import batched_random_crop, color_transform
from jaxrl2.agents.pixel_sac.critic_updater import update_critic
from jaxrl2.agents.pixel_sac.temperature_updater import update_temperature
from jaxrl2.utils.target_update import soft_target_update

from ._rollout import (
    add_online_data_to_buffer,
    collect_traj,
    perform_control_eval,
)
from ._render import LivePreview, log_vlm_traj_to_wandb


def _exploration_outcome_window(variant) -> int:
    return max(1, int(variant.get("exploration_outcome_window", 50)))


def _record_exploration_outcome(outcomes: deque, traj: dict) -> None:
    outcomes.append((int(traj["env_steps"]), bool(traj["is_success"])))


def _exploration_outcome_moving_average_metrics(outcomes: deque) -> dict[str, float]:
    if not outcomes:
        return {}
    lengths = [length for length, _ in outcomes]
    successes = [int(success) for _, success in outcomes]
    return {
        "exploration/moving_avg_success_rate": float(np.mean(successes)),
        "exploration/moving_avg_traj_length": float(np.mean(lengths)),
        "exploration/outcome_window_size": float(len(outcomes)),
    }


def _tanh_normal_log_prob(dist, target):
    """Manual log_prob for TanhNormal, bypassing distrax Lambda inverse tracing.

    Assumes the bijector is ``Chain([Lambda(rescale), Block(Tanh, 1)])`` with the rescale
    being identity for ``low=-1, high=1`` (the DSRL default). Copied from
    ``examples.train_bc_then_dsrl`` so this package has no external training-script deps.
    """
    safe = jnp.clip(target, -0.999, 0.999)
    flat = safe.reshape(safe.shape[0], -1)
    pre_tanh = jnp.arctanh(flat)
    base_dist = dist.distribution
    log_prob_base = base_dist.log_prob(pre_tanh)
    log_det_tanh = jnp.sum(jnp.log(1.0 - flat ** 2 + 1e-6), axis=-1)
    return log_prob_base - log_det_tanh


# ---------------------------------------------------------------------------
# Weighted BC NLL gradient step (used by DSBC and as the BC penalty in RL).
# ---------------------------------------------------------------------------

@functools.partial(jax.jit, static_argnames=("use_nll",))
def _bc_weighted_update_jit(rng, actor, batch, weight, use_nll: bool = True):
    """One actor-only gradient step on ``weight * BC_loss`` (used by Phase 2 DSBC).

    With ``use_nll=True`` the loss is NLL under the policy's TanhNormal distribution (matches
    ``train_bc_then_dsrl._bc_update_jit``); ``use_nll=False`` falls back to MSE on ``dist.mode()``.
    Phase 4 instead uses :func:`_sac_with_bc_update_jit` to fold the BC term into the SAC actor
    loss in a single Adam step (TD3+BC-style).
    """
    aug_pixels = batch["observations"]["pixels"]
    if batch["observations"]["pixels"].squeeze().ndim != 2:
        rng, key = jax.random.split(rng)
        aug_pixels = batched_random_crop(key, batch["observations"]["pixels"])
    observations = batch["observations"].copy(add_or_replace={"pixels": aug_pixels})

    def loss_fn(actor_params):
        coll = {"params": actor_params}
        if actor.batch_stats is not None:
            coll["batch_stats"] = actor.batch_stats
            dist, new_model_state = actor.apply_fn(coll, observations, mutable=["batch_stats"])
        else:
            dist = actor.apply_fn(coll, observations)
            new_model_state = {}
        target = batch["actions"]
        if use_nll:
            raw = -jnp.mean(_tanh_normal_log_prob(dist, target))
        else:
            raw = jnp.mean((dist.mode() - target) ** 2)
        return weight * raw, (raw, new_model_state)

    grads, (raw_loss, new_model_state) = jax.grad(loss_fn, has_aux=True)(actor.params)
    if "batch_stats" in new_model_state:
        new_actor = actor.apply_gradients(grads=grads, batch_stats=new_model_state["batch_stats"])
    else:
        new_actor = actor.apply_gradients(grads=grads)
    return rng, new_actor, raw_loss


# ---------------------------------------------------------------------------
# Combined SAC + BC actor update (TD3+BC-style, used by Phase 4).
# ---------------------------------------------------------------------------

def _combined_actor_update(
    key,
    actor,
    critic,
    temp,
    batch,
    bc_batch,
    *,
    critic_reduction: str,
    beta: float,
    use_entropy: int,
    kl_exponent: int,
    bc_weight,
    use_nll: bool,
):
    """Single actor optimiser step on ``L_SAC + bc_weight · L_BC``.

    Mirrors :func:`jaxrl2.agents.pixel_sac.actor_updater.update_actor` for the SAC term; the BC
    term is NLL (``use_nll=True``) or MSE on the mode of the policy at ``bc_batch['observations']``.
    Only the SAC forward pass mutates ``batch_stats``, matching the convention in ``update_actor``
    where the auxiliary forward (``next_observations``) does not.
    """
    key, key_act = jax.random.split(key, num=2)

    def actor_loss_fn(actor_params):
        if hasattr(actor, "batch_stats") and actor.batch_stats is not None:
            dist, new_model_state = actor.apply_fn(
                {"params": actor_params, "batch_stats": actor.batch_stats},
                batch["observations"], mutable=["batch_stats"],
            )
            bc_dist = actor.apply_fn(
                {"params": actor_params, "batch_stats": actor.batch_stats},
                bc_batch["observations"],
            )
        else:
            dist = actor.apply_fn({"params": actor_params}, batch["observations"])
            bc_dist = actor.apply_fn({"params": actor_params}, bc_batch["observations"])
            new_model_state = {}

        d = dist if isinstance(dist, distrax.MultivariateNormalDiag) else dist.distribution
        mean_dist = d._loc
        std_diag_dist = d._scale_diag

        actions, log_probs = dist.sample_and_log_prob(seed=key_act)

        if hasattr(critic, "batch_stats") and critic.batch_stats is not None:
            qs, _ = critic.apply_fn(
                {"params": critic.params, "batch_stats": critic.batch_stats},
                batch["observations"], actions, mutable=["batch_stats"],
            )
        else:
            qs = critic.apply_fn({"params": critic.params}, batch["observations"], actions)

        if critic_reduction == "min":
            q = qs.min(axis=0)
        elif critic_reduction == "mean":
            q = qs.mean(axis=0)
        else:
            raise ValueError(f"Invalid critic reduction: {critic_reduction}")

        kl_loss = 0.0
        kl_value = 0.0
        if isinstance(d, distrax.MultivariateNormalDiag):
            prior = distrax.MultivariateNormalDiag(
                loc=jnp.zeros_like(d.loc), scale_diag=jnp.ones_like(d.scale_diag),
            )
            kl_value = d.kl_divergence(prior).mean()
            kl_loss = beta * jnp.pow(kl_value, kl_exponent)

        direct_loss = (use_entropy * log_probs * temp.apply_fn({"params": temp.params}) - q).mean()
        sac_loss = direct_loss + kl_loss

        bc_target = bc_batch["actions"]
        if use_nll:
            bc_raw = -jnp.mean(_tanh_normal_log_prob(bc_dist, bc_target))
        else:
            bc_raw = jnp.mean((bc_dist.mode() - bc_target) ** 2)

        total_loss = sac_loss + bc_weight * bc_raw

        info = {
            "actor_loss": total_loss,
            "sac_actor_loss": sac_loss,
            "bc_loss_raw": bc_raw,
            "kl": kl_value,
            "non_regularized_loss": direct_loss,
            "entropy": -log_probs.mean(),
            "q_pi_in_actor": q.mean(),
            "mean_pi_norm": jnp.linalg.norm(mean_dist, axis=-1).mean(),
            "std_pi_norm": jnp.linalg.norm(std_diag_dist, axis=-1).mean(),
            "mean_pi_avg": mean_dist.mean(),
            "std_pi_avg": std_diag_dist.mean(),
        }
        return total_loss, (info, new_model_state)

    grads, (info, new_model_state) = jax.grad(actor_loss_fn, has_aux=True)(actor.params)
    if "batch_stats" in new_model_state:
        new_actor = actor.apply_gradients(grads=grads, batch_stats=new_model_state["batch_stats"])
    else:
        new_actor = actor.apply_gradients(grads=grads)
    return new_actor, info


def _augment_pixels(rng, pixels, color_jitter: bool, num_cameras: int):
    """Random crop + (optional) per-camera color jitter — matches base ``_update_jit``."""
    if pixels.squeeze().ndim == 2:
        return rng, pixels
    rng, key = jax.random.split(rng)
    pixels = batched_random_crop(key, pixels)
    if color_jitter:
        rng, key = jax.random.split(rng)
        if num_cameras > 1:
            for ci in range(num_cameras):
                pixels = pixels.at[:, :, :, ci * 3:(ci + 1) * 3].set(
                    (color_transform(key, pixels[:, :, :, ci * 3:(ci + 1) * 3].astype(jnp.float32) / 255.0) * 255).astype(jnp.uint8)
                )
        else:
            pixels = (color_transform(key, pixels.astype(jnp.float32) / 255.0) * 255).astype(jnp.uint8)
    return rng, pixels


@functools.partial(
    jax.jit,
    static_argnames=("critic_reduction", "color_jitter", "aug_next", "num_cameras", "use_nll"),
)
def _sac_with_bc_update_jit(
    rng,
    actor,
    critic,
    target_critic_params,
    temp,
    batch,
    bc_batch,
    discount,
    tau,
    target_entropy,
    bc_weight,
    critic_reduction: str,
    color_jitter: bool,
    aug_next: bool,
    num_cameras: int,
    beta: float,
    use_entropy: int,
    kl_exponent: int,
    use_nll: bool,
):
    """One full SAC step (critic + target soft-update + temperature) with TD3+BC actor loss.

    Equivalent to ``PixelSACLearner._update_jit`` except the actor loss is
    ``L_SAC + bc_weight · L_BC_NLL`` evaluated on (RL batch, BC batch). Augmentation
    (random crop and optional color jitter) is applied to ``batch.observations``,
    ``batch.next_observations`` (when ``aug_next``), and ``bc_batch.observations`` so the BC
    forward sees the same pixel statistics as the SAC forward.
    """
    rng, aug_pixels = _augment_pixels(rng, batch["observations"]["pixels"], color_jitter, num_cameras)
    observations = batch["observations"].copy(add_or_replace={"pixels": aug_pixels})
    batch = batch.copy(add_or_replace={"observations": observations})

    if aug_next:
        rng, aug_next_pixels = _augment_pixels(
            rng, batch["next_observations"]["pixels"], color_jitter, num_cameras
        )
        next_observations = batch["next_observations"].copy(add_or_replace={"pixels": aug_next_pixels})
        batch = batch.copy(add_or_replace={"next_observations": next_observations})

    rng, bc_aug_pixels = _augment_pixels(
        rng, bc_batch["observations"]["pixels"], color_jitter, num_cameras
    )
    bc_observations = bc_batch["observations"].copy(add_or_replace={"pixels": bc_aug_pixels})
    bc_batch = bc_batch.copy(add_or_replace={"observations": bc_observations})

    rng, key = jax.random.split(rng)
    target_critic = critic.replace(params=target_critic_params)
    new_critic, critic_info = update_critic(
        key, actor, critic, target_critic, temp, batch, discount, critic_reduction=critic_reduction,
    )
    new_target_critic_params = soft_target_update(new_critic.params, target_critic_params, tau)

    rng, key = jax.random.split(rng)
    new_actor, actor_info = _combined_actor_update(
        key, actor, new_critic, temp, batch, bc_batch,
        critic_reduction=critic_reduction, beta=beta,
        use_entropy=use_entropy, kl_exponent=kl_exponent,
        bc_weight=bc_weight, use_nll=use_nll,
    )
    new_temp, alpha_info = update_temperature(temp, actor_info["entropy"], target_entropy)

    return rng, new_actor, new_critic, new_target_critic_params, new_temp, {
        **critic_info, **actor_info, **alpha_info,
    }


# ---------------------------------------------------------------------------
# Phase 1 — VLM steering stage.
# ---------------------------------------------------------------------------

def run_steering_stage(
    variant,
    agent,
    env,
    agent_dp,
    online_replay_buffer,
    success_replay_buffer,
    target_successes: int,
    *,
    wait: int = 0,
    max_trajs: Optional[int] = None,
    wandb_logger=None,
    render: bool = False,
):
    """Roll out with VLM ``noise_inversion`` steering until ``target_successes`` successes.

    ``max_trajs`` is a safety cap to avoid an infinite loop on hard tasks. Returns
    ``(num_successes, num_trajs, total_env_steps)``.

    Phase 1 has zero gradient steps (pure rollout collection) so it does not run any
    ``perform_control_eval`` calls — the noise actor is unchanged from initialisation, so
    evaluating during steering would just measure the same untrained policy repeatedly.
    Eval cadence is on **training steps**, which start in Phase 2 (DSBC).

    If ``variant.phase1_omit_failures_from_rl_buffer`` is truthy, unsuccessful rollouts do not call
    :func:`add_online_data_to_buffer` at all (only successes populate the buffers).

    When ``render`` is ``True`` every Phase-1 rollout is rendered with VLM-instruction
    overlays and logged to W&B as ``phase1/vlm_traj_video`` (variable-fps GIF mirrored to
    ``variant.outputdir/phase1_vlm_traj_<n>.gif``). VLM-active frames replay at 2 fps and
    the rest at 20 fps (W&B uses a single average fps so total length matches the GIF).

    Render mode ALSO drives a live per-step preview via
    :class:`vlm_steering.training._render.LivePreview` (cv2 X11 window if HighGUI is
    available, otherwise rolling PNG at ``<outputdir>/phase1_live_preview.png`` — same
    fallback ladder as ``vlm_steering.scripts.displayed_steering_libero``). Set
    ``DSRL_PHASE1_PREVIEW_PNG=1`` in the env to force the PNG path even when cv2 has
    HighGUI (useful for headless SLURM nodes where cv2 imports cleanly but no display
    is attached, so ``imshow`` would silently buffer to nowhere).
    """
    variant.vlm_steering_mode = "noise_inversion"

    vlm_max_t = int(variant.get("vlm_steering_max_timesteps", 70))
    out_dir = getattr(variant, "outputdir", None)

    n_succ = 0
    n_traj = 0
    total_env_steps = 0
    preview = LivePreview(output_dir=out_dir, window_name="phase1_vlm_live") if render else None
    preview_show = preview.show if preview is not None else None
    pbar = tqdm(total=target_successes, desc=f"steering: collect {target_successes} successes")
    try:
        while n_succ < target_successes:
            if max_trajs is not None and n_traj >= max_trajs:
                print(f"[steering] max_trajs={max_trajs} reached with only {n_succ} successes; stopping.")
                break
            traj = collect_traj(
                variant, agent, env, i=0, agent_dp=agent_dp, wait=wait,
                use_vlm_steering=True, save_first_vlm_traj=False,
                live_preview=preview_show,
            )
            omit_fail = bool(int(variant.get("phase1_omit_failures_from_rl_buffer", 0)))
            if traj["is_success"]:
                add_online_data_to_buffer(variant, traj, online_replay_buffer)
                add_online_data_to_buffer(variant, traj, success_replay_buffer)
                n_succ += 1
                pbar.update(1)
            elif not omit_fail:
                add_online_data_to_buffer(variant, traj, online_replay_buffer)
            total_env_steps += traj["env_steps"]
            n_traj += 1
            if wandb_logger is not None:
                wandb_logger.log(
                    {
                        "steering/successes": n_succ,
                        "steering/trajectories": n_traj,
                        "steering/env_steps": total_env_steps,
                        "steering/success_rate": n_succ / max(n_traj, 1),
                    },
                    step=0,
                )

            if render:
                try:
                    logged = log_vlm_traj_to_wandb(
                        wandb_logger, traj, vlm_max_t,
                        output_dir=out_dir,
                        wandb_key="phase1/vlm_traj_video",
                        gif_filename=f"phase1_vlm_traj_{n_traj:04d}.gif",
                        step=0,
                    )
                    if logged:
                        print(f"[steering] rendered traj {n_traj} (success={traj['is_success']}).")
                except Exception as e:
                    print(f"[steering] render failed for traj {n_traj}: {e}")

        pbar.close()
    finally:
        if preview is not None:
            preview.close()
    print(f"[steering] {n_succ}/{n_traj} trajectories successful, {total_env_steps} env steps.")
    return n_succ, n_traj, total_env_steps


# ---------------------------------------------------------------------------
# Phase 2 — DSBC NLL on success buffer (K steps; K=0 disables).
# ---------------------------------------------------------------------------

def run_dsbc_phase(
    variant,
    agent,
    success_replay_buffer,
    k_steps: int,
    *,
    wandb_logger=None,
    log_interval: int = 200,
    shard_fn=None,
    agent_dp=None,
    eval_env=None,
    init_states=None,
    eval_interval: int = 0,
    wait: int = 0,
    start_step: int = 0,
):
    """K NLL gradient steps on ``success_replay_buffer`` (BC on the SAC actor).

    When ``eval_interval > 0`` (and ``eval_env`` is provided), runs
    :func:`perform_control_eval` every ``eval_interval`` DSBC gradient steps and logs the
    result under ``phase2_eval/`` in addition to the standard ``evaluation/*`` metrics
    written by ``perform_control_eval``.

    All W&B logging uses the **global** training step ``start_step + local_step`` so that
    Phase 2 / Phase 3 / Phase 4 share a single monotonically-increasing step counter.
    Returns ``start_step + k_steps`` so the caller can chain ``start_step`` for the next phase.

    Note: ``ReplayBuffer.get_iterator`` samples with replacement, so any non-empty buffer
    is sufficient — we do **not** require ``len(buf) >= batch_size``. Earlier this hard
    guard was silently skipping Phase 2 whenever Phase 1 collected fewer transitions than
    ``batch_size`` (very common with ``STEERING_SUCCESSES=2`` and ``max_timesteps=400``).
    """
    if k_steps <= 0:
        print("[DSBC] skipped (k_steps=0).")
        return start_step
    if len(success_replay_buffer) < 1:
        print("[DSBC] skipped: success buffer is empty.")
        return start_step
    if len(success_replay_buffer) < variant.batch_size:
        print(
            f"[DSBC] success buffer has {len(success_replay_buffer)} < batch_size "
            f"{variant.batch_size}; sampling **with replacement** (this is fine for NLL fitting)."
        )
    expert_iter = success_replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        expert_iter = map(shard_fn, expert_iter)

    do_eval = eval_interval > 0 and eval_env is not None
    print(
        f"[DSBC] NLL on success buffer for {k_steps} steps "
        f"(global steps {start_step + 1}..{start_step + k_steps}); "
        f"eval every {eval_interval} steps"
        + (" -> phase2_eval/* + evaluation/*" if do_eval else " (eval disabled)")
        + "."
    )
    with tqdm(total=k_steps, desc="DSBC") as pbar:
        for step in range(1, k_steps + 1):
            global_step = start_step + step
            batch = next(expert_iter)
            agent._rng, agent._actor, raw_loss = _bc_weighted_update_jit(
                agent._rng, agent._actor, batch, weight=jnp.float32(1.0), use_nll=True,
            )
            if wandb_logger is not None and (step % log_interval == 0 or step == 1):
                wandb_logger.log(
                    {
                        "dsbc/nll": float(jax.device_get(raw_loss)),
                        "dsbc/step": step,
                        "dsbc/global_step": global_step,
                    },
                    step=global_step,
                )
            if do_eval and step % eval_interval == 0:
                print(f"[DSBC] eval at dsbc_step={step} global_step={global_step}")
                success_rate = perform_control_eval(
                    agent, eval_env, global_step, variant, wandb_logger,
                    agent_dp=agent_dp, initial_states=init_states, wait=wait,
                )
                if wandb_logger is not None:
                    wandb_logger.log(
                        {
                            "phase2_eval/success_rate": float(success_rate),
                            "phase2_eval/dsbc_step": step,
                            "phase2_eval/global_step": global_step,
                        },
                        step=global_step,
                    )
            pbar.update(1)
    return start_step + k_steps


# ---------------------------------------------------------------------------
# Phase 3 — Critic-only warmup on success buffer (N steps; N=0 disables).
# ---------------------------------------------------------------------------

def run_critic_warmup_phase(
    variant,
    agent,
    success_replay_buffer,
    n_steps: int,
    *,
    wandb_logger=None,
    log_interval: int = 200,
    shard_fn=None,
    start_step: int = 0,
):
    """N critic-only gradient steps on ``success_replay_buffer``.

    Logs everything at the **global** training step ``start_step + local_step`` so the
    W&B step counter stays aligned with Phase 2 (DSBC) and Phase 4 (RL). Returns
    ``start_step + n_steps`` so the caller can chain ``start_step`` for Phase 4.

    Like ``run_dsbc_phase``, samples with replacement — only skips when the success
    buffer is *empty*, not when ``len(buf) < batch_size``.
    """
    if n_steps <= 0:
        print("[critic warmup] skipped (n_steps=0).")
        return start_step
    if len(success_replay_buffer) < 1:
        print("[critic warmup] skipped: success buffer is empty.")
        return start_step
    if len(success_replay_buffer) < variant.batch_size:
        print(
            f"[critic warmup] success buffer has {len(success_replay_buffer)} < batch_size "
            f"{variant.batch_size}; sampling with replacement."
        )
    iterator = success_replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        iterator = map(shard_fn, iterator)

    print(
        f"[critic warmup] {n_steps} critic-only steps on success buffer "
        f"(global steps {start_step + 1}..{start_step + n_steps})."
    )
    with tqdm(total=n_steps, desc="critic warmup") as pbar:
        for step in range(1, n_steps + 1):
            global_step = start_step + step
            batch = next(iterator)
            info = agent.update_critic_only(batch)
            if wandb_logger is not None and (step % log_interval == 0 or step == 1):
                info = {k: jax.device_get(v) for k, v in info.items()}
                for k, v in info.items():
                    if getattr(v, "ndim", 0) == 0:
                        wandb_logger.log({f"critic_warmup/{k}": float(v)}, step=global_step)
                wandb_logger.log(
                    {
                        "critic_warmup/step": step,
                        "critic_warmup/global_step": global_step,
                    },
                    step=global_step,
                )
            pbar.update(1)
    return start_step + n_steps


# ---------------------------------------------------------------------------
# Phase 4 — RL alternating loop with BC penalty (TD3+BC, "A minimalist approach").
# ---------------------------------------------------------------------------

def trajwise_bc_weighted_training_loop(
    variant,
    agent,
    env,
    eval_env,
    online_replay_buffer,
    success_replay_buffer,
    wandb_logger,
    *,
    agent_dp=None,
    init_states=None,
    wait: int = 0,
    bc_mode: str = "success",
    bc_weight: float = 0.0,
    perform_control_evals: bool = True,
    shard_fn=None,
    start_step: int = 0,
):
    """Standard online DSRL with optional weighted BC penalty (TD3+BC, single combined-loss step).

    ``bc_weight=0`` falls back to the agent's own ``update`` (vanilla SAC). Otherwise each grad
    step folds the BC NLL into the actor loss inside a single Adam update — see
    :func:`_sac_with_bc_update_jit`. The BC batch is sampled from:
      * ``success_replay_buffer`` if ``bc_mode='success'`` (BC to **successful** data, NLL always)
      * ``online_replay_buffer``  if ``bc_mode='all'``     (BC to **all** rollout data)
    """
    assert bc_mode in ("success", "all"), f"bc_mode must be 'success' or 'all', got {bc_mode}"

    # Phase 4 uses the trained noise actor only — no VLM at rollout time.
    variant.vlm_steering_port = 0

    decay_halve = bool(int(variant.get("bc_weight_decay_halve_on_exploration_success", 0)))
    current_bc_weight = float(bc_weight)
    if decay_halve and current_bc_weight <= 0.0:
        raise ValueError(
            "bc_weight_decay_halve_on_exploration_success requires bc_weight > 0 "
            f"(got {current_bc_weight})"
        )
    if decay_halve:
        print(
            f"[Phase 4] BC weight decay: initial={current_bc_weight}, "
            "halve on each exploration success",
            flush=True,
        )

    rl_iter = online_replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        rl_iter = map(shard_fn, rl_iter)

    bc_iter = None
    if current_bc_weight > 0.0 or decay_halve:
        bc_buf = success_replay_buffer if bc_mode == "success" else online_replay_buffer
        bc_iter_inner = bc_buf.get_iterator(variant.batch_size)
        bc_iter = map(shard_fn, bc_iter_inner) if shard_fn is not None else bc_iter_inner

    kl_buffer: deque = deque(maxlen=1000)
    exploration_outcomes: deque[tuple[int, bool]] = deque(maxlen=_exploration_outcome_window(variant))
    total_env_steps = 0
    i = start_step
    wandb_logger.log({"num_online_samples": 0, "num_online_trajs": 0, "env_steps": 0}, step=i)

    with tqdm(total=variant.max_steps, initial=start_step) as pbar:
        while i <= variant.max_steps:
            traj = collect_traj(
                variant, agent, env, i, agent_dp=agent_dp, wait=wait,
                use_vlm_steering=False, save_first_vlm_traj=False,
            )
            traj_id = online_replay_buffer._traj_counter
            add_online_data_to_buffer(variant, traj, online_replay_buffer)
            if traj["is_success"]:
                add_online_data_to_buffer(variant, traj, success_replay_buffer)
            total_env_steps += traj["env_steps"]
            _record_exploration_outcome(exploration_outcomes, traj)

            if decay_halve and traj["is_success"] and current_bc_weight > 0.0:
                prev_weight = current_bc_weight
                current_bc_weight *= 0.5
                print(
                    f"[Phase 4] Exploration success -> BC weight {prev_weight} -> {current_bc_weight}",
                    flush=True,
                )
                wandb_logger.log(
                    {
                        "training/bc_weight": float(current_bc_weight),
                        "training/bc_weight_halved": 1,
                    },
                    step=i,
                )

            if variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = len(traj["rewards"]) * variant.multi_grad_step

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    if i == 0 and perform_control_evals:
                        perform_control_eval(
                            agent, eval_env, i, variant, wandb_logger, agent_dp,
                            initial_states=init_states, wait=wait,
                        )

                    batch = next(rl_iter)

                    bc_loss_value: Optional[float] = None
                    if bc_iter is not None and current_bc_weight > 0.0:
                        bc_batch = next(bc_iter)
                        (
                            agent._rng,
                            agent._actor,
                            agent._critic,
                            agent._target_critic_params,
                            agent._temp,
                            update_info,
                        ) = _sac_with_bc_update_jit(
                            agent._rng, agent._actor, agent._critic,
                            agent._target_critic_params, agent._temp,
                            batch, bc_batch,
                            agent.discount, agent.tau, agent.target_entropy,
                            jnp.float32(current_bc_weight),
                            agent.critic_reduction, agent.color_jitter, agent.aug_next,
                            agent.num_cameras, agent.beta, agent.use_entropy, agent.kl_exponent,
                            True,  # use_nll
                        )
                        bc_loss_value = float(jax.device_get(update_info["bc_loss_raw"]))
                    else:
                        update_info = agent.update(batch)

                    kl_buffer.append(float(jax.device_get(update_info["kl"])))
                    pbar.update(); i += 1

                    if i % variant.log_interval == 0 or (i % 20 == 1 and i < variant.log_interval):
                        update_info = {k: jax.device_get(v) for k, v in update_info.items()}
                        for k, v in update_info.items():
                            if v.ndim == 0:
                                wandb_logger.log({f"training/{k}": v}, step=i)
                            elif v.ndim <= 2:
                                wandb_logger.log_histogram(f"training/{k}", v, i)
                        if bc_loss_value is not None:
                            wandb_logger.log(
                                {"training/bc_loss_raw": bc_loss_value,
                                 "training/bc_weight": float(current_bc_weight),
                                 "training/bc_mode": 1 if bc_mode == "success" else 0},
                                step=i,
                            )
                        if len(kl_buffer) > 10:
                            wandb_logger.log(
                                {"training/kl95": float(np.percentile(kl_buffer, 95))}, step=i,
                            )
                            kl_buffer.clear()
                        wandb_logger.log(
                            {
                                "replay_buffer_size": len(online_replay_buffer),
                                "success_buffer_size": len(success_replay_buffer),
                                "episode_return (exploration)": traj["episode_return"],
                                "is_success (exploration)": int(traj["is_success"]),
                                "training/beta": agent.beta,
                                **_exploration_outcome_moving_average_metrics(exploration_outcomes),
                            },
                            step=i,
                        )

                    if i > 0 and i % variant.eval_interval == 0:
                        wandb_logger.log(
                            {
                                "num_online_samples": len(online_replay_buffer),
                                "num_online_trajs": traj_id + 1,
                                "env_steps": total_env_steps,
                            },
                            step=i,
                        )
                        success_rate = 0.0
                        if perform_control_evals:
                            success_rate = perform_control_eval(
                                agent, eval_env, i, variant, wandb_logger, agent_dp,
                                initial_states=init_states, wait=wait,
                            )
                        if variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                            save_dir = os.path.abspath(variant.outputdir)
                            agent.save_checkpoint(save_dir, i, variant.checkpoint_interval)
                            cp_dir = os.path.join(save_dir, f"checkpoint_{i}")
                            if os.path.exists(cp_dir):
                                with open(os.path.join(cp_dir, f"success_rate_{success_rate:.2f}.txt"), "w") as f:
                                    f.write(str(success_rate))
                        if success_rate >= 1.0:
                            print(f"[RL] success_rate=1.0 at step {i}; stopping.")
                            return
