#! /usr/bin/env python
"""Main entry point for the 4-phase VLM-steered DSRL pipeline.

Builds the LIBERO env, Pi0 base policy, SAC noise actor, and online + success replay buffers,
then runs (in order):

    Phase 1  run_steering_stage           (mandatory)
    Phase 2  run_dsbc_phase                (skipped when ``dsbc_steps == 0``)
    Phase 3  run_critic_warmup_phase       (skipped when ``critic_warmup_steps == 0``)
    Phase 4  trajwise_bc_weighted_training_loop  (vanilla DSRL when ``bc_weight == 0``)

Most environment / agent options come from the launcher's defaults; intentionally minimal —
only the four phase knobs (steering successes, DSBC steps, critic warmup steps, BC weight + mode)
plus the VLM endpoint args are exposed.
"""
import warnings
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message="shape requires ndarray or scalar arguments",
)

import os
xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags

import pathlib
import tempfile
from functools import partial

import jax
import numpy as np
import tensorflow as tf
from gymnasium.spaces import Box, Dict
from jax.experimental.compilation_cache import compilation_cache

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
from jaxrl2.data import ReplayBuffer
from jaxrl2.utils.general_utils import add_batch_dim
from jaxrl2.utils.wandb_logger import WandBLogger, create_exp_name

from openpi.training import config as openpi_config
from openpi.policies import policy_config
from openpi.shared import download

from examples.vlm_steering.training.train_utils_with_vlm_steering import (
    run_steering_stage,
    run_dsbc_phase,
    run_critic_warmup_phase,
    trajwise_bc_weighted_training_loop,
)


home_dir = os.environ["HOME"]
compilation_cache.initialize_cache(os.path.join(home_dir, "jax_compilation_cache"))


def _get_libero_env(task, resolution, seed):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env, task.language


def _shard_batch(batch, sharding):
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(x, sharding.reshape(sharding.shape[0], *((1,) * (x.ndim - 1)))),
        batch,
    )


def _sac_noise_action_shape(variant) -> tuple[int, ...]:
    """SAC actor / replay action shape: ``(1, 32)`` or ``(1, 7)`` (repeat7 inject)."""
    if str(variant.get("coldstart_load_mode", "first")) == "repeat7":
        return (1, 7)
    return (1, 32)


class _DummyEnv:
    """Minimal stand-in used to construct observation/action spaces for the SAC noise actor."""

    def __init__(self, variant):
        img_shape = (variant.resize_image, variant.resize_image, 3 * variant.num_cameras, 1)
        spaces = {"pixels": Box(low=0, high=255, shape=img_shape, dtype=np.uint8)}
        if variant.add_states:
            spaces["state"] = Box(low=-1.0, high=1.0, shape=(8, 1), dtype=np.float32)
        self.observation_space = Dict(spaces)
        action_shape = _sac_noise_action_shape(variant)
        if variant.tanh_distribution == 1:
            self.action_space = Box(low=-1, high=1, shape=action_shape, dtype=np.float32)
        else:
            self.action_space = Box(low=-np.inf, high=np.inf, shape=action_shape, dtype=np.float32)


def main(variant):
    # Devices / TF off-GPU.
    devices = jax.local_devices()
    assert variant.batch_size % len(devices) == 0, (
        f"batch_size {variant.batch_size} not divisible by {len(devices)} devices"
    )
    print(f"num devices: {len(devices)}, batch size: {variant.batch_size}")
    sharding = jax.sharding.PositionalSharding(devices)
    shard_fn = partial(_shard_batch, sharding=sharding)
    tf.config.set_visible_devices([], "GPU")

    # SAC kwargs.
    kwargs = variant["train_kwargs"]
    if kwargs.pop("cosine_decay", False):
        kwargs["decay_steps"] = variant.max_steps
    kwargs["kl_exponent"] = variant.kl_exponent
    kwargs["beta"] = variant.beta
    kwargs["std_init_scale"] = variant.std_init_scale
    kwargs["tanh_distribution"] = variant.tanh_distribution
    kwargs["use_entropy"] = variant.use_entropy

    # Run / output dir.
    if not variant.prefix:
        import uuid
        variant.prefix = str(uuid.uuid4().fields[-1])[:5]
    expname = create_exp_name(variant.prefix, seed=variant.seed)
    if variant.suffix:
        expname += f"_{variant.suffix}"
    variant.outputdir = os.path.join(variant.exp_dir, expname)
    os.makedirs(variant.outputdir, exist_ok=True)
    print(f"Output dir: {variant.outputdir}")

    # LIBERO env (this entry point is libero-only by design; minimal scope).
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[variant.benchmark_name]()
    task = task_suite.get_task(variant.task_id)
    init_states = task_suite.get_task_init_states(variant.task_id)
    env, task_description = _get_libero_env(task, 256, variant.seed)
    eval_env = env
    variant.task_description = task_description
    variant.env = "libero"
    variant.env_max_reward = 1
    variant.max_timesteps = 400

    # WandB.
    group_name = variant.prefix + "_" + variant.launch_group_id
    wandb_logger = WandBLogger(
        variant.prefix != "", variant, variant.wandb_project,
        experiment_id=expname, output_dir=tempfile.mkdtemp(), group_name=group_name,
    )

    # Pi0 + SAC actor/critic.
    print(
        f"[train] coldstart_load_mode={variant.get('coldstart_load_mode', 'first')} "
        f"SAC shape={_sac_noise_action_shape(variant)} CLIP=±{os.environ.get('CLIP', '1')}",
        flush=True,
    )
    dummy_env = _DummyEnv(variant)
    sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    sample_action = add_batch_dim(dummy_env.action_space.sample())
    config = openpi_config.get_config(variant.openpi_config)
    if variant.get("checkpoint_dir"):
        ckpt_dir = variant.checkpoint_dir
    else:
        ckpt_dir = download.maybe_download("s3://openpi-assets/checkpoints/pi0_libero")
    agent_dp = policy_config.create_trained_policy(config, ckpt_dir)
    print(f"Loaded base policy from {ckpt_dir}")
    agent = PixelSACLearner(variant.seed, sample_obs, sample_action, **kwargs)

    # Buffers.
    online_buf_size = variant.max_steps // variant.multi_grad_step
    online_replay_buffer = ReplayBuffer(dummy_env.observation_space, dummy_env.action_space, int(online_buf_size))
    online_replay_buffer.seed(variant.seed)
    success_replay_buffer = ReplayBuffer(dummy_env.observation_space, dummy_env.action_space, int(online_buf_size))
    success_replay_buffer.seed(variant.seed + 1)

    # ------------------------------------------------------------------
    # Phase 1: VLM noise-inversion steering until N successes.
    # ------------------------------------------------------------------
    n_succ, n_traj, env_steps = run_steering_stage(
        variant, agent, env, agent_dp, online_replay_buffer, success_replay_buffer,
        target_successes=int(variant.steering_target_successes),
        wait=variant.delay,
        max_trajs=int(variant.steering_max_trajs) if variant.get("steering_max_trajs", 0) else None,
        wandb_logger=wandb_logger,
        render=bool(int(variant.get("render_phase1", 0))),
    )
    wandb_logger.log(
        {
            "phase1/successes": n_succ,
            "phase1/trajectories": n_traj,
            "phase1/env_steps": env_steps,
            "phase1/online_buf_size": len(online_replay_buffer),
            "phase1/success_buf_size": len(success_replay_buffer),
        },
        step=0,
    )

    # ------------------------------------------------------------------
    # Global training-step counter shared across Phase 2 / Phase 3 / Phase 4. Phase 1 is
    # pure rollout (no gradient updates) and logs at step=0; Phase 2 starts at step 1 and
    # each phase advances the offset so the W&B timeline is one continuous monotonically-
    # increasing index. Phase 4 stops when the global step reaches ``variant.max_steps``,
    # so that knob is the **total** training-step budget across phases 2 + 3 + 4.
    # ------------------------------------------------------------------
    phase2_offset = 0
    phase3_offset = phase2_offset + int(variant.dsbc_steps)
    phase4_offset = phase3_offset + int(variant.critic_warmup_steps)

    # ------------------------------------------------------------------
    # Phase 2: DSBC NLL on success buffer (K steps; K=0 disables).
    # ------------------------------------------------------------------
    run_dsbc_phase(
        variant, agent, success_replay_buffer,
        k_steps=int(variant.dsbc_steps),
        wandb_logger=wandb_logger, shard_fn=shard_fn,
        agent_dp=agent_dp, eval_env=eval_env, init_states=init_states,
        eval_interval=int(variant.get("phase12_eval_interval", 0)),
        wait=variant.delay,
        start_step=phase2_offset,
    )

    # ------------------------------------------------------------------
    # Phase 3: Critic-only warmup on success buffer (N steps; N=0 disables).
    # ------------------------------------------------------------------
    run_critic_warmup_phase(
        variant, agent, success_replay_buffer,
        n_steps=int(variant.critic_warmup_steps),
        wandb_logger=wandb_logger, shard_fn=shard_fn,
        start_step=phase3_offset,
    )

    # ------------------------------------------------------------------
    # Phase 4: RL with BC penalty (mode='success' or 'all', tunable weight).
    # DSBC-only runs set max_steps == dsbc_steps so this phase is skipped.
    # ------------------------------------------------------------------
    if int(phase4_offset) >= int(variant.max_steps):
        print(
            f"[Phase 4] skipped (start_step={phase4_offset} >= max_steps={variant.max_steps}).",
            flush=True,
        )
        if int(variant.dsbc_steps) > 0 and eval_env is not None:
            from examples.vlm_steering.training._rollout import perform_control_eval

            print("[DSBC] final eval", flush=True)
            perform_control_eval(
                agent, eval_env, int(variant.max_steps), variant, wandb_logger,
                agent_dp=agent_dp, initial_states=init_states, wait=variant.delay,
            )
    else:
        trajwise_bc_weighted_training_loop(
            variant, agent, env, eval_env,
            online_replay_buffer, success_replay_buffer, wandb_logger,
            agent_dp=agent_dp, init_states=init_states, wait=variant.delay,
            bc_mode=str(variant.bc_mode), bc_weight=float(variant.bc_weight),
            shard_fn=shard_fn,
            start_step=phase4_offset,
        )
