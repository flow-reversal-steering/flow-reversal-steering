#! /usr/bin/env python
"""Vanilla online DSRL entry point used by ``launch_train_sim_variable``.

Loads the OpenPI checkpoint named by ``openpi_config`` / ``checkpoint_dir`` and runs
the variable-query DSRL loop. When ``robometer_server_url`` is set, dense RoboMeter
rewards replace the sparse environment reward.
"""

import os

xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags

import copy
import pathlib
import tempfile
from functools import partial

import gymnasium as gym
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
from openpi.policies import policy_config
from openpi.shared import download
from openpi.training import config as openpi_config

home_dir = os.environ["HOME"]
compilation_cache.initialize_cache(os.path.join(home_dir, "jax_compilation_cache"))


def _get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def shard_batch(batch, sharding):
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(x, sharding.reshape(sharding.shape[0], *((1,) * (x.ndim - 1)))),
        batch,
    )


class DummyEnv(gym.ObservationWrapper):
    def __init__(self, variant):
        self.variant = variant
        self.image_shape = (variant.resize_image, variant.resize_image, 3 * variant.num_cameras, 1)
        obs_dict = {"pixels": Box(low=0, high=255, shape=self.image_shape, dtype=np.uint8)}
        if variant.add_states:
            obs_dict["state"] = Box(low=-1.0, high=1.0, shape=(8, 1), dtype=np.float32)
        self.observation_space = Dict(obs_dict)
        action_shape = (1, 32)
        if variant.tanh_distribution == 1:
            self.action_space = Box(low=-1, high=1, shape=action_shape, dtype=np.float32)
        else:
            self.action_space = Box(low=-np.inf, high=np.inf, shape=action_shape, dtype=np.float32)


def main(variant):
    devices = jax.local_devices()
    assert variant.batch_size % len(devices) == 0
    sharding = jax.sharding.PositionalSharding(devices)
    shard_fn = partial(shard_batch, sharding=sharding)
    tf.config.set_visible_devices([], "GPU")

    kwargs = variant["train_kwargs"]
    if kwargs.pop("cosine_decay", False):
        kwargs["decay_steps"] = variant.max_steps
    kwargs["kl_exponent"] = variant.kl_exponent
    kwargs["beta"] = variant.beta
    kwargs["std_init_scale"] = variant.std_init_scale
    kwargs["tanh_distribution"] = variant.tanh_distribution
    kwargs["use_entropy"] = variant.use_entropy

    if not variant.prefix:
        import uuid

        variant.prefix = str(uuid.uuid4().fields[-1])[:5]
    expname = create_exp_name(variant.prefix, seed=variant.seed)
    if variant.suffix:
        expname += f"_{variant.suffix}"
    variant.outputdir = os.path.join(variant.exp_dir, expname)
    os.makedirs(variant.outputdir, exist_ok=True)
    os.environ.setdefault("EXP", variant.exp_dir)
    print("writing to output dir ", variant.outputdir)

    benchmark_name = str(variant.get("benchmark_name", "libero_90"))
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[benchmark_name]()
    task = task_suite.get_task(int(variant.task_id))
    init_states = task_suite.get_task_init_states(int(variant.task_id))
    env, task_description = _get_libero_env(task, 256, variant.seed)
    eval_env = env
    variant.env = "libero"
    variant.task_description = task_description
    variant.env_max_reward = 1
    variant.max_timesteps = 400

    group_name = variant.prefix + "_" + variant.launch_group_id
    wandb_logger = WandBLogger(
        variant.prefix != "",
        variant,
        variant.wandb_project,
        experiment_id=expname,
        output_dir=tempfile.mkdtemp(),
        group_name=group_name,
    )

    dummy_env = DummyEnv(variant)
    sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    sample_action = add_batch_dim(dummy_env.action_space.sample())
    openpi_name = str(variant.get("openpi_config", "pi05_libero"))
    config = openpi_config.get_config(openpi_name)
    if variant.get("checkpoint_dir"):
        ckpt_dir = variant.checkpoint_dir
    else:
        ckpt_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero")
    agent_dp = policy_config.create_trained_policy(config, ckpt_dir)
    print(f"Loaded base policy {openpi_name} from {ckpt_dir}")
    agent = PixelSACLearner(variant.seed, sample_obs, sample_action, **kwargs)

    online_buffer_size = max(1, int(variant.max_steps) // max(1, int(variant.multi_grad_step)))
    online_replay_buffer = ReplayBuffer(
        dummy_env.observation_space, dummy_env.action_space, int(online_buffer_size)
    )
    online_replay_buffer.seed(variant.seed)

    robometer_url = str(variant.get("robometer_server_url", "") or "")
    if robometer_url:
        from examples.train_utils_sim_variable_robometer_reward import (
            trajwise_alternating_training_loop,
        )

        print(f"RoboMeter rewards enabled: {robometer_url}")
    else:
        from examples.train_utils_sim_variable import trajwise_alternating_training_loop

    trajwise_alternating_training_loop(
        variant,
        agent,
        env,
        eval_env,
        online_replay_buffer,
        online_replay_buffer,
        wandb_logger,
        shard_fn=shard_fn,
        agent_dp=agent_dp,
        init_states=init_states,
        wait=variant.delay,
    )
    del copy
