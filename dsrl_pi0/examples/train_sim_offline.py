#! /usr/bin/env python
import os
import warnings
import pathlib
import copy
import jax
import jax.numpy as jnp
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Dict, Box
import tempfile
from functools import partial
import tensorflow as tf
from jax.experimental.compilation_cache import compilation_cache
from tqdm import tqdm

from openpi.training import config as openpi_config
from openpi.policies import policy_config
from openpi.shared import download

from jaxrl2.data import ReplayBuffer
from jaxrl2.utils.wandb_logger import WandBLogger, create_exp_name
from jaxrl2.utils.general_utils import add_batch_dim

# DSRL-NA specific imports
from jaxrl2.agents.dsrl_na.dsrl_na_learner import DSRLNALearner
from examples.train_utils_offline import load_offline_successes, populate_buffer_with_offline_data
from examples.train_utils_sim_variable import obs_to_pi_zero_input, perform_control_eval, trajwise_alternating_training_loop
from examples.train_utils_sim_parallel import trajwise_alternating_training_loop_parallel
from libero.libero import benchmark

# Silence JAX warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description

def shard_batch(batch, sharding):
    return jax.tree_util.tree_map(
        lambda x: jax.device_put(
            x, sharding.reshape(sharding.shape[0], *((1,) * (x.ndim - 1)))
        ),
        batch,
    )

class DummyEnv(gym.ObservationWrapper):
    def __init__(self, variant):
        self.variant = variant
        self.image_shape = (variant.resize_image, variant.resize_image, 3, 1) # Simplified for DSRL
        obs_dict = {
            'pixels': Box(low=0, high=255, shape=self.image_shape, dtype=np.uint8),
            'state': Box(low=-1.0, high=1.0, shape=(8, 1), dtype=np.float32)
        }
        self.observation_space = Dict(obs_dict)
        self.action_space = Box(low=-1, high=1, shape=(32,), dtype=np.float32)

def main(variant):
    devices = jax.local_devices()
    num_devices = len(devices)
    print(f"num devices: {num_devices}, batch size: {variant.batch_size}")
    
    sharding = jax.sharding.PositionalSharding(devices)
    shard_fn = partial(shard_batch, sharding=sharding)

    # prevent tensorflow from using GPUs
    tf.config.set_visible_devices([], "GPU")
    
    kwargs = variant.train_kwargs
    
    if not variant.prefix:
        import uuid
        variant.prefix = str(uuid.uuid4().fields[-1])[:5]

    expname = create_exp_name(variant.prefix, seed=variant.seed)
    if variant.suffix:
        expname += f"_{variant.suffix}"
        
    outputdir = os.path.join(variant.exp_dir, expname)
    variant.outputdir = outputdir
    os.makedirs(outputdir, exist_ok=True)
    
    # Task setup
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[variant.benchmark_name]()
    task = task_suite.get_task(variant.task_id)
    init_states = task_suite.get_task_init_states(variant.task_id)
    env, task_description = _get_libero_env(task, 256, variant.seed)
    eval_env = env
    variant.task_description = task_description
    variant.env_max_reward = 1
    variant.max_timesteps = 400

    group_name = variant.prefix + '_' + variant.launch_group_id
    wandb_output_dir = tempfile.mkdtemp()
    wandb_logger = WandBLogger(variant.prefix != '', variant, variant.wandb_project, experiment_id=expname, output_dir=wandb_output_dir, group_name=group_name)

    # Base Policy (Pi0)
    config = openpi_config.get_config(variant.openpi_config)
    checkpoint_dir = variant.checkpoint_dir or download.maybe_download("s3://openpi-assets/checkpoints/pi0_libero")
    agent_dp = policy_config.create_trained_policy(config, checkpoint_dir)
    print(f"Loaded Pi0 policy from {checkpoint_dir}")

    dummy_env = DummyEnv(variant)
    sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    
    # Shapes for Agent
    sample_env_actions = jnp.zeros((1, 7))
    sample_noise_actions = jnp.zeros((1, 32))
    
    from jaxrl2.networks.encoders.resnet_encoderv1 import ResNet34
    encoder_def = ResNet34(norm='group', use_spatial_softmax=True)

    agent = DSRLNALearner(
        variant.seed,
        sample_obs,
        sample_env_actions,
        sample_noise_actions,
        encoder_def=encoder_def,
        **kwargs
    )

    replay_buffer = ReplayBuffer(dummy_env.observation_space, Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32), int(variant.max_steps))
    replay_buffer.seed(variant.seed)
    
    # 1. INITIALIZE FROM OFFLINE DATA
    if variant.num_offline_successes > 0:
        trajectories = load_offline_successes(variant.task_id, variant.num_offline_successes, variant.offline_data_dir)
        populate_buffer_with_offline_data(variant, trajectories, replay_buffer)

    # 2. TRAINING LOOP
    if variant.get("use_parallel", 0):
        trajwise_alternating_training_loop_parallel(variant, agent, env, eval_env, replay_buffer, replay_buffer, wandb_logger, shard_fn=shard_fn, agent_dp=agent_dp, init_states=init_states, wait=variant.delay)
    else:
        trajwise_alternating_training_loop(variant, agent, env, eval_env, replay_buffer, replay_buffer, wandb_logger, shard_fn=shard_fn, agent_dp=agent_dp, init_states=init_states, wait=variant.delay)

    print("DSRL-NA training finished.")
