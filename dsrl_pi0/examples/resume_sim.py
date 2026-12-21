#! /usr/bin/env python
import os
# Tell XLA to use Triton GEMM, this improves steps/sec by ~30% on some GPUs from https://github.com/huggingface/gym-aloha/tree/main?tab=readme-ov-file#-gpu-rendering-egl
xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'
os.environ['XLA_FLAGS'] = xla_flags

# TODO NOTE: NOT CHECKED

import pathlib, copy
import re
import jax
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
from jaxrl2.utils.general_utils import add_batch_dim
import numpy as np

import gymnasium as gym
import gym_aloha
from gymnasium.spaces import Dict, Box

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from jaxrl2.data import ReplayBuffer
from jaxrl2.utils.wandb_logger import WandBLogger, create_exp_name
import tempfile
from functools import partial
from examples.train_utils_sim import trajwise_alternating_training_loop, get_beta_at_step
import tensorflow as tf
from jax.experimental.compilation_cache import compilation_cache

from openpi.training import config as openpi_config
from openpi.policies import policy_config
from openpi.shared import download

# Import DummyEnv and other helpers from train_sim
from examples.train_sim import DummyEnv, _get_libero_env, shard_batch

home_dir = os.environ['HOME']
compilation_cache.initialize_cache(os.path.join(home_dir, 'jax_compilation_cache'))

def main(variant, resumption_checkpoint_folder):
    devices = jax.local_devices()
    num_devices = len(devices)
    assert variant.batch_size % num_devices == 0
    print('num devices', num_devices)
    print('batch size', variant.batch_size)
    # we shard the leading dimension (batch dimension) accross all devices evenly
    sharding = jax.sharding.PositionalSharding(devices)
    shard_fn = partial(shard_batch, sharding=sharding)

    # prevent tensorflow from using GPUs
    tf.config.set_visible_devices([], "GPU")
    
    kwargs = variant['train_kwargs']
    if kwargs.pop('cosine_decay', False):
        kwargs['decay_steps'] = variant.max_steps

    kwargs['beta'] = variant.beta
    kwargs['std_init_scale'] = variant.std_init_scale
    kwargs['tanh_distribution'] = variant.tanh_distribution
    kwargs['use_entropy'] = variant.use_entropy
        
    if not variant.prefix:
        import uuid
        variant.prefix = str(uuid.uuid4().fields[-1])[:5]

    if variant.suffix:
        expname = create_exp_name(variant.prefix, seed=variant.seed) + f"_{variant.suffix}"
    else:
        expname = create_exp_name(variant.prefix, seed=variant.seed)
   
    outputdir = os.path.join(os.environ['EXP'], expname)
    variant.outputdir = outputdir
    if not os.path.exists(outputdir):
        os.makedirs(outputdir)
    print('writing to output dir ', outputdir)
    
    init_states = None
    if variant.env == 'libero':
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict["libero_90"]()
        task_id = variant.task_id # NOTE: changed from 57
        task = task_suite.get_task(task_id)
        init_states = task_suite.get_task_init_states(task_id)
        env, task_description = _get_libero_env(task, 256, variant.seed)
        eval_env = env
        variant.task_description = task_description
        variant.env_max_reward = 1
        variant.max_timesteps = 400
    elif variant.env == 'aloha_cube':
        from gymnasium.envs.registration import register
        register(
            id="gym_aloha/AlohaTransferCube-v0",
            entry_point="gym_aloha.env:AlohaEnv",
            max_episode_steps=400,
            nondeterministic=True,
            kwargs={"obs_type": "pixels", "task": "transfer_cube"},
        )
        env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        eval_env = copy.deepcopy(env)
        variant.env_max_reward = 4
        variant.max_timesteps = 400
        
    group_name = variant.prefix + '_' + variant.launch_group_id
    wandb_output_dir = tempfile.mkdtemp()
    wandb_logger = WandBLogger(variant.prefix != '', variant, variant.wandb_project, experiment_id=expname, output_dir=wandb_output_dir, group_name=group_name)

    dummy_env = DummyEnv(variant)
    sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    sample_action = add_batch_dim(dummy_env.action_space.sample())
    print('sample obs shapes', [(k, v.shape) for k, v in sample_obs.items()])
    print('sample action shape', sample_action.shape)
    
    if variant.env == 'libero':
        config = openpi_config.get_config("pi0_libero")
        checkpoint_dir = download.maybe_download("s3://openpi-assets/checkpoints/pi0_libero")
    elif variant.env == 'aloha_cube':
        config = openpi_config.get_config("pi0_aloha_sim")
        checkpoint_dir = download.maybe_download("s3://openpi-assets/checkpoints/pi0_aloha_sim")
    else:
        raise NotImplementedError()
    agent_dp = policy_config.create_trained_policy(config, checkpoint_dir)
    print("Loaded pi0 policy from %s", checkpoint_dir)
    agent = PixelSACLearner(variant.seed, sample_obs, sample_action, **kwargs)

    # RESUMPTION LOGIC
    print(f"Resuming from {resumption_checkpoint_folder}")
    checkpoints_list = [d for d in os.listdir(resumption_checkpoint_folder) if d.startswith('checkpoint')]
    
    if not checkpoints_list:
        raise ValueError(f"No checkpoints found in {resumption_checkpoint_folder}")
        
    # Sort by step number
    def get_step_from_name(name):
        match = re.search(r'checkpoint(\d+)', name)
        if match:
            return int(match.group(1))
        return -1
        
    checkpoints_list.sort(key=get_step_from_name)
    latest_checkpoint = checkpoints_list[-1]
    start_step = get_step_from_name(latest_checkpoint)
    
    print(f"Latest checkpoint: {latest_checkpoint} (step {start_step})")
    checkpoint_path = os.path.join(resumption_checkpoint_folder, latest_checkpoint)
    
    agent.restore_checkpoint(os.path.abspath(checkpoint_path))
    
    # Calculate and set beta
    current_beta = get_beta_at_step(variant.beta, start_step, variant.drop_every)
    agent.beta = current_beta
    print(f"Resumed at step {start_step} with beta {current_beta}")

    online_buffer_size = variant.max_steps  // variant.multi_grad_step
    online_replay_buffer = ReplayBuffer(dummy_env.observation_space, dummy_env.action_space, int(online_buffer_size))
    replay_buffer = online_replay_buffer
    replay_buffer.seed(variant.seed)
    
    # Refill replay buffer logic?
    # The user request says: "refills the replay buffer with data from the loaded checkpoint policy"
    # This implies we need to collect data using the loaded policy to fill the buffer?
    # Or does it mean we should load the replay buffer if it was saved?
    # The request says "refills the replay buffer with data from the loaded checkpoint policy".
    # This likely means we need to run the policy to collect data to fill the buffer up to some point?
    # But `trajwise_alternating_training_loop` collects data as it goes.
    # If we start at `start_step`, the loop will continue collecting data.
    # However, `online_replay_buffer` is empty.
    # If we just start training, the buffer will be empty and we might not have enough data for updates if `start_online_updates` is large.
    # But `start_online_updates` is usually small (500).
    # If we are at step 10000, we probably want the buffer to be full of recent data?
    # The user said "refills the replay buffer with data from the loaded checkpoint policy".
    # This suggests we should run a loop to collect data WITHOUT updating until the buffer is somewhat full?
    # Or maybe just let the loop handle it?
    # If I look at `trajwise_alternating_training_loop`, it collects a trajectory, adds to buffer, then updates.
    # If I start at step X, I need to make sure the buffer has data before I start updating?
    # But the loop does `collect_traj` first.
    # So it will collect one traj, add to buffer.
    # Then `if len(online_replay_buffer) > variant.start_online_updates:` it updates.
    # Since we are resuming, `start_step` > `start_online_updates` (likely).
    # So it will update immediately after 1 trajectory.
    # Is that enough?
    # The buffer size is `online_buffer_size`.
    # If the buffer was full before, we are starting with empty buffer.
    # Maybe we should fill it up to `online_buffer_size` or at least `start_online_updates`?
    # But `collect_traj` takes time.
    # If we just let the loop run, it will collect 1 traj (say 50 steps), then try to update.
    # If `start_online_updates` is 500, it won't update until 10 trajs.
    # But `i` (step) is already large.
    # The loop condition `if len(online_replay_buffer) > variant.start_online_updates` checks buffer length, not step `i`.
    # So it will naturally wait until buffer is filled enough.
    # BUT, `i` is used for logging and scheduling.
    # If we start at 10000, `i` is 10000.
    # We collect 1 traj. Buffer len = 50.
    # `len > 500` is False.
    # Loop continues. `i` does NOT increment because `i` increments inside the update loop!
    # Wait, let's check `trajwise_alternating_training_loop` in `train_utils_sim.py`.
    
    # In `trajwise_alternating_training_loop`:
    # while i <= variant.max_steps:
    #     traj = collect_traj(...)
    #     add_online_data_to_buffer(...)
    #     if len(online_replay_buffer) > variant.start_online_updates:
    #         for _ in range(num_gradsteps):
    #             ...
    #             i += 1
    
    # So `i` only increments when we update.
    # If we start with `i = start_step`, and empty buffer.
    # We collect data. `i` stays at `start_step`.
    # Once buffer > `start_online_updates`, we start updating and `i` increments.
    # This seems correct! We don't need to explicitly "refill" the buffer in a separate step, 
    # the loop will naturally fill it until it's ready to update.
    # The user said "refills the replay buffer with data from the loaded checkpoint policy".
    # This might just mean "start collecting data with the loaded policy".
    # Which the loop does.
    # So I think just calling the loop is sufficient, provided `i` is initialized to `start_step`.
    
    # However, there is one catch:
    # If `start_step` is high, we might want to ensure we don't re-run the "initial evaluation" or "initial drop" logic if it was already done?
    # The loop has:
    # if i == 0: ... initial eval ...
    # if i % drop_every == 1000: ... drop beta ...
    
    # If we start at 10000:
    # `i` is 10000.
    # `i == 0` is False.
    # `i % drop_every == 1000`. If drop_every is e.g. 10000, then 10000 % 10000 == 0 != 1000.
    # If drop_every is 5000. 10000 % 5000 == 0.
    # So we are good.
    
    # One detail: "refills the replay buffer with data from the loaded checkpoint policy"
    # If the user meant "fill it up COMPLETELY before starting training", that would be different.
    # But standard RL usually just needs enough to sample a batch.
    # `start_online_updates` controls that.
    # So I will stick with just calling the loop.
    
    trajwise_alternating_training_loop(variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger, shard_fn=shard_fn, agent_dp=agent_dp, init_states=init_states, wait=variant.delay, start_step=start_step)

if __name__ == '__main__':
    import argparse
    import logging
    import sys
    import tempfile
    from jaxrl2.utils.launch_util import parse_training_args

    # Patch before robosuite imports
    _original = logging.FileHandler

    class PatchedFileHandler(_original):
        def __init__(self, filename, *args, **kwargs):
            if filename == "/tmp/robosuite.log":
                filename = tempfile.mkstemp(prefix="robosuite_", suffix=".log")[1]
                print(f"Monkey-patched logs to {filename}")
                
            super().__init__(filename, *args, **kwargs)

    logging.FileHandler = PatchedFileHandler

    parser = argparse.ArgumentParser()
    
    # New argument for resumption
    parser.add_argument('resumption_checkpoint_folder', type=str, help="Path to the folder containing checkpoints to resume from")

    parser.add_argument('--delay', default=10, help="delay before drop, IMPLEMENTED (not heavily tested though)", type=int)
    parser.add_argument('--task_id', default=22, help="task id", type=int)
    parser.add_argument('--seed', default=42, help='Random seed.', type=int)
    parser.add_argument('--launch_group_id', default='', help='group id used to group runs on wandb.')
    parser.add_argument('--eval_episodes', default=50,help='Number of episodes used for evaluation.', type=int)
    parser.add_argument('--env', default='libero', help='name of environment')
    parser.add_argument('--log_interval', default=1000, help='Logging interval.', type=int)
    parser.add_argument('--eval_interval', default=10000, help='Eval interval.', type=int)
    parser.add_argument('--checkpoint_interval', default=10000, help='checkpoint interval.', type=int)
    parser.add_argument('--batch_size', default=16, help='Mini batch size.', type=int)
    parser.add_argument('--max_steps', default=int(1e6), help='Number of training steps.', type=int)
    parser.add_argument('--add_states', default=1, help='whether to add low-dim states to the obervations', type=int)
    parser.add_argument('--wandb_project', default='cql_sim_online', help='wandb project')
    parser.add_argument('--start_online_updates', default=1000, help='number of steps to collect before starting online updates', type=int)
    parser.add_argument('--algorithm', default='pixel_sac', help='type of algorithm')
    parser.add_argument('--prefix', default='', help='prefix to use for wandb')
    parser.add_argument('--suffix', default='', help='suffix to use for wandb')
    parser.add_argument('--multi_grad_step', default=1, help='Number of graident steps to take per environment step, aka UTD', type=int)
    parser.add_argument('--resize_image', default=-1, help='the size of image if need resizing', type=int)
    parser.add_argument('--query_freq', default=-1, help='query frequency', type=int)
    parser.add_argument('--beta', default=0.0, help='KL penalty coefficient', type=float)
    parser.add_argument('--tanh_distribution', default=1, help='use tanh distribution', type=int)
    parser.add_argument('--std_init_scale', default=1e-2, help='initialization scale for std', type=float)
    parser.add_argument('--per_step', default=0, help='0: not per step, 1: per step', type=int)
    parser.add_argument('--use_entropy', default=0, help='0: no entropy in sac, 1: entropy target', type=int)
    parser.add_argument('--drop_every', default=0, help='drop beta every N steps', type=int)

    train_args_dict = dict(
        actor_lr=1e-4,
        critic_lr= 3e-4,
        temp_lr=3e-4,
        hidden_dims= (128, 128, 128),
        cnn_features= (32, 32, 32, 32),
        cnn_strides= (2, 1, 1, 1),
        cnn_padding= 'VALID',
        latent_dim= 50,
        discount= 0.999,
        tau= 0.005,
        critic_reduction = 'mean',
        dropout_rate=0.0,
        aug_next=1,
        use_bottleneck=True,
        encoder_type='small',
        encoder_norm='group',
        use_spatial_softmax=True,
        softmax_temperature=-1,
        target_entropy='auto',
        num_qs=10,
        action_magnitude=1.0,
        num_cameras=1,
        )

    variant, args = parse_training_args(train_args_dict, parser)
    
    # Extract resumption_checkpoint_folder from args (it's not in variant because parse_training_args puts unknown args in variant but known args in args? No, parse_training_args returns (variant, args). 
    # Wait, parse_training_args usually puts everything in variant.
    # Let's check if resumption_checkpoint_folder is in variant.
    # parse_training_args implementation:
    # args = parser.parse_args()
    # variant = vars(args)
    # ...
    # So yes, it should be in variant.
    
    resumption_checkpoint_folder = variant.pop('resumption_checkpoint_folder')
    
    print(variant)
    main(variant, resumption_checkpoint_folder)
    sys.exit()
