import argparse
import sys
import os
import re
import jax
import numpy as np
import wandb
from gymnasium.spaces import Box, Dict

import pathlib
# Add dsrl_pi0 to sys.path to allow imports from examples and jaxrl2
# This allows running the script from the parent directory (openpi) or the script directory
root_dir = str(pathlib.Path(__file__).parent.parent.resolve())
if root_dir not in sys.path:
    sys.path.append(root_dir)

import argparse
import logging
import sys
import tempfile

# Patch before robosuite imports
_original = logging.FileHandler

class PatchedFileHandler(_original):
    def __init__(self, filename, *args, **kwargs):
        if filename == "/tmp/robosuite.log":
            filename = tempfile.mkstemp(prefix="robosuite_", suffix=".log")[1]
            print(f"Monkey-patched logs to {filename}")
                                                                                                
        super().__init__(filename, *args, **kwargs)

logging.FileHandler = PatchedFileHandler

from examples.train_sim import _get_libero_env, DummyEnv
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
from examples.train_utils_sim import perform_control_eval
from openpi.training import config as openpi_config
from openpi.policies import policy_config
from openpi.shared import download
from libero.libero import benchmark

class Variant(dict):
    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)
    def __setattr__(self, name, value):
        self[name] = value

class DummyLogger:
    def log(self, data, step=None):
        pass
        # print(f"Step {step}: {data}")
    
    def log_histogram(self, name, data, step=None):
        pass

def main():
    parser = argparse.ArgumentParser(description="Run evaluation for DSRL")
    parser.add_argument("checkpoint_path", type=str, help="Path to the checkpoint")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint_path
    abs_path = os.path.abspath(checkpoint_path)
    
    # Path Validation
    valid_folders = [
        "libero_constrained_schedule_upgrade",
        "libero_constrained_granular_long",
        "libero_constrained_granular_fewer_logs"
    ]
    
    if not any(folder in abs_path for folder in valid_folders):
        raise ValueError(f"Checkpoint must be from one of these folders: {valid_folders}")

    # Infer task_id from checkpoint path
    # Supports both dsrl_{id}_... and DSRL_pi0_Libero_{id} formats
    task_match = re.search(r"(?:dsrl_|DSRL_pi0_Libero_)(\d+)", abs_path)
    if task_match:
        task_id = int(task_match.group(1))
        print(f"Inferred task_id: {task_id}")
    else:
        # Fallback or error? For now defaulting as before but maybe should error given strictness
        task_id = 22
        print(f"Could not infer task_id from path, defaulting to {task_id}")

    # Determine Experiment Type and Parameters
    is_schedule = "libero_constrained_schedule_upgrade" in abs_path
    
    # Default values
    beta = 0.005 # Default fallback
    tanh_distribution = False # Default for both scripts (0)
    use_entropy = True # Default for schedule (1), granular checks path
    
    if is_schedule:
        print("Detected Schedule Experiment")
        # Extract drop_every (sched)
        sched_match = re.search(r"sched_(\d+)", abs_path)
        drop_every = int(sched_match.group(1)) if sched_match else 80000
        
        # Extract step from checkpoint path
        # Assuming format .../checkpoint(\d+)/?
        step_match = re.search(r"checkpoint(\d+)", abs_path)
        if step_match:
            step = int(step_match.group(1))
            
            # Calculate Beta based on schedule
            # Schedule: 0.3 -> 0.1 -> 0.03 -> 0.01
            # Changes every drop_every steps
            # Logic from train_utils_sim.py (implied) / libero_schedule.sh
            # 0 * drop_every <= step < 1 * drop_every: 0.3
            # 1 * drop_every <= step < 2 * drop_every: 0.1
            # 2 * drop_every <= step < 3 * drop_every: 0.03
            # 3 * drop_every <= step: 0.01
            
            schedule_idx = (step - 1000) // drop_every
            if schedule_idx == 0:
                beta = 0.3
            elif schedule_idx == 1:
                beta = 0.1
            elif schedule_idx == 2:
                beta = 0.03
            else:
                beta = 0.01
            print(f"Calculated beta: {beta} for step {step} (drop_every={drop_every})")
        else:
            print("Could not infer step from checkpoint path for schedule, using default beta")
            
        use_entropy = True
        tanh_distribution = 0

    else:
        print("Detected Granular Experiment")
        # Extract beta from path
        beta_match = re.search(r"beta_([0-9.]+)", abs_path)
        if beta_match:
            beta = float(beta_match.group(1))
            print(f"Inferred beta: {beta}")
        
        # Extract entropy setting
        entropy_match = re.search(r"entropy_(\d+)", abs_path)
        if entropy_match:
            use_entropy = bool(int(entropy_match.group(1)))
            print(f"Inferred use_entropy: {use_entropy}")
            
        tanh_distribution = 0 # Explicitly 0 in script

    # Configuration
    variant = Variant({
        'env': 'libero',
        'resize_image': 64,
        'action_magnitude': 1.0,
        'query_freq': 5,
        'hidden_dims': (128, 128, 128),
        'max_steps': 500000,
        'eval_episodes': 50,
        'seed': 7,
        'task_id': task_id,
        'add_states': 1,
        'num_cameras': 1,
        'train_kwargs': {
             'hidden_dims': (128, 128, 128),
             'cnn_features': (32, 32, 32, 32),
             'cnn_strides': (2, 1, 1, 1),
             'cnn_padding': 'VALID',
             'latent_dim': 50,
             'discount': 0.999,
             'tau': 0.005,
             'critic_reduction': 'mean',
             'dropout_rate': 0.0,
             'aug_next': 1,
             'use_bottleneck': True,
             'encoder_type': 'small',
             'encoder_norm': 'group',
             'use_spatial_softmax': True,
             'softmax_temperature': -1,
             'target_entropy': 'auto',
             'num_qs': 10,
             'action_magnitude': 1.0,
             'num_cameras': 1,
             'tanh_distribution': tanh_distribution,
             'beta': beta, # Added beta
             'use_entropy': use_entropy, # Added use_entropy
        },
        'use_entropy': use_entropy, # Added use_entropy
        'beta': beta, # Added beta
        'tanh_distribution': tanh_distribution,
        'eval_interval': 10000, # Not used but might be accessed
        'log_interval': 500, # Not used
        'checkpoint_interval': 10000, # Not used
        'batch_size': 256, # Not used
        'multi_grad_step': 20, # Not used
        'start_online_updates': 500, # Not used
        'algorithm': 'pixel_sac',
        'prefix': 'dsrl_pi0_libero',
        'wandb_project': 'DSRL_pi0_Libero_Eval',
        'outputdir': '/tmp/dsrl_eval', # Dummy
        'env_max_reward': 1,
        'max_timesteps': 400,
    })

    # Environment Setup
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_90"]()
    task = task_suite.get_task(task_id)
    init_states = task_suite.get_task_init_states(task_id)
    env, task_description = _get_libero_env(task, 256, variant.seed)
    eval_env = env
    variant.task_description = task_description

    # Dummy Env for Agent Init
    dummy_env = DummyEnv(variant)
    # We need sample obs/action to init agent
    # In train_sim.py:
    # sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    # sample_action = add_batch_dim(dummy_env.action_space.sample())
    
    # We need add_batch_dim
    from jaxrl2.utils.general_utils import add_batch_dim
    sample_obs = add_batch_dim(dummy_env.observation_space.sample())
    sample_action = add_batch_dim(dummy_env.action_space.sample())

    # Load OpenPI Policy (Agent DP)
    config = openpi_config.get_config("pi0_libero")
    checkpoint_dir_pi0 = download.maybe_download("s3://openpi-assets/checkpoints/pi0_libero")
    agent_dp = policy_config.create_trained_policy(config, checkpoint_dir_pi0)
    print(f"Loaded pi0 policy from {checkpoint_dir_pi0}")

    # Initialize Agent
    kwargs = variant['train_kwargs']
    agent = PixelSACLearner(variant.seed, sample_obs, sample_action, **kwargs)
    
    # Restore Checkpoint
    print(f"Restoring checkpoint from {checkpoint_path}")
    agent.restore_checkpoint(abs_path)

    # Run Evaluation
    wandb_logger = DummyLogger()
    
    # perform_control_eval(agent, env, i, variant, wandb_logger, agent_dp=None, initial_states=None)
    # We pass i=1000 as step so we actually use the agent
    perform_control_eval(agent, eval_env, 1000, variant, wandb_logger, agent_dp=agent_dp, initial_states=init_states)

if __name__ == "__main__":
    main()
