"""Paper residual-RL baseline (App. E.3.1): SAC edits the frozen VLA action chunk.

The residual policy has the same pixel encoder and MLP trunk as DSRL. Its output is
clipped to ``[-action_magnitude, action_magnitude]`` (paper: 0.5) and added to the
base π₀.₅ action chunk. Probe / pretraining from PLD are disabled.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
from functools import partial

import gymnasium as gym
import jax
import numpy as np
import tensorflow as tf
from gymnasium.spaces import Box, Dict
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from tqdm import tqdm

from examples.train_utils_sim_variable import (
    LIBERO_DUMMY_ACTION,
    obs_to_img,
    obs_to_pi_zero_input,
    obs_to_qpos,
    perform_control_eval,
)
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
from jaxrl2.data import ReplayBuffer
from jaxrl2.utils.general_utils import add_batch_dim
from jaxrl2.utils.wandb_logger import WandBLogger, create_exp_name
from openpi.policies import policy_config
from openpi.shared import download
from openpi.training import config as openpi_config


def _get_libero_env(task, resolution, seed):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env, task.language


def _obs_dict(obs, variant):
    image = obs_to_img(obs, variant)
    out = {"pixels": image[np.newaxis, ..., np.newaxis]}
    if variant.add_states:
        out["state"] = obs_to_qpos(obs, variant)[np.newaxis, ..., np.newaxis]
    return out


def _residual_chunk(agent, obs_dict, *, explore: bool, horizon: int, magnitude: float) -> np.ndarray:
    raw = agent.sample_actions(obs_dict) if explore else agent.eval_actions(obs_dict)
    raw = np.asarray(raw, dtype=np.float32).reshape(horizon, 7)
    return np.clip(raw, -1.0, 1.0) * float(magnitude)


def _rollout(variant, agent, env, agent_dp, init_state, *, explore: bool):
    horizon = int(variant.query_freq)
    magnitude = float(variant.get("action_magnitude", 0.5))
    env.reset()
    obs = env.set_init_state(init_state) if init_state is not None else env.reset()
    for _ in range(int(variant.delay)):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    observations, actions, rewards = [], [], []
    done = False
    reward = 0.0
    chunk = None
    residual = None
    for t in range(int(variant.max_timesteps)):
        if t % horizon == 0:
            obs_dict = _obs_dict(obs, variant)
            base = np.asarray(agent_dp.infer(obs_to_pi_zero_input(obs, variant))["actions"], dtype=np.float32)
            residual = _residual_chunk(
                agent, obs_dict, explore=explore, horizon=horizon, magnitude=magnitude
            )
            chunk = np.clip(base[:horizon, :7] + residual, -1.0, 1.0)
            observations.append(obs_dict)
            actions.append(residual.reshape(1, horizon * 7))
        obs, reward, done, _ = env.step(chunk[t % horizon].tolist())
        rewards.append(reward)
        if done:
            break
    observations.append(_obs_dict(obs, variant))
    success = float(reward) >= 1.0 - 1e-6
    query_steps = len(actions)
    if success:
        rews = np.concatenate([-np.ones(query_steps - 1), [0.0]])
        masks = np.concatenate([np.ones(query_steps - 1), [0.0]])
    else:
        rews = -np.ones(query_steps)
        masks = np.ones(query_steps)
    return {
        "observations": observations,
        "actions": actions,
        "rewards": rews,
        "masks": masks,
        "is_success": success,
        "env_steps": len(rewards),
    }


def _insert(traj, buffer, variant):
    actions = traj["actions"]
    for t in range(len(actions)):
        obs = {k: v[0] for k, v in traj["observations"][t].items()}
        nxt = {k: v[0] for k, v in traj["observations"][t + 1].items()}
        buffer.insert(
            dict(
                observations=obs,
                next_observations=nxt,
                actions=actions[t],
                next_actions=actions[t + 1] if t + 1 < len(actions) else actions[t],
                rewards=traj["rewards"][t],
                masks=traj["masks"][t],
                discount=float(variant.discount) ** int(variant.query_freq),
            )
        )
    buffer.increment_traj_counter()


def _eval(variant, agent, env, agent_dp, init_states):
    successes = 0
    n = int(variant.eval_episodes)
    for ep in range(n):
        state = init_states[ep % len(init_states)] if init_states is not None else None
        traj = _rollout(variant, agent, env, agent_dp, state, explore=False)
        successes += int(traj["is_success"])
    rate = successes / max(1, n)
    print(f"[residual eval] success_rate={rate:.3f} ({successes}/{n})", flush=True)
    return rate


def main(variant):
    del tf
    variant.env = "libero"
    variant.max_timesteps = 400
    variant.env_max_reward = 1
    if not variant.prefix:
        variant.prefix = "residual"
    expname = create_exp_name(variant.prefix, seed=variant.seed)
    variant.outputdir = os.path.join(variant.exp_dir, expname)
    os.makedirs(variant.outputdir, exist_ok=True)

    suite = benchmark.get_benchmark_dict()[str(variant.get("benchmark_name", "libero_90"))]()
    task = suite.get_task(int(variant.task_id))
    init_states = suite.get_task_init_states(int(variant.task_id))
    env, task_description = _get_libero_env(task, 256, variant.seed)
    variant.task_description = task_description

    horizon = int(variant.query_freq)
    action_dim = horizon * 7
    image_shape = (variant.resize_image, variant.resize_image, 3, 1)
    obs_space = Dict(
        {
            "pixels": Box(low=0, high=255, shape=image_shape, dtype=np.uint8),
            "state": Box(low=-1.0, high=1.0, shape=(8, 1), dtype=np.float32),
        }
    )
    action_space = Box(low=-1, high=1, shape=(1, action_dim), dtype=np.float32)
    dummy = gym.Env()
    del dummy

    kwargs = dict(variant["train_kwargs"])
    kwargs.update(
        kl_exponent=variant.kl_exponent,
        beta=variant.beta,
        std_init_scale=variant.std_init_scale,
        tanh_distribution=variant.tanh_distribution,
        use_entropy=variant.use_entropy,
    )
    sample_obs = add_batch_dim(obs_space.sample())
    sample_action = add_batch_dim(action_space.sample())
    agent = PixelSACLearner(variant.seed, sample_obs, sample_action, **kwargs)

    config = openpi_config.get_config(str(variant.get("openpi_config", "pi05_libero")))
    ckpt = variant.checkpoint_dir or download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero")
    agent_dp = policy_config.create_trained_policy(config, ckpt)
    print(f"Residual RL base policy loaded from {ckpt}", flush=True)

    buffer = ReplayBuffer(obs_space, action_space, max(1, int(variant.max_steps)))
    buffer.seed(variant.seed)
    wandb_logger = WandBLogger(
        variant.prefix != "",
        variant,
        variant.wandb_project,
        experiment_id=expname,
        output_dir=tempfile.mkdtemp(),
        group_name=variant.prefix,
    )

    # perform_control_eval is DSRL-specific; residual eval uses _eval.
    del perform_control_eval
    updates = 0
    step = 0
    pbar = tqdm(total=int(variant.max_steps))
    while step < int(variant.max_steps):
        traj = _rollout(
            variant,
            agent,
            env,
            agent_dp,
            init_states[step % len(init_states)],
            explore=True,
        )
        _insert(traj, buffer, variant)
        step += int(traj["env_steps"])
        pbar.update(int(traj["env_steps"]))
        if len(buffer) >= int(variant.batch_size) and step >= int(variant.start_online_updates):
            for _ in range(int(variant.multi_grad_step) * max(1, len(traj["actions"]))):
                agent.update(buffer.sample(int(variant.batch_size)))
                updates += 1
        if step % max(1, int(variant.eval_interval)) < int(traj["env_steps"]) or step >= int(variant.max_steps):
            rate = _eval(variant, agent, env, agent_dp, init_states)
            wandb_logger.log({"evaluation/success_rate": rate, "training/updates": updates}, step=step)
    pbar.close()
    _eval(variant, agent, env, agent_dp, init_states)
