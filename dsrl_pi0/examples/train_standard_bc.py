"""Standard BC baseline (App. E.2.1): same small policy as DSBC, trained on FRS action chunks."""

from __future__ import annotations

import os
import pathlib
import pickle

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.spaces import Box, Dict
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from examples.train_utils_sim_variable import LIBERO_DUMMY_ACTION, obs_to_img, obs_to_qpos
from examples.vlm_steering.training.train_utils_with_vlm_steering import _bc_weighted_update_jit
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
from jaxrl2.data import ReplayBuffer
from jaxrl2.utils.general_utils import add_batch_dim
from openpi.training import config as openpi_config


def _get_libero_env(task, resolution, seed):
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env, task.language


def _load_success_transitions(buffer_path: str, horizon: int):
    with open(buffer_path, "rb") as f:
        payload = pickle.load(f)
    rows = []
    for traj in payload["trajectories"]:
        if not traj.get("is_success"):
            continue
        chunks = traj.get("robot_action_chunks")
        if not chunks:
            raise ValueError(
                f"{buffer_path} has no robot_action_chunks; recollect FRS successes with the standard-BC launcher"
            )
        for obs, chunk in zip(traj["observations"], chunks):
            action = np.asarray(chunk, dtype=np.float32).reshape(-1, 7)
            if action.shape[0] < horizon:
                pad = np.repeat(action[-1:, :], horizon - action.shape[0], axis=0)
                action = np.concatenate([action, pad], axis=0)
            action = action[:horizon]
            rows.append((obs, np.clip(action, -1.0, 1.0).reshape(1, horizon * 7)))
    if not rows:
        raise RuntimeError(f"No successful FRS trajectories in {buffer_path}")
    return rows


def main(variant):
    del openpi_config
    horizon = int(variant.query_freq)
    action_dim = horizon * 7
    suite = benchmark.get_benchmark_dict()[str(variant.benchmark_name)]()
    task = suite.get_task(int(variant.task_id))
    init_states = suite.get_task_init_states(int(variant.task_id))
    env, task_description = _get_libero_env(task, 256, variant.seed)
    variant.env = "libero"
    variant.task_description = task_description

    rows = _load_success_transitions(variant.offline_buffer, horizon)
    image_shape = (variant.resize_image, variant.resize_image, 3, 1)
    obs_space = Dict(
        {
            "pixels": Box(low=0, high=255, shape=image_shape, dtype=np.uint8),
            "state": Box(low=-1.0, high=1.0, shape=(8, 1), dtype=np.float32),
        }
    )
    action_space = Box(low=-1, high=1, shape=(1, action_dim), dtype=np.float32)
    buffer = ReplayBuffer(obs_space, action_space, max(len(rows), 1))
    for obs, action in rows:
        flat = {k: np.asarray(v)[0] for k, v in obs.items()}
        buffer.insert(
            dict(
                observations=flat,
                next_observations=flat,
                actions=action,
                next_actions=action,
                rewards=0.0,
                masks=1.0,
                discount=1.0,
            )
        )

    kwargs = dict(variant["train_kwargs"])
    kwargs.update(
        kl_exponent=getattr(variant, "kl_exponent", 1),
        beta=0.0,
        std_init_scale=variant.std_init_scale,
        tanh_distribution=1,
        use_entropy=0,
    )
    agent = PixelSACLearner(
        variant.seed,
        add_batch_dim(obs_space.sample()),
        add_batch_dim(action_space.sample()),
        **kwargs,
    )
    print(f"Standard BC: {len(rows)} successful chunks, {variant.bc_max_steps} NLL steps", flush=True)
    for step in range(1, int(variant.bc_max_steps) + 1):
        batch = buffer.sample(int(variant.batch_size))
        agent._rng, agent._actor, loss = _bc_weighted_update_jit(
            agent._rng, agent._actor, batch, weight=jnp.float32(1.0), use_nll=True
        )
        if step == 1 or step % int(variant.log_interval) == 0:
            print(f"[standard BC] step={step} nll={float(jax.device_get(loss)):.4f}", flush=True)

    successes = 0
    n_eval = int(variant.eval_episodes)
    for ep in range(n_eval):
        env.reset()
        obs = env.set_init_state(init_states[ep % len(init_states)])
        for _ in range(int(variant.delay)):
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
        done = False
        reward = 0.0
        chunk = None
        for t in range(400):
            if t % horizon == 0:
                image = obs_to_img(obs, variant)
                obs_dict = {
                    "pixels": image[np.newaxis, ..., np.newaxis],
                    "state": obs_to_qpos(obs, variant)[np.newaxis, ..., np.newaxis],
                }
                pred = np.asarray(agent.eval_actions(obs_dict), dtype=np.float32).reshape(horizon, 7)
                chunk = np.clip(pred, -1.0, 1.0)
            obs, reward, done, _ = env.step(chunk[t % horizon].tolist())
            if done:
                break
        successes += int(float(reward) >= 1.0 - 1e-6)
        print(f"[standard BC eval] episode {ep + 1}/{n_eval} success={done}", flush=True)
    rate = successes / max(1, n_eval)
    print(f"[standard BC] success_rate={rate:.3f} ({successes}/{n_eval})", flush=True)
    os.makedirs(variant.exp_dir, exist_ok=True)
    with open(os.path.join(variant.exp_dir, f"standard_bc_t{variant.task_id}.txt"), "w") as f:
        f.write(f"{rate}\n")
    del gym
