"""
Task 18 only: sample two noise seeds (L2 distance >= 0.5), interpolate x*seed1 + (1-x)*seed2
for x in [0, 0.01, ..., 1], and save first actions to an npz.

Usage:
  python -m dsrl_pi0.examples.eval_task18_noise_interpolation \\
    --checkpoint_dir /path/to/pi0_checkpoint \\
    --config pi0_libero \\
    --out_path task18_noise_interpolation.npz
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import jax
import numpy as np
from tqdm import tqdm

import pathlib

root_dir = str(pathlib.Path(__file__).resolve().parents[2])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

_original_fh = logging.FileHandler
class _PatchedFileHandler(_original_fh):
    def __init__(self, filename, *args, **kwargs):
        if filename == "/tmp/robosuite.log":
            import tempfile
            filename = tempfile.mkstemp(prefix="robosuite_", suffix=".log")[1]
        super().__init__(filename, *args, **kwargs)
logging.FileHandler = _PatchedFileHandler

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from openpi.training import config as openpi_config
from openpi.policies import policy_config
from openpi.shared import download

from dsrl_pi0.examples.train_utils_sim_variable import obs_to_pi_zero_input

TASK_ID = 18
HORIZON = 50
NOISE_SHAPE = (1, 32)
MIN_SEED_DISTANCE = 0.5
X_VALUES = np.arange(0, 1.01, 0.01)  # [0, 0.01, ..., 1] -> 101 points
INFER_BATCH_SIZE = 20


def _get_libero_env(task, resolution: int, seed: int):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


class Variant(dict):
    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)
    def __setattr__(self, name, value):
        self[name] = value


def collect_one_trajectory(env, agent_dp, variant, init_state=None, rng_key=None):
    """One rollout; return traj with pi0_obs at step 0."""
    query_freq = variant.query_freq
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    horizon = getattr(variant, "horizon", HORIZON)
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    obs = env.set_init_state(init_state) if init_state is not None else (env.reset()[0] if "libero" not in variant.env else env.reset())
    pi0_obs_at_0 = None
    for t in range(max_timesteps):
        if t % query_freq == 0:
            rng_key, key = jax.random.split(rng_key)
            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            noise = jax.random.normal(key, (1, horizon, 32))
            executed = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
            executed = np.asarray(executed)
            if executed.ndim == 3:
                executed = executed[0]
        if t == 0:
            pi0_obs_at_0 = copy.deepcopy(obs_to_pi_zero_input(obs, variant))
        action_t = executed[t % query_freq, :]
        obs, reward, done, _ = env.step(action_t)
        if done:
            break
    return {"pi0_obs_at_0": pi0_obs_at_0, "success": reward == env_max_reward}


def sample_two_noise_seeds(min_distance: float, shape: tuple, rng: np.random.Generator) -> np.ndarray:
    """Return (2, *shape) with pairwise L2 >= min_distance."""
    seeds = []
    max_attempts = 10000
    for _ in range(max_attempts):
        if len(seeds) >= 2:
            break
        cand = rng.standard_normal(shape).astype(np.float32)
        cand_flat = cand.ravel()
        ok = True
        for s in seeds:
            if np.linalg.norm(cand_flat - s.ravel()) < min_distance:
                ok = False
                break
        if ok:
            seeds.append(cand_flat.copy())
    if len(seeds) < 2:
        raise RuntimeError(f"Could not sample 2 seeds with min_distance {min_distance} in {max_attempts} attempts.")
    return np.stack(seeds).reshape(2, *shape)


def main():
    parser = argparse.ArgumentParser(description="Task 18: interpolate between two noise seeds, save first actions")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--config", type=str, default="pi0_libero")
    parser.add_argument("--out_path", type=str, default="task18_noise_interpolation.npz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--max_rollouts", type=int, default=200, help="Max rollouts to get one traj for context")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(args.seed)

    checkpoint_dir = download.maybe_download(args.checkpoint_dir)
    config = openpi_config.get_config(args.config)
    agent_dp = policy_config.create_trained_policy(config, checkpoint_dir)

    variant = Variant({
        "env": "libero",
        "query_freq": 5,
        "max_timesteps": 400,
        "env_max_reward": 1,
        "horizon": HORIZON,
        "seed": args.seed,
    })

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_90"]()
    task = task_suite.get_task(TASK_ID)
    init_states = task_suite.get_task_init_states(TASK_ID)
    env, task_description = _get_libero_env(task, args.resolution, args.seed)
    variant.task_description = task_description

    rng_key = jax.random.PRNGKey(args.seed + TASK_ID * 1000)
    pi0_obs = None
    for rollout_idx in range(args.max_rollouts):
        init_state = init_states[rollout_idx % len(init_states)]
        traj = collect_one_trajectory(env, agent_dp, variant, init_state=init_state, rng_key=rng_key)
        rng_key = jax.random.split(rng_key)[0]
        if traj["pi0_obs_at_0"] is not None:
            pi0_obs = traj["pi0_obs_at_0"]
            break
    env.close()
    if pi0_obs is None:
        raise RuntimeError("No trajectory with pi0_obs_at_0 for task 18.")

    seed1, seed2 = sample_two_noise_seeds(MIN_SEED_DISTANCE, NOISE_SHAPE, rng)
    d = np.linalg.norm(seed1.ravel() - seed2.ravel())
    print(f"Two noise seeds: L2 distance = {d:.4f} (required >= {MIN_SEED_DISTANCE})")

    # Interpolate: for each x, noise = x*seed1 + (1-x)*seed2, shape (1, 32) then (horizon, 32)
    n_x = len(X_VALUES)
    first_actions_list = []
    for start in tqdm(range(0, n_x, INFER_BATCH_SIZE), desc="interpolation"):
        end = min(start + INFER_BATCH_SIZE, n_x)
        x_batch = X_VALUES[start:end]  # (batch,)
        # (batch, 1, 32)
        interp = x_batch[:, np.newaxis, np.newaxis] * seed1 + (1 - x_batch[:, np.newaxis, np.newaxis]) * seed2
        # (batch, horizon, 32)
        noise_batch = np.repeat(interp.astype(np.float32), HORIZON, axis=1)
        out = agent_dp.infer(pi0_obs, noise=noise_batch)
        act = np.asarray(out["actions"])  # (batch, action_horizon, action_dim)
        first_actions_list.append(act[:, 0, :])
    first_actions = np.concatenate(first_actions_list, axis=0)  # (n_x, action_dim)

    # Key-value: x (as string key) -> first_action; then seed1, seed2, task_id
    save_dict = {}
    for i, x in enumerate(X_VALUES):
        save_dict[f"{x:.2f}"] = first_actions[i].astype(np.float32)
    save_dict["seed1"] = seed1
    save_dict["seed2"] = seed2
    save_dict["task_id"] = np.int32(TASK_ID)

    out_path = Path(args.out_path)
    np.savez(out_path, **save_dict)
    print(f"Saved to {out_path.absolute()} (keys: x as '0.00'..'1.00', then seed1, seed2, task_id)")


if __name__ == "__main__":
    main()
