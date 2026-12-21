"""
Variant of train_utils_sim_variable that uses Robometer (https://github.com/robometer/robometer)
as a dense reward model instead of sparse env rewards or VLM steering.

Requires a Robometer eval server running separately:
  uv run python robometer/evals/eval_server.py \
    model_path=robometer/Robometer-4B server_port=8001

Reward modes (set via --robometer_reward_mode):
  progress:     reward_t = -(1 - robometer_progress_t)
  success_prob: reward_t = -(1 - robometer_success_prob_t)

Both produce rewards in [-1, 0], matching the sparse DSRL reward range.
"""
import io
import json
import logging
from collections import deque
from typing import Tuple
import os
from tqdm import tqdm
import numpy as np
import wandb
import jax
from openpi_client import image_tools
import requests

from .train_utils_sim_variable import (
    add_online_data_to_buffer,
    perform_control_eval,
    obs_to_img,
    obs_to_vlm_rgb,
    obs_to_pi_zero_input,
    obs_to_qpos,
    LIBERO_DUMMY_ACTION,
    SCHEDULE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Robometer eval-server client (adapted from robometer/scripts/example_inference.py)
# ---------------------------------------------------------------------------

def _numpy_to_npy_file_tuple(arr: np.ndarray, filename: str):
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)
    return (filename, buf, "application/octet-stream")


def _build_multipart_payload(samples):
    files = {}
    data = {}
    numpy_fields = ["frames", "lang_vector", "video_embeddings"]
    for i, sample in enumerate(samples):
        sample_copy = json.loads(json.dumps(sample, default=str))
        traj = sample.get("trajectory", {})
        traj_copy = sample_copy.get("trajectory", {})
        for field in numpy_fields:
            val = traj.get(field, None)
            if val is None:
                continue
            if hasattr(val, "detach") and hasattr(val, "cpu"):
                val = val.detach().cpu().numpy()
            if isinstance(val, np.ndarray):
                file_key = f"sample_{i}_trajectory_{field}"
                files[file_key] = _numpy_to_npy_file_tuple(val, f"{file_key}.npy")
                traj_copy[field] = {"__numpy_file__": file_key}
            else:
                traj_copy[field] = val
        if "frames_shape" in traj_copy and isinstance(traj_copy["frames_shape"], (tuple, list)):
            traj_copy["frames_shape"] = [int(x) for x in traj_copy["frames_shape"]]
        sample_copy["trajectory"] = traj_copy
        data[f"sample_{i}"] = json.dumps(sample_copy)
    return files, data


def query_robometer(
    eval_server_url: str,
    frames: np.ndarray,
    task: str,
    timeout_s: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Query Robometer eval server for per-frame progress and success predictions.

    Args:
        eval_server_url: Base URL, e.g. ``http://localhost:8001``.
        frames: uint8 (T, H, W, C) trajectory frames.
        task: Language instruction.
        timeout_s: HTTP request timeout.

    Returns:
        (progress, success_probs) – both float32 arrays, one entry per frame.
    """
    T = int(frames.shape[0])
    sample = {
        "sample_type": "progress",
        "trajectory": {
            "frames": frames,
            "frames_shape": list(frames.shape),
            "task": task,
            "id": "0",
            "metadata": {"subsequence_length": T},
            "video_embeddings": None,
        },
    }
    files, data = _build_multipart_payload([sample])
    data["use_frame_steps"] = "false"
    url = eval_server_url.rstrip("/") + "/evaluate_batch_npy"
    resp = requests.post(url, files=files, data=data, timeout=timeout_s)
    resp.raise_for_status()
    outputs = resp.json()

    outputs_progress = outputs.get("outputs_progress")
    if outputs_progress is None:
        raise ValueError("No `outputs_progress` in Robometer server response")
    progress_pred = outputs_progress.get("progress_pred", [])
    progress = (
        np.array(progress_pred[0], dtype=np.float32)
        if progress_pred and len(progress_pred) > 0
        else np.zeros(T, dtype=np.float32)
    )

    outputs_success = outputs.get("outputs_success", {})
    success_probs = outputs_success.get("success_probs", []) if outputs_success else []
    success = (
        np.array(success_probs[0], dtype=np.float32)
        if success_probs and len(success_probs) > 0
        else np.zeros(T, dtype=np.float32)
    )
    return progress, success


# ---------------------------------------------------------------------------
# Trajectory collection with Robometer dense rewards
# ---------------------------------------------------------------------------

def collect_traj(variant, agent, env, i, agent_dp=None, wait=0):
    query_frequency = max(1, variant.get("query_freq", 1))
    residual_query_freq = max(1, variant.get("residual_query_freq", 1))
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward

    robometer_url = str(variant.get("robometer_server_url", ""))
    robometer_mode = str(variant.get("robometer_reward_mode", "progress"))
    robometer_timeout = float(variant.get("robometer_timeout_s", 120.0))

    agent._rng, rng = jax.random.split(agent._rng)

    if 'libero' in variant.env:
        obs = env.reset()
    elif 'aloha' in variant.env:
        obs, _ = env.reset()

    image_list = []
    rewards = []
    action_list = []
    obs_list = []
    last_noise = None
    last_actions_noise = None

    # 224×224 frames at each query step for Robometer (+ final obs)
    robometer_frames = []

    for _ in range(wait):
        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)

    if variant.probe:
        max_chunks = (variant.max_timesteps * variant.probe_fraction) // query_frequency
        n_chunks = np.random.randint(0, max_chunks + 1)
        n_probe_steps = n_chunks * query_frequency
        if n_probe_steps > 0:
            print(f"Probing for {n_probe_steps} steps")
            for p in range(n_probe_steps):
                if p % query_frequency == 0:
                    obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                    actions = agent_dp.infer(obs_pi_zero)["actions"]
                action_t = actions[p % query_frequency]
                if 'libero' in variant.env:
                    obs, reward, done, _ = env.step(action_t)
                elif 'aloha' in variant.env:
                    obs, reward, terminated, truncated, _ = env.step(action_t)
                    done = terminated or truncated
                if done:
                    obs = env.reset()
                    if 'aloha' in variant.env:
                        obs, _ = obs
                    break
            sim_state = env.get_sim_state()
            if 'libero' in variant.env:
                _ = env.reset()
            elif 'aloha' in variant.env:
                _, _ = env.reset()
            env.set_init_state(sim_state)

    horizon = 10 if "pi05" in variant.openpi_config else 50

    for t in tqdm(range(max_timesteps - wait)):
        curr_image = obs_to_img(obs, variant)
        qpos = obs_to_qpos(obs, variant)

        if variant.add_states:
            obs_dict = {
                'pixels': curr_image[np.newaxis, ..., np.newaxis],
                'state': qpos[np.newaxis, ..., np.newaxis],
            }
        else:
            obs_dict = {
                'pixels': curr_image[np.newaxis, ..., np.newaxis],
            }

        if t % query_frequency == 0:
            assert agent_dp is not None
            base_query_idx = t // query_frequency
            get_new_noise = (base_query_idx % residual_query_freq == 0)

            robometer_frames.append(obs_to_vlm_rgb(obs, variant))

            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            if get_new_noise:
                rng, key = jax.random.split(rng)
                if i == -1:
                    noise = jax.random.normal(key, (1, *agent.action_chunk_shape))
                    noise_repeat = jax.numpy.repeat(noise[:, -1:, :], horizon - noise.shape[1], axis=1)
                    noise = jax.numpy.concatenate([noise, noise_repeat], axis=1)
                    actions_noise = noise[0, :agent.action_chunk_shape[0], :]
                else:
                    actions_noise = agent.sample_actions(obs_dict)
                    actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                    noise = np.repeat(actions_noise[-1:, :], horizon - actions_noise.shape[0], axis=0)
                    noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
                last_noise = noise
                last_actions_noise = actions_noise
            else:
                noise = last_noise
                actions_noise = last_actions_noise

            actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
            action_list.append(actions_noise)
            obs_list.append(obs_dict)

            if np.ndim(actions) == 3 and actions.shape[0] == 1:
                actions = np.asarray(actions[0])

        action_t = actions[t % query_frequency]
        if np.ndim(action_t) > 1:
            action_t = np.asarray(action_t).flatten()

        if 'libero' in variant.env:
            obs, reward, done, _ = env.step(action_t)
        elif 'aloha' in variant.env:
            obs, reward, terminated, truncated, _ = env.step(action_t)
            done = terminated or truncated

        rewards.append(reward)
        image_list.append(curr_image)
        if done:
            break

    # Final observation
    curr_image = obs_to_img(obs, variant)
    qpos = obs_to_qpos(obs, variant)
    obs_dict = {
        'pixels': curr_image[np.newaxis, ..., np.newaxis],
        'state': qpos[np.newaxis, ..., np.newaxis],
    }
    obs_list.append(obs_dict)
    image_list.append(curr_image)
    robometer_frames.append(obs_to_vlm_rgb(obs, variant))

    rewards_env = np.array(rewards)
    episode_return = float(np.sum(rewards_env[rewards_env != None]))
    is_success = (reward == env_max_reward)
    print(f'Rollout Done: {episode_return=}, Success: {is_success}')

    query_steps = len(action_list)

    # ---- Robometer dense rewards ----
    rm_log = {}
    if robometer_url:
        try:
            frames_arr = np.stack(robometer_frames, axis=0).astype(np.uint8)
            task_desc = str(getattr(variant, "task_description", ""))
            rm_progress, rm_success = query_robometer(
                robometer_url, frames_arr, task_desc, timeout_s=robometer_timeout,
            )

            rm_values = rm_success if robometer_mode == "success_prob" else rm_progress

            # robometer_frames has query_steps+1 entries (one per query step + final obs).
            # Reward for query step q uses the prediction at frame q+1 (the next obs).
            if len(rm_values) >= query_steps + 1:
                dense_rewards = -(1.0 - rm_values[1:query_steps + 1])
            elif len(rm_values) >= query_steps:
                dense_rewards = -(1.0 - rm_values[:query_steps])
            else:
                indices = np.linspace(0, len(rm_values) - 1, query_steps).astype(int)
                dense_rewards = -(1.0 - rm_values[indices])

            if is_success:
                masks = np.concatenate([np.ones(query_steps - 1), [0.0]])
            else:
                masks = np.ones(query_steps)
            final_rewards = dense_rewards.astype(np.float32)

            rm_log = {
                "robometer/progress_mean": float(np.mean(rm_progress)),
                "robometer/progress_final": float(rm_progress[-1]) if len(rm_progress) > 0 else 0.0,
                "robometer/success_mean": float(np.mean(rm_success)) if len(rm_success) > 0 else 0.0,
                "robometer/success_final": float(rm_success[-1]) if len(rm_success) > 0 else 0.0,
                "robometer/dense_reward_mean": float(np.mean(final_rewards)),
                "robometer/dense_reward_min": float(np.min(final_rewards)),
                "robometer/dense_reward_max": float(np.max(final_rewards)),
            }
            print(f"[Robometer {robometer_mode}] progress_final={rm_log['robometer/progress_final']:.3f} "
                  f"success_final={rm_log['robometer/success_final']:.3f} "
                  f"reward_mean={rm_log['robometer/dense_reward_mean']:.3f}")

        except Exception as e:
            logger.warning("Robometer query failed: %s; falling back to sparse rewards", e)
            final_rewards, masks = _sparse_rewards(query_steps, is_success)
    else:
        final_rewards, masks = _sparse_rewards(query_steps, is_success)

    return {
        'observations': obs_list,
        'actions': action_list,
        'rewards': final_rewards,
        'masks': masks,
        'is_success': is_success,
        'episode_return': episode_return,
        'images': image_list,
        'env_steps': t + 1,
        'robometer_log': rm_log,
    }


def _sparse_rewards(query_steps: int, is_success: bool):
    if is_success:
        rewards = np.concatenate([-np.ones(query_steps - 1), [0.0]])
        masks = np.concatenate([np.ones(query_steps - 1), [0.0]])
    else:
        rewards = -np.ones(query_steps)
        masks = np.ones(query_steps)
    return rewards, masks


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def trajwise_alternating_training_loop(
    variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger,
    perform_control_evals=True, shard_fn=None, agent_dp=None, init_states=None, wait=0, start_step=0,
):
    replay_buffer_iterator = replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        replay_buffer_iterator = map(shard_fn, replay_buffer_iterator)

    kl_buffer = deque(maxlen=1000)
    total_env_steps = 0
    i = start_step

    wandb_logger.log({'num_online_samples': 0}, step=i)
    wandb_logger.log({'num_online_trajs': 0}, step=i)
    wandb_logger.log({'env_steps': 0}, step=i)
    wandb_logger.log({
        'robometer/reward_mode': variant.get("robometer_reward_mode", "progress"),
    }, step=i)

    with tqdm(total=variant.max_steps, initial=start_step) as pbar:
        while i <= variant.max_steps:
            traj = collect_traj(variant, agent, env, i, agent_dp, wait=wait)
            traj_id = online_replay_buffer._traj_counter
            add_online_data_to_buffer(variant, traj, online_replay_buffer)
            total_env_steps += traj['env_steps']
            print('online buffer timesteps length:', len(online_replay_buffer))
            print('online buffer num traj:', traj_id + 1)
            print('total env steps:', total_env_steps)

            if variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = len(traj["rewards"]) * variant.multi_grad_step

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    if i == 0:
                        print('performing evaluation for initial checkpoint')
                        if perform_control_evals:
                            print(f"init states: {len(init_states)} states")
                            perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                    batch = next(replay_buffer_iterator)
                    update_info = agent.update(batch)
                    kl_value = jax.device_get(update_info["kl"])
                    kl_buffer.append(float(kl_value))

                    pbar.update()
                    i += 1

                    if variant.drop_every > 0 and i > 0 and i % variant.drop_every == 1000:
                        current_beta = agent.beta
                        closest_idx = -1
                        min_diff = 1e9
                        for idx, b in enumerate(SCHEDULE):
                            diff = abs(b - current_beta)
                            if diff < min_diff:
                                min_diff = diff
                                closest_idx = idx
                        if min_diff < 1e-4:
                            if closest_idx + 1 < len(SCHEDULE):
                                new_beta = SCHEDULE[closest_idx + 1]
                                agent.beta = new_beta
                                print(f"Step {i}: Dropping beta from {current_beta} to {new_beta}")

                    if i % variant.log_interval == 0 or (i % 20 == 1 and i < variant.log_interval):
                        update_info = {k: jax.device_get(v) for k, v in update_info.items()}
                        for k, v in update_info.items():
                            if v.ndim == 0:
                                wandb_logger.log({f'training/{k}': v}, step=i)
                            elif v.ndim <= 2:
                                wandb_logger.log_histogram(f'training/{k}', v, i)
                        if len(kl_buffer) > 10:
                            kl95 = float(np.percentile(kl_buffer, 95))
                            wandb_logger.log({'training/kl95': kl95}, step=i)
                            kl_buffer.clear()
                        log_payload = {
                            'replay_buffer_size': len(online_replay_buffer),
                            'episode_return (exploration)': traj['episode_return'],
                            'is_success (exploration)': int(traj['is_success']),
                            'training/beta': agent.beta,
                        }
                        rm_log = traj.get('robometer_log', {})
                        log_payload.update(rm_log)
                        wandb_logger.log(log_payload, i)

                    if i % variant.eval_interval == 0:
                        wandb_logger.log({'num_online_samples': len(online_replay_buffer)}, step=i)
                        wandb_logger.log({'num_online_trajs': traj_id + 1}, step=i)
                        wandb_logger.log({'env_steps': total_env_steps}, step=i)
                        success_rate = 0.0
                        if perform_control_evals:
                            print(f"init states: {init_states}")
                            success_rate = perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)

                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                        if variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                            save_dir = os.path.abspath(variant.outputdir)
                            agent.save_checkpoint(save_dir, i, variant.checkpoint_interval)
                            cp_dir = os.path.join(save_dir, f"checkpoint_{i}")
                            if os.path.exists(cp_dir):
                                with open(os.path.join(cp_dir, f"success_rate_{success_rate:.2f}.txt"), "w") as f:
                                    f.write(str(success_rate))

                        if success_rate >= 1.0:
                            print(f"Goal reached: success rate is {success_rate}. Stopping training at step {i}.")
                            return

                        if i < 250000:
                            variant.eval_interval = 50000
                            variant.checkpoint_interval = 50000
                        else:
                            variant.eval_interval = 20000
                            variant.checkpoint_interval = 20000
