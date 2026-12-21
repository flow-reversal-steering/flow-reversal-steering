import perturb.prepare_libero

from collections import deque
import os
from tqdm import tqdm
import numpy as np
import wandb
import jax
from openpi_client import image_tools
import math
import PIL.Image
import multiprocessing as mp
import time
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import pathlib
from concurrent.futures import ThreadPoolExecutor
import threading

_INFER_LOCK = threading.Lock()

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
SCHEDULE = [0.005, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]

def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def obs_to_img(obs, variant):
    if variant.env == 'libero':
        curr_image = obs["agentview_image"][::-1, ::-1]
    elif variant.env == 'aloha_cube':
        curr_image = obs["pixels"]["top"]
    else:
        raise NotImplementedError()
    if variant.resize_image > 0: 
        curr_image = np.array(PIL.Image.fromarray(curr_image).resize((variant.resize_image, variant.resize_image)))
    return curr_image

def obs_to_pi_zero_input(obs, variant):
    if variant.env == 'libero':
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
        wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))
        
        obs_pi_zero = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            ),
            "prompt": str(variant.task_description),
        }
    elif variant.env == 'aloha_cube':
        img = np.ascontiguousarray(obs["pixels"]["top"])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
        obs_pi_zero = {
            "state": obs["agent_pos"],
            "images": {"cam_high": np.transpose(img, (2,0,1))}
        }
    else:
        raise NotImplementedError()
    return obs_pi_zero

def obs_to_qpos(obs, variant):
    if variant.env == 'libero':
        qpos = np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        )
    elif variant.env == 'aloha_cube':
        qpos = obs["agent_pos"]
    else:
        raise NotImplementedError()
    return qpos

def _get_libero_env(task, resolution, seed):
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env

def traj_worker(rank, variant, task_id, seed, init_state, pipe):
    """Worker that runs a single trajectory and requests actions from the main process."""
    if variant.env == 'libero':
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[variant.benchmark_name]()
        task = task_suite.get_task(task_id)
        env = _get_libero_env(task, 256, seed)
    elif variant.env == 'aloha_cube':
        import gymnasium as gym
        from gymnasium.envs.registration import register
        try:
            register(
                id="gym_aloha/AlohaTransferCube-v0",
                entry_point="gym_aloha.env:AlohaEnv",
                max_episode_steps=400,
                nondeterministic=True,
                kwargs={"obs_type": "pixels", "task": "transfer_cube"},
            )
        except:
            pass
        env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    else:
        raise NotImplementedError()

    try:
        if init_state is not None:
            obs = env.set_init_state(init_state)
        else:
            obs = env.reset()
            if variant.env == 'aloha_cube':
                obs = obs[0]
        
        traj = {
            'image_list': [], 'rewards': [], 'action_list': [], 'obs_list': [], 'dones': False, 'env_steps': 0
        }
        
        query_frequency = variant.query_freq
        max_timesteps = variant.max_timesteps
        
        for t in range(max_timesteps):
            curr_image = obs_to_img(obs, variant)
            curr_qpos = obs_to_qpos(obs, variant)
            
            obs_dict = {'pixels': curr_image[np.newaxis, ..., np.newaxis]}
            if variant.add_states:
                obs_dict['state'] = curr_qpos[np.newaxis, ..., np.newaxis]
            
            if t % query_frequency == 0:
                # Request inference from main process
                # We send the raw obs and wait for action
                pipe.send(('infer', (obs_dict, obs)))
                actions_noise, all_actions = pipe.recv()
                
                traj['action_list'].append(actions_noise)
                traj['obs_list'].append(obs_dict)
            
            action_t = all_actions[t % query_frequency]
            
            if variant.env == 'libero':
                next_obs, reward, done, _ = env.step(action_t)
            else:
                next_obs, reward, terminated, truncated, _ = env.step(action_t)
                done = terminated or truncated
                
            traj['rewards'].append(reward)
            traj['image_list'].append(curr_image)
            traj['env_steps'] += 1
            
            obs = next_obs
            if done:
                break
        
        # Add final observation
        last_img = obs_to_img(obs, variant)
        last_q = obs_to_qpos(obs, variant)
        last_obs_dict = {'pixels': last_img[np.newaxis, ..., np.newaxis]}
        if variant.add_states:
            last_obs_dict['state'] = last_q[np.newaxis, ..., np.newaxis]
        traj['obs_list'].append(last_obs_dict)
        traj['image_list'].append(last_img)
        
        pipe.send(('done', traj))
    except Exception as e:
        print(f"Worker {rank} error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()
        pipe.close()

# ParallelEnv is no longer needed in the new architecture

def collect_trajs_parallel(variant, agent, n_envs, i, agent_dp, wait=0):
    """Asynchronous collection of multiple trajectories."""
    agent._rng, rng = jax.random.split(agent._rng)
    ctx = mp.get_context('spawn')
    
    pipes = []
    processes = []
    for rank in range(n_envs):
        parent_pipe, child_pipe = ctx.Pipe()
        # Ensure diverse seeds
        seed = variant.seed + 100 + i * n_envs + rank
        
        p = ctx.Process(target=traj_worker, args=(rank, variant, variant.task_id, seed, None, child_pipe))
        p.start()
        pipes.append(parent_pipe)
        processes.append(p)

    trajs = [None] * n_envs
    active_mask = np.ones(n_envs, dtype=bool)
    
    executor = ThreadPoolExecutor(max_workers=n_envs)
    
    with tqdm(total=n_envs, desc="Collecting trajs (async)") as pbar:
        while active_mask.any():
            requests = []
            for j, pipe in enumerate(pipes):
                if active_mask[j] and pipe.poll():
                    try:
                        cmd, data = pipe.recv()
                        if cmd == 'infer':
                            requests.append((j, data))
                        elif cmd == 'done':
                            trajs[j] = data
                            active_mask[j] = False
                            pbar.update(1)
                    except EOFError:
                        active_mask[j] = False
            
            if not requests:
                time.sleep(0.001)
                continue

            # Batch Inference Server logic
            indices, infer_data = zip(*requests)
            obs_dicts, raw_obs = zip(*infer_data)
            
            # 1. SAC Agent Sample Actions
            stacked_obs = jax.tree_util.tree_map(lambda *xs: np.stack(xs), *obs_dicts)
            actions_noise = agent.sample_actions(stacked_obs)
            actions_noise = np.reshape(actions_noise, (len(indices), *agent.action_chunk_shape))
            
            # 2. Diffusion Noise / Action Chunk Setup
            horizon = 10 if "pi05" in variant.openpi_config else 50
            noise = np.repeat(actions_noise[:, -1:, :], horizon - actions_noise.shape[1], axis=1)
            noise = jax.numpy.concatenate([actions_noise, noise], axis=1)

            # 3. OpenPI Policy Inference (Parallel Transforms + Sequential JIT)
            obs_pi_zeros = list(executor.map(lambda o: obs_to_pi_zero_input(o, variant), raw_obs))
            
            def safe_infer(k):
                with _INFER_LOCK:
                    return agent_dp.infer(obs_pi_zeros[k], noise=noise[k])["actions"]

            all_actions = np.stack(list(executor.map(safe_infer, range(len(indices)))))
            
            # 4. Dispatch back to workers
            for k, j in enumerate(indices):
                pipes[j].send((actions_noise[k], all_actions[k]))

    executor.shutdown()
    for p in processes:
        p.join()
    
    # Process results into the expected format
    final_results = []
    env_max_reward = variant.env_max_reward
    
    print("\nTrajectory Lengths:")
    for j, traj_data in enumerate(trajs):
        if traj_data is None: continue
        
        rewards = np.array(traj_data['rewards'])
        episode_return = np.sum(rewards[rewards != None])
        is_success = (traj_data['rewards'][-1] == env_max_reward) if len(traj_data['rewards']) > 0 else False
        
        query_steps = len(traj_data['action_list'])
        if is_success:
            final_rewards = np.concatenate([-np.ones(query_steps - 1), [0]])
            masks = np.concatenate([np.ones(query_steps - 1), [0]])
        else:
            final_rewards = -np.ones(query_steps)
            masks = np.ones(query_steps)

        traj_len = traj_data['env_steps']
        print(f"  Traj {j}: length={traj_len}, success={is_success}")

        final_results.append({
            'observations': traj_data['obs_list'],
            'actions': traj_data['action_list'],
            'rewards': final_rewards,
            'masks': masks,
            'is_success': is_success,
            'episode_return': episode_return,
            'images': traj_data['image_list'],
            'env_steps': traj_len,
        })
    return final_results

def perform_control_eval_parallel(agent, n_envs, i, variant, wandb_logger, agent_dp=None, initial_states=None, wait=0):
    """Asynchronous evaluation."""
    total_episodes = variant.eval_episodes
    all_success_rates = []
    all_episode_returns = []
    all_highest_rewards = []
    all_episode_lens = []
    
    ctx = mp.get_context('spawn')
    executor = ThreadPoolExecutor(max_workers=n_envs)

    for start_idx in range(0, total_episodes, n_envs):
        batch_size = min(n_envs, total_episodes - start_idx)
        
        pipes = []
        processes = []
        for rank in range(batch_size):
            parent_pipe, child_pipe = ctx.Pipe()
            seed = variant.seed + 200 + start_idx + rank
            init_state = initial_states[start_idx + rank] if initial_states is not None else None
            
            p = ctx.Process(target=traj_worker, args=(rank, variant, variant.task_id, seed, init_state, child_pipe))
            p.start()
            pipes.append(parent_pipe)
            processes.append(p)

        trajs_data = [None] * batch_size
        active_mask = np.ones(batch_size, dtype=bool)
        
        while active_mask.any():
            requests = []
            for j, pipe in enumerate(pipes):
                if active_mask[j] and pipe.poll():
                    try:
                        cmd, data = pipe.recv()
                        if cmd == 'infer':
                            requests.append((j, data))
                        elif cmd == 'done':
                            trajs_data[j] = data
                            active_mask[j] = False
                    except EOFError:
                        active_mask[j] = False
            
            if not requests:
                time.sleep(0.001)
                continue

            # Batch Inference
            indices, infer_data = zip(*requests)
            obs_dicts, raw_obs = zip(*infer_data)
            
            stacked_obs = jax.tree_util.tree_map(lambda *xs: np.stack(xs), *obs_dicts)
            
            if i == 0:
                horizon = 10 if "pi05" in variant.openpi_config else 50
                # Use a stable key for eval
                noise = np.random.normal(size=(len(indices), horizon, 32)).astype(np.float32)
                actions_noise = noise[:, :agent.action_chunk_shape[0], :]
            else:
                actions_noise = agent.sample_actions(stacked_obs)
                actions_noise = np.reshape(actions_noise, (len(indices), *agent.action_chunk_shape))
                horizon = 10 if "pi05" in variant.openpi_config else 50
                noise = np.repeat(actions_noise[:, -1:, :], horizon - actions_noise.shape[1], axis=1)
                noise = jax.numpy.concatenate([actions_noise, noise], axis=1)

            obs_pi_zeros = list(executor.map(lambda o: obs_to_pi_zero_input(o, variant), raw_obs))
            
            def safe_infer(k):
                with _INFER_LOCK:
                    return agent_dp.infer(obs_pi_zeros[k], noise=noise[k])["actions"]

            all_actions = np.stack(list(executor.map(safe_infer, range(len(indices)))))
            
            for k, j in enumerate(indices):
                pipes[j].send((actions_noise[k], all_actions[k]))

        for p in processes:
            p.join()

        # Process batch results
        env_max_reward = variant.env_max_reward
        for j, traj in enumerate(trajs_data):
            if traj is None: continue
            rew = np.array(traj['rewards'])
            all_episode_returns.append(np.sum(rew))
            all_highest_rewards.append(np.max(rew) if len(rew) > 0 else 0)
            all_success_rates.append(traj['rewards'][-1] == env_max_reward if len(traj['rewards']) > 0 else False)
            all_episode_lens.append(traj['env_steps'])
            
            # Log first few videos
            if (start_idx + j) < 2:
                # Use a subset of images for video to avoid wandb overhead
                images = traj['image_list']
                if len(images) > 0:
                    video = np.stack(images).transpose(0, 3, 1, 2)
                    wandb_logger.log({f'eval_video/{start_idx + j}': wandb.Video(video, fps=50)}, step=i)

    executor.shutdown()
    success_rate = np.mean(all_success_rates)
    avg_return = np.mean(all_episode_returns)
    avg_episode_len = np.mean(all_episode_lens)
    
    wandb_logger.log({'evaluation/avg_return': avg_return}, step=i)
    wandb_logger.log({'evaluation/success_rate': success_rate}, step=i)
    wandb_logger.log({'evaluation/avg_episode_len': avg_episode_len}, step=i)
    
    for r in range(env_max_reward + 1):
        rate = (np.array(all_highest_rewards) >= r).mean()
        wandb_logger.log({f'evaluation/Reward >= {r}': rate}, step=i)

    print(f"Eval results: Success Rate: {success_rate:.2f}, Avg Return: {avg_return:.2f}")
    return success_rate

def add_online_data_to_buffer(variant, traj, online_replay_buffer):
    discount_horizon = variant.query_freq
    actions = np.array(traj['actions'])
    episode_len = len(actions)
    rewards = np.array(traj['rewards'])
    masks = np.array(traj['masks'])

    for t in range(episode_len):
        obs = traj['observations'][t]
        next_obs = traj['observations'][t + 1]
        obs = {k: v[0] for k, v in obs.items()}
        next_obs = {k: v[0] for k, v in next_obs.items()}
        if not variant.add_states:
            obs.pop('state', None)
            next_obs.pop('state', None)
        
        insert_dict = dict(
            observations=obs,
            next_observations=next_obs,
            actions=actions[t],
            next_actions=actions[t + 1] if t < episode_len - 1 else actions[t],
            rewards=rewards[t],
            masks=masks[t],
            discount=variant.discount ** discount_horizon
        )
        online_replay_buffer.insert(insert_dict)
    online_replay_buffer.increment_traj_counter()

def trajwise_alternating_training_loop_parallel(variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger,
                                       perform_control_evals=True, shard_fn=None, agent_dp=None, init_states=None, wait=0, start_step=0):
    replay_buffer_iterator = replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        replay_buffer_iterator = map(shard_fn, replay_buffer_iterator)

    kl_buffer = deque(maxlen=1000)
    total_env_steps = 0
    i = start_step

    with tqdm(total=variant.max_steps, initial=start_step) as pbar:
        while i <= variant.max_steps:
            trajs = collect_trajs_parallel(variant, agent, n_envs=5, i=i, agent_dp=agent_dp, wait=wait)
            
            for traj in trajs:
                add_online_data_to_buffer(variant, traj, online_replay_buffer)
                total_env_steps += traj['env_steps']
                
            traj_id = online_replay_buffer._traj_counter
            current_traj = trajs[0] # For logging purposes

            print(f'Online buffer: {len(online_replay_buffer)} timesteps, {traj_id} trajs, {total_env_steps} total env steps')
            
            if variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = len(current_traj["rewards"]) * variant.multi_grad_step * len(trajs)

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    if i == 0:
                        if perform_control_evals:
                            perform_control_eval_parallel(agent, n_envs=min(20, variant.eval_episodes), i=i, variant=variant, wandb_logger=wandb_logger, agent_dp=agent_dp, initial_states=init_states, wait=wait)
                    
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
                        if min_diff < 1e-4 and closest_idx + 1 < len(SCHEDULE):
                            agent.beta = SCHEDULE[closest_idx + 1]

                    if i % variant.log_interval == 0 or (i % 20 == 1 and i < variant.log_interval):
                        update_info = {k: jax.device_get(v) for k, v in update_info.items()}
                        for k, v in update_info.items():
                            if v.ndim == 0:
                                wandb_logger.log({f'training/{k}': v}, step=i)
                        
                        if len(kl_buffer) > 10:
                            kl95 = float(np.percentile(kl_buffer, 95))
                            wandb_logger.log({'training/kl95': kl95}, step=i)
                            kl_buffer.clear()
                        
                        wandb_logger.log({
                            'replay_buffer_size': len(online_replay_buffer),
                            'episode_return (exploration)': current_traj['episode_return'],
                            'is_success (exploration)': int(current_traj['is_success']),
                            'training/beta': agent.beta,
                        }, i)

                    if i % variant.eval_interval == 0:
                        success_rate = 0.0
                        if perform_control_evals:
                            success_rate = perform_control_eval_parallel(agent, n_envs=min(20, variant.eval_episodes), i=i, variant=variant, wandb_logger=wandb_logger, agent_dp=agent_dp, initial_states=init_states, wait=wait)
                        
                        if variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                            agent.save_checkpoint(os.path.abspath(variant.outputdir), i, variant.checkpoint_interval)

                        if success_rate >= 1.0:
                            return

                        if i < 250000:
                            variant.eval_interval = 50000
                            variant.checkpoint_interval = 50000
                        else:
                            variant.eval_interval = 20000
                            variant.checkpoint_interval = 20000

    # Resources are cleaned up within the parallel functions
    pass
