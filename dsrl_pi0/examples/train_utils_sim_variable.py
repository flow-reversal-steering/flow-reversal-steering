from collections import deque
import os
from tqdm import tqdm
import numpy as np
import wandb
import jax
from openpi_client import image_tools
import math
import PIL

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

SCHEDULE = [0.005, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]


def exploration_outcome_window(variant) -> int:
    return max(1, int(variant.get("exploration_outcome_window", 50)))


def record_exploration_outcome(outcomes: deque, traj: dict) -> None:
    outcomes.append((int(traj["env_steps"]), bool(traj["is_success"])))


def exploration_outcome_moving_average_metrics(outcomes: deque) -> dict[str, float]:
    """Moving-average success rate and trajectory length over the last N rollouts."""
    if not outcomes:
        return {}
    lengths = [length for length, _ in outcomes]
    successes = [int(success) for _, success in outcomes]
    return {
        "exploration/moving_avg_success_rate": float(np.mean(successes)),
        "exploration/moving_avg_traj_length": float(np.mean(lengths)),
        "exploration/outcome_window_size": float(len(outcomes)),
    }


def _offline_mix_fraction(
    online_success_steps: int,
    offline_success_steps: int,
    *,
    initial_offline: float = 0.8,
    switch_threshold: float = 0.2,
    min_offline_frac: float = 0.0,
) -> float:
    """Fraction of each batch to draw from the offline (expert) buffer.

    Until online success transitions exceed ``switch_threshold`` of *all* success transitions
    (offline + online), keep a fixed ``initial_offline`` / (1 - initial_offline) offline/online mix
    (default 80/20). After that, match the success-transition mass: offline fraction is
    ``offline_success / (online_success + offline_success)`` (so online fraction is the complementary
    ``online_success / all_success``).
    """
    on = float(online_success_steps)
    off = float(offline_success_steps)
    all_s = on + off
    if all_s <= 0:
        return float(initial_offline)
    frac_online_of_success = on / all_s
    if frac_online_of_success <= switch_threshold:
        return float(initial_offline)
    p_off = off / all_s
    if min_offline_frac > 0:
        p_off = max(min_offline_frac, p_off)
    return float(np.clip(p_off, 0.0, 1.0))


def _split_batch_for_devices(batch_size: int, p_offline: float, num_devices: int) -> tuple[int, int]:
    """Integer split of batch_size into (n_offline, n_online), each a multiple of num_devices."""
    num_devices = max(1, num_devices)
    p_offline = float(np.clip(p_offline, 0.0, 1.0))
    n_off = int(round(batch_size * p_offline))
    n_off = (n_off // num_devices) * num_devices
    n_off = int(np.clip(n_off, 0, batch_size))
    n_on = batch_size - n_off
    n_on = (n_on // num_devices) * num_devices
    n_off = batch_size - n_on
    return n_off, n_on


def get_beta_at_step(start_beta, step, drop_every):
    """
    Calculates the beta value at a given step based on the schedule.
    """
    if drop_every <= 0:
        return start_beta
        
    # How many drops have happened?
    # The first drop happens at step 1000 (if drop_every > 0 and i % drop_every == 1000)
    # Wait, the logic in the loop is:
    # if variant.drop_every > 0 and i > 0 and i % variant.drop_every == 1000:
    #     drop beta
    
    # So drops happen at 1000, 1000 + drop_every, 1000 + 2*drop_every, ...
    
    if step < 1000:
        return start_beta
        
    num_drops = 1 + (step - 1000) // drop_every
    
    # Find start index in SCHEDULE
    start_idx = -1
    min_diff = 1e9
    for idx, b in enumerate(SCHEDULE):
        diff = abs(b - start_beta)
        if diff < min_diff:
            min_diff = diff
            start_idx = idx
            
    if min_diff > 1e-4:
        # Start beta not in schedule, assume it's the first one or handle gracefully?
        # For now, return start_beta if not found, but maybe we should assume it's the first one if it's 0.005
        # Actually, if start_beta is 0.005, it matches SCHEDULE[0].
        return start_beta

    current_idx = start_idx + num_drops
    if current_idx >= len(SCHEDULE):
        return SCHEDULE[-1]
    
    return SCHEDULE[current_idx]

def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def obs_to_img(obs, variant):
    '''
    Convert raw observation to resized image for DSRL actor/critic
    '''
    if variant.env == 'libero':
        curr_image = obs["agentview_image"][::-1, ::-1]
    elif variant.env == 'aloha_cube':
        curr_image = obs["pixels"]["top"]
    else:
        raise NotImplementedError()
    if variant.resize_image > 0: 
        curr_image = np.array(PIL.Image.fromarray(curr_image).resize((variant.resize_image, variant.resize_image)))
    return curr_image


def obs_to_vlm_rgb(obs, variant):
    """
    RGB uint8 image for VLM queries: **same spatial preprocessing as Pi0** (resize_with_pad 224×224),
    not ``obs_to_img`` (which may downsample to ``resize_image`` e.g. 84 for the SAC encoder).

    Uses the main third-person camera only (agentview / cam_high).
    """
    if variant.env == "libero":
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    if variant.env == "aloha_cube":
        img = np.ascontiguousarray(obs["pixels"]["top"])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    raise NotImplementedError(variant.env)


def obs_to_pi_zero_input(obs, variant):
    if variant.env == 'libero':
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, 224, 224)
        )
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, 224, 224)
        )
        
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
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, 224, 224)
        )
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

def trajwise_alternating_training_loop(variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger,
                                       perform_control_evals=True, shard_fn=None, agent_dp=None, init_states=None, wait=0, start_step=0, expert_replay_buffer=None):
    mix_state = None
    if expert_replay_buffer is not None:
        # Offline buffer is successful-demo data; online buffer accumulates rollouts (see _offline_mix_fraction).
        mix_state = {
            "online_success_steps": 0,
            "offline_success_steps": max(1, len(expert_replay_buffer)),
        }
        mix_initial = float(variant.get("mix_initial_offline_frac", 0.8))
        mix_switch_thr = float(variant.get("mix_success_switch_threshold", 0.2))
        mix_min_off = float(variant.get("mix_min_offline_frac", 0.0))
        num_devices = max(1, len(jax.local_devices()))

        def combined_iterator():
            while True:
                p_off = _offline_mix_fraction(
                    mix_state["online_success_steps"],
                    mix_state["offline_success_steps"],
                    initial_offline=mix_initial,
                    switch_threshold=mix_switch_thr,
                    min_offline_frac=mix_min_off,
                )
                n_expert, n_on = _split_batch_for_devices(variant.batch_size, p_off, num_devices)
                bs = variant.batch_size
                if n_expert <= 0:
                    batch = replay_buffer.sample(bs)
                elif n_on <= 0:
                    batch = expert_replay_buffer.sample(bs)
                else:
                    batch_expert = expert_replay_buffer.sample(n_expert)
                    batch_on = replay_buffer.sample(n_on)
                    batch = jax.tree_util.tree_map(
                        lambda x, y: np.concatenate([x, y], axis=0),
                        batch_expert,
                        batch_on,
                    )
                yield batch

        replay_buffer_iterator = combined_iterator()
    else:
        replay_buffer_iterator = replay_buffer.get_iterator(variant.batch_size)
        
    if shard_fn is not None:
        replay_buffer_iterator = map(shard_fn, replay_buffer_iterator)

    kl_buffer = deque(maxlen=1000)
    exploration_outcomes: deque[tuple[int, bool]] = deque(
        maxlen=exploration_outcome_window(variant)
    )
    total_env_steps = 0
    i = start_step
    wandb_logger.log({'num_online_samples': 0}, step=i)
    wandb_logger.log({'num_online_trajs': 0}, step=i)
    wandb_logger.log({'env_steps': 0}, step=i)
    
    with tqdm(total=variant.max_steps, initial=start_step) as pbar:
        while i <= variant.max_steps:
            traj = collect_traj(variant, agent, env, i, agent_dp, wait=wait)
            traj_id = online_replay_buffer._traj_counter
            online_succ_delta = add_online_data_to_buffer(variant, traj, online_replay_buffer)
            if mix_state is not None:
                mix_state["online_success_steps"] += online_succ_delta
            total_env_steps += traj['env_steps']
            record_exploration_outcome(exploration_outcomes, traj)
            print('online buffer timesteps length:', len(online_replay_buffer))
            print('online buffer num traj:', traj_id + 1)
            print('total env steps:', total_env_steps)
            
            if variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = len(traj["rewards"])*variant.multi_grad_step

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    # perform first visualization before updating
                    if i == 0:
                        print('performing evaluation for initial checkpoint')
                        if perform_control_evals:
                            print(f"init states: {len(init_states)} states")
                            perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                    # online perform update once we have some amount of online trajs
                    batch = next(replay_buffer_iterator)
                    update_info = agent.update(batch)
                    kl_value = jax.device_get(update_info["kl"])  # or update_info['training/kl'] depending on name
                    kl_buffer.append(float(kl_value))

                    pbar.update()
                    i += 1

                    if variant.drop_every > 0 and i > 0 and i % variant.drop_every == 1000:
                        current_beta = agent.beta
                        # find closest beta in schedule
                        closest_idx = -1
                        min_diff = 1e9
                        for idx, b in enumerate(SCHEDULE):
                            diff = abs(b - current_beta)
                            if diff < min_diff:
                                min_diff = diff
                                closest_idx = idx
                        
                        if min_diff < 1e-4: # Found it
                            if closest_idx + 1 < len(SCHEDULE):
                                new_beta = SCHEDULE[closest_idx + 1]
                                agent.beta = new_beta
                                print(f"Step {i}: Dropping beta from {current_beta} to {new_beta}")
                        
                    # log more granular at start
                    if i % variant.log_interval == 0 or (i % 20 == 1 and i < variant.log_interval):
                        update_info = {k: jax.device_get(v) for k, v in update_info.items()}
                        for k, v in update_info.items():
                            if v.ndim == 0:
                                wandb_logger.log({f'training/{k}': v}, step=i)
                            elif v.ndim <= 2:
                                wandb_logger.log_histogram(f'training/{k}', v, i)
                        # wandb_logger.log({'replay_buffer_size': len(online_replay_buffer)}, i)
                        if len(kl_buffer) > 10:
                            kl95 = float(np.percentile(kl_buffer, 95))  # compute p99
                            wandb_logger.log({'training/kl95': kl95}, step=i)
                            kl_buffer.clear()
                        log_payload = {
                            'replay_buffer_size': len(online_replay_buffer),
                            'episode_return (exploration)': traj['episode_return'],
                            'is_success (exploration)': int(traj['is_success']),
                            'training/beta': agent.beta,
                            **exploration_outcome_moving_average_metrics(exploration_outcomes),
                        }
                        if mix_state is not None:
                            on_s = mix_state["online_success_steps"]
                            off_s = mix_state["offline_success_steps"]
                            all_s = on_s + off_s
                            p_off = _offline_mix_fraction(
                                on_s,
                                off_s,
                                initial_offline=float(variant.get("mix_initial_offline_frac", 0.8)),
                                switch_threshold=float(variant.get("mix_success_switch_threshold", 0.2)),
                                min_offline_frac=float(variant.get("mix_min_offline_frac", 0.0)),
                            )
                            log_payload["training/mix_offline_frac"] = p_off
                            log_payload["training/mix_online_frac"] = 1.0 - p_off
                            log_payload["training/mix_online_frac_of_success"] = (
                                float(on_s) / float(all_s) if all_s > 0 else 0.0
                            )
                            log_payload["training/mix_proportional_phase"] = int(
                                (float(on_s) / float(all_s) if all_s > 0 else 0.0)
                                > float(variant.get("mix_success_switch_threshold", 0.2))
                            )
                            log_payload["training/online_success_steps"] = on_s
                            log_payload["training/offline_success_steps"] = off_s
                        wandb_logger.log(log_payload, step=i)


                    if i > 0 and i % variant.eval_interval == 0:
                        wandb_logger.log({'num_online_samples': len(online_replay_buffer)}, step=i)
                        wandb_logger.log({'num_online_trajs': traj_id + 1}, step=i)
                        wandb_logger.log({'env_steps': total_env_steps}, step=i)
                        success_rate = 0.0
                        if perform_control_evals:
                            print(f"init states: {init_states}")
                            success_rate = perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)
                        
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                        # Update checkpoint saving to include success rate labeling
                        if variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                            save_dir = os.path.abspath(variant.outputdir)
                            agent.save_checkpoint(save_dir, i, variant.checkpoint_interval)
                            # Create a label file for the success rate
                            # Flax checkpoints are saved as checkpoint_<step>
                            cp_dir = os.path.join(save_dir, f"checkpoint_{i}")
                            if os.path.exists(cp_dir):
                                with open(os.path.join(cp_dir, f"success_rate_{success_rate:.2f}.txt"), "w") as f:
                                    f.write(str(success_rate))

                        # Early stopping
                        if success_rate >= 1.0:
                            print(f"Goal reached: success rate is {success_rate}. Stopping training at step {i}.")
                            return

                        # Optional: tighten eval/checkpoint cadence after 250k steps.
                        if variant.get("use_eval_interval_schedule", 0):
                            if i < 250000:
                                variant.eval_interval = 50000
                                variant.checkpoint_interval = 50000
                            else:
                                variant.eval_interval = 20000
                                variant.checkpoint_interval = 20000

            
def add_online_data_to_buffer(variant, traj, online_replay_buffer, skip_env_steps_for_insert: int = 0):
    """Insert trajectory transitions into the online replay buffer.

    skip_env_steps_for_insert: if > 0, skip inserts for query index qt when
    ``qt * query_freq < skip_env_steps_for_insert`` (env step at the start of that chunk).
    """
    query_freq = max(1, variant.get("query_freq", 1))
    discount_horizon = query_freq
    actions = np.array(traj['actions']) # (T, chunk_size, action_dim )
    episode_len = len(actions)
    rewards = np.array(traj['rewards'])
    masks = np.array(traj['masks'])

    n_inserted = 0
    for t in range(episode_len):
        env_step_at_query = t * query_freq
        if skip_env_steps_for_insert > 0 and env_step_at_query < skip_env_steps_for_insert:
            continue
        obs = traj['observations'][t]
        next_obs = traj['observations'][t + 1]
        # remove batch dimension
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
            discount=variant.discount ** discount_horizon,
        )
        online_replay_buffer.insert(insert_dict)
        n_inserted += 1
    online_replay_buffer.increment_traj_counter()
    return n_inserted if traj["is_success"] else 0

def collect_traj(variant, agent, env, i, agent_dp=None, wait=0, initial_state=None):
    query_frequency = max(1, variant.get("query_freq", 1))
    residual_query_freq = max(1, variant.get("residual_query_freq", 1))
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward

    agent._rng, rng = jax.random.split(agent._rng)
    
    if 'libero' in variant.env:
        obs = env.reset()
    elif 'aloha' in variant.env:
        obs, _ = env.reset()

    if initial_state is not None:
        env.set_init_state(initial_state)
    
    image_list = [] # for visualization
    rewards = []
    action_list = []
    obs_list = []
    last_noise = None
    last_actions_noise = None


    for t in range(wait):
        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)

    if variant.probe:
        # Ensure n_probe_steps is a multiple of query_frequency, use PLD formulation
        max_chunks = (variant.max_timesteps * variant.probe_fraction) // query_frequency
        n_chunks = np.random.randint(0, max_chunks + 1)
        n_probe_steps = n_chunks * query_frequency
        
        if n_probe_steps > 0:
            print(f"Probing for {n_probe_steps} steps")
            for t in range(n_probe_steps):
                if t % query_frequency == 0:
                    # Logic similar to query_frequency check but we just want to step pi0
                    # We need to process obs to get action
                    obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                    
                    # Sample noise (using standard gaussian as in initial eval or just 0?)
                    # In collect_traj loop:
                    # if i == -1: sample standard gaussian
                    # else: sample from agent
                    # Here we are just positioning the robot, maybe standard gaussian is fine or 0 noise?
                    # The user said "run pi0". Usually means the policy.
                    # If we want "expert" behavior to get to a state, maybe low noise?
                    # Let's use standard logic: if we are in early training (i=-1), random noise?
                    # But probing is for DSRL data gathering.
                    # Let's assume we use the same noise logic as the main loop would use for "inference" 
                    # OR just use 0 noise for deterministic path?
                    # User didn't specify. I'll use 0 noise for stability or random if needed.
                    # Actually, `agent_dp.infer` takes noise.
                    # Let's use a fresh random key for noise.
                    # rng, key = jax.random.split(rng)
                    # noise = jax.random.normal(key, (1, 50, 32)) # Standard noise
                    
                    actions = agent_dp.infer(obs_pi_zero)["actions"]
                
                action_t = actions[t % query_frequency]
                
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
            
            # Record state
            sim_state = env.get_sim_state()
            # Reset and set state
            if 'libero' in variant.env:
                _ = env.reset()
            elif 'aloha' in variant.env:
                _, _ = env.reset()
                
            env.set_init_state(sim_state)
            # We reuse 'obs' from the last step of probing, which corresponds to 'sim_state'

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

            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            if get_new_noise:
                rng, key = jax.random.split(rng)
                if i == -1: # TODO: changed from 0 because policy should be near-normal to start
                    horizon = 10 if "pi05" in variant.openpi_config else 50
                    noise = jax.random.normal(key, (1, *agent.action_chunk_shape))
                    noise_repeat = jax.numpy.repeat(noise[:, -1:, :], horizon - noise.shape[1], axis=1)
                    noise = jax.numpy.concatenate([noise, noise_repeat], axis=1)
                    actions_noise = noise[0, :agent.action_chunk_shape[0], :]
                else:
                    actions_noise = agent.sample_actions(obs_dict)
                    horizon = 10 if "pi05" in variant.openpi_config else 50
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
     
        action_t = actions[t % query_frequency]
        if 'libero' in variant.env:
            obs, reward, done, _ = env.step(action_t)
        elif 'aloha' in variant.env:
            obs, reward, terminated, truncated, _ = env.step(action_t)
            done = terminated or truncated
            
        rewards.append(reward)
        image_list.append(curr_image)
        if done:
            break

    # add last observation
    curr_image = obs_to_img(obs, variant)
    qpos = obs_to_qpos(obs, variant)
    obs_dict = {
        'pixels': curr_image[np.newaxis, ..., np.newaxis],
        'state': qpos[np.newaxis, ..., np.newaxis],
    }
    obs_list.append(obs_dict)
    image_list.append(curr_image)
    
    # per episode
    rewards = np.array(rewards)
    episode_return = np.sum(rewards[rewards!=None])
    is_success = (reward == env_max_reward)
    print(f'Rollout Done: {episode_return=}, Success: {is_success}')
    


    '''
    We use sparse -1/0 reward to train the SAC agent.
    '''
    if is_success:
        query_steps = len(action_list)
        rewards = np.concatenate([-np.ones(query_steps - 1), [0]])
        masks = np.concatenate([np.ones(query_steps - 1), [0]])
    else:
        query_steps = len(action_list)
        rewards = -np.ones(query_steps)
        masks = np.ones(query_steps)

    return {
        'observations': obs_list,
        'actions': action_list,
        'rewards': rewards,
        'masks': masks,
        'is_success': is_success,
        'episode_return': episode_return,
        'images': image_list,
        'env_steps': t + 1,
    }

def perform_control_eval(agent, env, i, variant, wandb_logger, agent_dp=None, initial_states=None, wait=0):
    query_frequency = max(1, variant.get("query_freq", 1))
    residual_query_freq = max(1, variant.get("residual_query_freq", 1))
    print('query frequency', query_frequency, 'residual_query_freq', residual_query_freq)
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    episode_returns = []
    highest_rewards = []
    success_rates = []
    episode_lens = []

    print(f"eval: {variant.eval_episodes}")
    print(f"init_states: {len(initial_states)} states")


    rng = jax.random.PRNGKey(variant.seed+456)

    for rollout_id in range(variant.eval_episodes):
        if 'libero' in variant.env:
            obs = env.reset()
        elif 'aloha' in variant.env:
            obs, _ = env.reset()

        if initial_states is not None:
            env.set_init_state(initial_states[rollout_id]) # TODO: will break if we have more than 50 rollouts
            
        image_list = [] # for visualization
        rewards = []
        
        vis_image_list = [] # for high-res visualization
        last_noise = None
        last_actions_noise = None
        for t in range(wait):
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)

        for t in tqdm(range(max_timesteps - wait)):
            if rollout_id < 2:
                if variant.env == 'libero':
                    vis_img = obs["agentview_image"][::-1, ::-1]
                elif variant.env == 'aloha_cube':
                    vis_img = obs["pixels"]["top"]
                else:
                    vis_img = None
                
                if vis_img is not None:
                    vis_img = np.array(PIL.Image.fromarray(vis_img).resize((192, 192)))
                    vis_image_list.append(vis_img)

            curr_image = obs_to_img(obs, variant)

            if t % query_frequency == 0:
                base_query_idx = t // query_frequency
                get_new_noise = (base_query_idx % residual_query_freq == 0)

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

                assert agent_dp is not None
                obs_pi_zero = obs_to_pi_zero_input(obs, variant)

                if get_new_noise:
                    rng, key = jax.random.split(rng)
                    if i == 0:
                        horizon = 10 if "pi05" in variant.openpi_config else 50
                        noise = jax.random.normal(key, (1, horizon, 32))
                        last_noise = noise
                        last_actions_noise = None  # not stored for replay in eval
                    else:
                        actions_noise = agent.sample_actions(obs_dict)
                        actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                        horizon = 10 if "pi05" in variant.openpi_config else 50
                        noise = np.repeat(actions_noise[-1:, :], horizon - actions_noise.shape[0], axis=0)
                        noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
                        last_noise = noise
                        last_actions_noise = actions_noise
                else:
                    noise = last_noise

                actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
              
            action_t = actions[t % query_frequency]
            
            if 'libero' in variant.env:
                obs, reward, done, _ = env.step(action_t)
            elif 'aloha' in variant.env:
                obs, reward, terminated, truncated, _ = env.step(action_t)
                done = terminated or truncated
                
            rewards.append(reward)
            image_list.append(curr_image)
            if done:
                break

        # per episode
        episode_lens.append(t + 1)
        rewards = np.array(rewards)
        episode_return = np.sum(rewards)
        episode_returns.append(episode_return)
        episode_highest_reward = np.max(rewards)
        highest_rewards.append(episode_highest_reward)
        is_success = (reward == env_max_reward)
        success_rates.append(is_success)
                
        print(f'Rollout {rollout_id} : {episode_return=}, Success: {is_success}')
        if rollout_id < 2:
            video = np.stack(vis_image_list).transpose(0, 3, 1, 2)
            wandb_logger.log({f'eval_video/{rollout_id}': wandb.Video(video, fps=50)}, step=i)


    success_rate = np.mean(np.array(success_rates))
    avg_return = np.mean(episode_returns)
    avg_episode_len = np.mean(episode_lens)
    summary_str = f'\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n'
    wandb_logger.log({'evaluation/avg_return': avg_return}, step=i)
    wandb_logger.log({'evaluation/success_rate': success_rate}, step=i)
    wandb_logger.log({'evaluation/avg_episode_len': avg_episode_len}, step=i)
    for r in range(env_max_reward+1):
        more_or_equal_r = (np.array(highest_rewards) >= r).sum()
        more_or_equal_r_rate = more_or_equal_r / variant.eval_episodes
        wandb_logger.log({f'evaluation/Reward >= {r}': more_or_equal_r_rate}, step=i)
        summary_str += f'Reward >= {r}: {more_or_equal_r}/{variant.eval_episodes} = {more_or_equal_r_rate*100}%\n'

    print(summary_str)
    return success_rate

def make_multiple_value_reward_visulizations(agent, variant, i, replay_buffer, wandb_logger):
    trajs = replay_buffer.get_random_trajs(3)
    images = agent.make_value_reward_visulization(variant, trajs)
    wandb_logger.log({'reward_value_images': wandb.Image(images)}, step=i)
  
