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
                                       perform_control_evals=True, shard_fn=None, agent_dp=None, init_states=None, wait=0, start_step=0):
    replay_buffer_iterator = replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        replay_buffer_iterator = map(shard_fn, replay_buffer_iterator)

    kl_buffer = deque(maxlen=1000)
    total_env_steps = 0
    i = start_step
    wandb_logger.log({'num_online_samples': 0}, step=i)
    wandb_logger.log({'num_online_trajs': 0}, step=i)
    wandb_logger.log({'env_steps': 0}, step=i)
    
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
                num_gradsteps = len(traj["rewards"])*variant.multi_grad_step

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    # perform first visualization before updating
                    if i == 0:
                        print('performing evaluation for initial checkpoint')
                        if perform_control_evals:
                            print(f"init states: {init_states}")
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
                        wandb_logger.log({
                            'replay_buffer_size': len(online_replay_buffer),
                            'episode_return (exploration)': traj['episode_return'],
                            'is_success (exploration)': int(traj['is_success']),
                            'training/beta': agent.beta,
                        }, i)


                    if i % variant.eval_interval == 0:
                        wandb_logger.log({'num_online_samples': len(online_replay_buffer)}, step=i)
                        wandb_logger.log({'num_online_trajs': traj_id + 1}, step=i)
                        wandb_logger.log({'env_steps': total_env_steps}, step=i)
                        if perform_control_evals:
                            print(f"init states: {init_states}")
                            perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                    if variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                        agent.save_checkpoint(os.path.abspath(variant.outputdir), i, variant.checkpoint_interval)

            
def add_online_data_to_buffer(variant, traj, online_replay_buffer):

    discount_horizon = variant.query_freq
    actions = np.array(traj['actions']) # (T, chunk_size, action_dim )
    episode_len = len(actions)
    rewards = np.array(traj['rewards'])
    masks = np.array(traj['masks'])

    for t in range(episode_len):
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
            discount=variant.discount ** discount_horizon
        )
        online_replay_buffer.insert(insert_dict)
    online_replay_buffer.increment_traj_counter()

def collect_traj(variant, agent, env, i, agent_dp=None, wait=0):
    query_frequency = variant.query_freq
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward

    agent._rng, rng = jax.random.split(agent._rng)
    
    if 'libero' in variant.env:
        obs = env.reset()
    elif 'aloha' in variant.env:
        obs, _ = env.reset()
    
    image_list = [] # for visualization
    rewards = []
    action_list = []
    obs_list = []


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
            # we then use the noise to sample the action from diffusion model
            rng, key = jax.random.split(rng)
            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            if i == -1: # TODO: changed from 0 because policy should be near-normal to start
                # for initial round of data collection, we sample from standard gaussian noise
                noise = jax.random.normal(key, (1, *agent.action_chunk_shape))
                noise_repeat = jax.numpy.repeat(noise[:, -1:, :], 50 - noise.shape[1], axis=1)
                noise = jax.numpy.concatenate([noise, noise_repeat], axis=1)
                actions_noise = noise[0, :agent.action_chunk_shape[0], :]
            else:
                # sac agent predicts the noise for diffusion model
                actions_noise = agent.sample_actions(obs_dict)
                


                actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                noise = np.repeat(actions_noise[-1:, :], 50 - actions_noise.shape[0], axis=0)
                noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
            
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
    query_frequency = variant.query_freq
    print('query frequency', query_frequency)
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    episode_returns = []
    highest_rewards = []
    success_rates = []
    episode_lens = []

    print(f"eval: {variant.eval_episodes}")
    print(f"init_states: {initial_states}")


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
        
        for t in range(wait):
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)

        for t in tqdm(range(max_timesteps - wait)):
            curr_image = obs_to_img(obs, variant)

            if t % query_frequency == 0:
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

                rng, key = jax.random.split(rng)
                assert agent_dp is not None
                
                obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                
                
                if i == 0:
                    # for initial evaluation, we sample from standard gaussian noise to evaluate the base policy's performance
                    noise = jax.random.normal(rng, (1, 50, 32))
                else:
                    actions_noise = agent.sample_actions(obs_dict)
                    actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                    noise = np.repeat(actions_noise[-1:, :], 50 - actions_noise.shape[0], axis=0)
                    noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
                    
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
            video = np.stack(image_list).transpose(0, 3, 1, 2)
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

def make_multiple_value_reward_visulizations(agent, variant, i, replay_buffer, wandb_logger):
    trajs = replay_buffer.get_random_trajs(3)
    images = agent.make_value_reward_visulization(variant, trajs)
    wandb_logger.log({'reward_value_images': wandb.Image(images)}, step=i)
  
