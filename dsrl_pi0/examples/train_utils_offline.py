import os
import numpy as np
import jax
from tqdm import tqdm
from examples.train_utils_sim_variable import obs_to_img, obs_to_qpos
import PIL

def load_offline_successes(task_id: int, n_successes: int, offline_data_dir: str = "gathered_dsrl_trajectories"):
    """
    Load the first n_successes from the .npz file for a specific task.
    """
    path = os.path.join(offline_data_dir, f"task_{task_id}.npz")
    if not os.path.exists(path):
        print(f"Warning: Offline data not found at {path}")
        return []
    
    data = np.load(path, allow_pickle=True)
    successes = data['success']
    success_indices = np.where(successes == True)[0]
    
    n = min(len(success_indices), n_successes)
    print(f"Loading {n}/{n_successes} successful trajectories from {path}")
    
    target_indices = success_indices[:n]
    
    trajectories = []
    for idx in target_indices:
        # Format from examples/libero/main.py
        traj = {
            'third_imgs': data['third_imgs'][idx],
            'proprioception': data['proprioception'][idx],
            'actions': data['actions'][idx],
        }
        trajectories.append(traj)
        
    return trajectories

def populate_buffer_with_offline_data(variant, trajectories, replay_buffer):
    """
    Convert trajectories to transitions and insert into replay_buffer.
    """
    query_freq = max(1, variant.get("query_freq", 1))
    
    for traj in tqdm(trajectories, desc="Populating buffer"):
        third_imgs = traj['third_imgs']
        proprio = traj['proprioception']
        actions = traj['actions']
        
        episode_len = len(third_imgs)
        
        # In DSRL, we often query every query_freq steps.
        # But for offline data, we might just insert every step if it's high quality.
        # Algorithm 1 says "Initialize buffer B <- D_off". 
        # Usually transitions are (s, a, r, s').
        
        for t in range(episode_len - 1):
            # Preprocess observations to match what the agent expects (e.g. 64x64 or 84x84)
            obs_img = third_imgs[t]
            next_obs_img = third_imgs[t+1]
            
            # Resize if needed
            if variant.resize_image > 0:
                obs_img = np.array(PIL.Image.fromarray(obs_img).resize((variant.resize_image, variant.resize_image)))
                next_obs_img = np.array(PIL.Image.fromarray(next_obs_img).resize((variant.resize_image, variant.resize_image)))
            
            obs = {
                'pixels': obs_img[np.newaxis, ..., np.newaxis],
                'state': proprio[t][np.newaxis, ..., np.newaxis]
            }
            next_obs = {
                'pixels': next_obs_img[np.newaxis, ..., np.newaxis],
                'state': proprio[t+1][np.newaxis, ..., np.newaxis]
            }
            
            # Action is the environment action
            action = actions[t]
            
            # Reward: use the same logic as online loop (sparse -1/0)
            # Or just use the fact it's a success to give 0 at end
            is_last = (t == episode_len - 2)
            reward = 0.0 if is_last else -1.0
            mask = 0.0 if is_last else 1.0
            
            insert_dict = dict(
                observations=obs,
                next_observations=next_obs,
                actions=action,
                rewards=reward,
                masks=mask,
                discount=variant.discount
            )
            replay_buffer.insert(insert_dict)
        replay_buffer.increment_traj_counter()
    
    print(f"Buffer populated. Size: {len(replay_buffer)}")
