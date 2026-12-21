"""Data loader for noise inversion - loads HuggingFace datasets for Pi0."""
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import dataclasses
from typing import Literal, Union, Dict
import PIL.Image


def resize_image(img, size=64):
    """Resize image to target size."""
    return np.array(PIL.Image.fromarray(img).resize((size, size)))


class NoiseInversionDataLoader:
    """Wrapper for data loader that returns observation and actions.
    
    Returns two observation formats:
    - 'observation': Pi0 Observation object for flow matching loss
    - 'noise_obs': Dict with {'pixels': (B, H, W, C, 1), 'state': (B, dim, 1)} for noise policy
    """
    
    def __init__(self, loader, data_config, resize_image_size=64):
        self._loader = loader
        self._data_config = data_config
        self._resize_image_size = resize_image_size

    def data_config(self):
        return self._data_config

    def __iter__(self):
        for batch in self._loader:
            # Pi0 Observation format
            pi0_obs = _model.Observation.from_dict(batch)
            
            # Extract images for noise policy (needs resized 64x64 format)
            # OpenPI uses batch["image"]["base_0_rgb"] etc. format
            
            # Get first image for noise policy (use base camera)
            img = None
            if 'image' in batch and isinstance(batch['image'], dict):
                # OpenPI format: {'base_0_rgb': (B, H, W, C), 'left_wrist_0_rgb': ...}
                for cam_key in ['base_0_rgb', 'agentview', 'cam_high']:
                    if cam_key in batch['image']:
                        img = batch['image'][cam_key]  # (B, H, W, C)
                        break
                if img is None:
                    # Use first available camera
                    first_cam = list(batch['image'].keys())[0]
                    img = batch['image'][first_cam]
            elif 'images' in batch and isinstance(batch['images'], dict):
                # Alternative format: {'cam_key': (B, C, H, W)} 
                first_cam = list(batch['images'].keys())[0]
                img = batch['images'][first_cam]  # (B, C, H, W)
                if img.shape[1] == 3:  # (B, C, H, W) format
                    img = np.transpose(img, (0, 2, 3, 1))  # (B, H, W, C)
            elif 'observation.images.image' in batch:
                img = batch['observation.images.image']  # (B, H, W, C) or (B, C, H, W)
                if img.shape[-1] != 3 and img.shape[1] == 3:
                    img = np.transpose(img, (0, 2, 3, 1))
            elif 'observation/image' in batch:
                img = batch['observation/image']
                if img.shape[-1] != 3 and img.shape[1] == 3:
                    img = np.transpose(img, (0, 2, 3, 1))
            
            if img is None:
                raise KeyError(f"Could not find image key. Available: {list(batch.keys())}")
            
            # Convert to numpy if needed
            if hasattr(img, 'numpy'):
                img = img.numpy()
            elif isinstance(img, jnp.ndarray):
                img = np.array(img)
            
            # Normalize to uint8 for resize if needed
            if img.dtype == np.float32 or img.dtype == np.float64:
                # Expect [-1, 1] or [0, 1]
                if img.min() < 0:
                    img = ((img + 1) / 2 * 255).astype(np.uint8)
                else:
                    img = (img * 255).astype(np.uint8)
            
            # Resize to noise policy size (64x64)
            batch_size = img.shape[0]
            resized_imgs = []
            for i in range(batch_size):
                resized = resize_image(img[i], self._resize_image_size)
                resized_imgs.append(resized)
            resized_imgs = np.stack(resized_imgs)  # (B, 64, 64, 3)
            
            # Build noise_obs dict: {'pixels': (B, H, W, C, 1), 'state': (B, dim, 1)}
            noise_obs = {
                'pixels': resized_imgs[..., np.newaxis],  # (B, 64, 64, 3, 1)
            }
            
            # Add state if available
            if 'state' in batch:
                state = batch['state']  # (B, dim)
                if hasattr(state, 'numpy'):
                    state = state.numpy()
                noise_obs['state'] = state[..., np.newaxis]  # (B, dim, 1)
            
            out = {
                "observation": pi0_obs,  # For Pi0 flow matching loss
                "noise_obs": noise_obs,   # For noise policy network
                "actions": batch["actions"],
            }
            yield out


def create_data_loader(
    config: _config.TrainConfig,
    shuffle: bool = True,
    num_workers: int = 0,
    split: Literal["train", "val", "all"] = "train",
    split_train: str = "train",
    split_val: str = "val",
):
    """
    Create data loader for lerobot dataset using metadata splits.
    
    Args:
        config: OpenPI TrainConfig
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        split: Which split to return ("train", "val", or "all")
        split_train: Name of the training split in dataset metadata
        split_val: Name of the validation split in dataset metadata
    
    Returns:
        NoiseInversionDataLoader or dict of loaders
    """
    model_config = config.model
    data_config = config.data.create(config.assets_dirs, model_config)

    # Use LeRobotDatasetMetadata to get splits
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create data loader.")

    # Load temporary dataset to access metadata
    temp_dataset = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    splits_info = temp_dataset.info.get("splits", {})
    
    def parse_split(split_str):
        """Parse split string like '0:100' into range."""
        if ":" in split_str:
            start, end = map(int, split_str.split(":"))
            return range(start, end)
        else:
            raise ValueError(f"Unknown split format: {split_str}")

    # Load full dataset for episode-to-frame mapping
    dataset = lerobot_dataset.LeRobotDataset(repo_id)
    episode_data_index = dataset.episode_data_index
    
    def get_indices_for_split(split_name):
        """Get frame indices for a given split."""
        if split_name not in splits_info:
            # Fallback if standard LeRobotDataset default
            if split_name == "train" and len(splits_info) == 0:
                return range(dataset.num_frames)  # All frames
            return []
              
        ep_range = parse_split(splits_info[split_name])
        frame_indices = []
        for ep_idx in ep_range:
            start_idx = episode_data_index["from"][ep_idx].item()
            end_idx = episode_data_index["to"][ep_idx].item()
            frame_indices.extend(range(start_idx, end_idx))
        return frame_indices

    if split == "all":
        train_indices = get_indices_for_split(split_train)
        val_indices = get_indices_for_split(split_val)
    elif split == "train":
        train_indices = get_indices_for_split(split_train)
    elif split == "val":
        val_indices = get_indices_for_split(split_val)

    def create_loader(indices, shuffle_loader):
        """Create a single data loader."""
        # 1. Base dataset
        ds = _data_loader.create_torch_dataset(
            data_config=data_config,
            action_horizon=model_config.action_horizon,
            model_config=model_config,
            indices=indices,
        )
        
        # 2. Use standard transform_dataset (handles normalization etc.)
        ds = _data_loader.transform_dataset(ds, data_config)
        
        # 3. Create DataLoader
        loader = _data_loader.TorchDataLoader(
            ds,
            local_batch_size=config.batch_size,
            shuffle=shuffle_loader,
            num_workers=num_workers,
        )
        
        return NoiseInversionDataLoader(loader, data_config)

    if split == "all":
        return {
            "train": create_loader(train_indices, shuffle),
            "val": create_loader(val_indices, False),
        }
    elif split == "train":
        return create_loader(train_indices, shuffle)
    elif split == "val":
        return create_loader(val_indices, False)
    else:
        raise ValueError(f"Invalid split: {split}")
