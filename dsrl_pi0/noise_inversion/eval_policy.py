"""Policy wrapper for Noise Inversion evaluation."""
import numpy as np
import PIL.Image
import jax
import jax.numpy as jnp
from typing import Dict, Any

from openpi.policies import policy as _policy
from openpi.models import model as _model

class NoiseInversionPolicy(_policy.Policy):
    def __init__(
        self, 
        base_policy: _policy.Policy, 
        noise_policy_state: Any, 
        variant: str = 'libero'
    ):
        """
        Initialize the Noise Inversion Policy.
        
        Args:
            base_policy: The frozen Pi0 policy.
            noise_policy_state: The trained NoisePolicyTrainState.
            variant: The environment variant (e.g., 'libero').
        """
        self._base_policy = base_policy
        self._noise_policy_state = noise_policy_state
        self._variant = variant
        
        # Hardcoded action horizon for Pi0 (Libero/Aloha)
        self._action_horizon = 50 

    @property
    def metadata(self) -> dict:
        return self._base_policy.metadata

    def _resize_img(self, img, size=64):
        """Resize image to 64x64 for the noise policy."""
        return np.array(PIL.Image.fromarray(img).resize((size, size)))

    def infer(self, obs: dict, **kwargs) -> dict:
        """
        Inference step: 
        1. Preprocess observation for the noise policy.
        2. Sample noise from the noise policy.
        3. Inject noise into Pi0's inference.
        """
        # 1. Prepare noise_obs dict for the noise policy
        # The websocket server sends "observation/image" (224x224 usually)
        # and "observation/state".
        
        curr_image = obs.get("observation/image")
        if curr_image is None:
            # Try camera specific keys if "observation/image" is missing
            # (Matches OpenPI's standard camera keys)
            for cam in ["base_0_rgb", "agentview", "cam_high"]:
                if f"observation/image/{cam}" in obs:
                    curr_image = obs[f"observation/image/{cam}"]
                    break
        
        if curr_image is not None:
            curr_image = self._resize_img(curr_image, 64)
        else:
            # Fallback for testing/dummy envs
            curr_image = np.zeros((64, 64, 3), dtype=np.uint8)

        state = obs.get("observation/state")
        
        # noise_policy expects: {'pixels': (B, 64, 64, 3, 1), 'state': (B, dim, 1)}
        # We handle single-step inference (batch size 1)
        noise_obs = {
            'pixels': curr_image[np.newaxis, ..., np.newaxis], # (1, 64, 64, 3, 1)
        }
        if state is not None:
            noise_obs['state'] = state[np.newaxis, ..., np.newaxis] # (1, dim, 1)

        # 2. Sample noise from the policy
        # Forward pass through noise policy
        if self._noise_policy_state.batch_stats is not None:
            dist = self._noise_policy_state.apply_fn(
                {'params': self._noise_policy_state.params, 'batch_stats': self._noise_policy_state.batch_stats},
                noise_obs,
                training=False
            )
        else:
            dist = self._noise_policy_state.apply_fn(
                {'params': self._noise_policy_state.params},
                noise_obs
            )
        
        # Sample mode or sample? 
        # For evaluation, mode is often more stable, but we can also sample.
        # Let's use mode for deterministic eval.
        if hasattr(dist, 'mode'):
            sampled_noise = dist.mode()
        elif hasattr(dist, 'distribution') and hasattr(dist.distribution, 'loc'):
            # For TanhNormal
            sampled_noise = dist.distribution.loc
        else:
            # Fallback to mean
            sampled_noise = dist.mean()
            
        # sampled_noise is (1, 32)
        
        # 3. Expand noise to (1, action_horizon, 32)
        # Matches the tiling logic from train_step.py
        noise_expanded = jnp.tile(sampled_noise[:, jnp.newaxis, :], (1, self._action_horizon, 1))
        
        # 4. Infer Base Policy with the predicted noise
        # Note: Pi0's infer expects noise without the batch dimension (it adds it back)
        # Wait, Policy.infer adds the batch dimension to the noise kwarg?
        # Let's check src/openpi/policies/policy.py L137:
        # if noise.ndim == 2: noise = noise[None, ...]
        # So we should pass (action_horizon, 32).
        
        noise_input = np.asarray(noise_expanded[0]) # (50, 32)
        
        result = self._base_policy.infer(obs, noise=noise_input, **kwargs)
        
        # Log the predicted noise for debugging
        result['predicted_noise'] = noise_input
        
        return result
