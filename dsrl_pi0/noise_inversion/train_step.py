"""Training step for noise policy with reparameterization trick."""
import jax
import jax.numpy as jnp
import optax
import flax.nnx as nnx
import distrax
from typing import Dict, Any, Tuple

from openpi.models import model as _model
from openpi.shared import array_typing as at


def create_train_step(pi0_model, config):
    """
    Create a JIT-compiled training step function for noise policy.
    
    Args:
        pi0_model: The frozen Pi0 model (Policy object).
        config: NoiseInversionConfig with training parameters.
    
    Returns:
        Callable train step function
    """
    # Split the frozen pi0 model ONCE
    pi0_def, pi0_state = nnx.split(pi0_model._model)
    
    beta = config.beta
    
    # Recreate lr_schedule to compute it inside JIT for logging
    if config.num_train_steps is not None:
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=1e-10,
            peak_value=config.noise_policy_lr,
            warmup_steps=config.warmup_steps,
            decay_steps=config.num_train_steps,
            end_value=1e-10,
        )
    else:
        lr_schedule = lambda step: config.noise_policy_lr
    
    @jax.jit
    def train_step(
        noise_policy_state,  # NoisePolicyTrainState
        pi0_state,
        noise_obs,  # Dict with {'pixels': (B, H, W, C, 1), 'state': (B, dim, 1)} for noise policy
        pi0_obs: _model.Observation,  # Pi0 Observation for flow matching
        actions: _model.Actions,
        rng: at.KeyArrayLike
    ) -> Tuple[Any, Dict[str, Any]]:
        """Execute one training step with reparameterization trick."""
        # Reconstruct pi0 model inside JIT
        pi0 = nnx.merge(pi0_def, pi0_state)
        
        def loss_fn(noise_policy_params):
            """Loss function for noise policy optimization."""
            
            # ===== BEGIN REPAR =====
            # Reparameterization trick for stochastic policy
            # 1. Forward pass: get distribution over noise
            # NOTE: noise policy sees resized 64x64 images
            if noise_policy_state.batch_stats is not None:
                dist, new_batch_stats_dict = noise_policy_state.apply_fn(
                    {'params': noise_policy_params, 'batch_stats': noise_policy_state.batch_stats},
                    noise_obs,
                    mutable=['batch_stats']
                )
                new_batch_stats = new_batch_stats_dict.get('batch_stats', None)
            else:
                dist = noise_policy_state.apply_fn(
                    {'params': noise_policy_params},
                    noise_obs
                )
                new_batch_stats = None
            
            # 2. Sample noise from distribution using reparameterization
            # This creates a differentiable sample through the mean/std parameters
            rng_sample, rng_loss = jax.random.split(rng)
            sampled_noise, log_prob = dist.sample_and_log_prob(seed=rng_sample)
            noise_expanded = jnp.tile(sampled_noise[:, None, :], (1, pi0.action_horizon, 1))
            # ===== END REPAR =====
            
            # 3. Compute Pi0's predicted actions using the sampled noise
            # sample_actions_train is a differentiable sampler using jax.lax.scan
            predicted_actions = pi0.sample_actions_train(
                rng_loss,
                pi0_obs,
                num_steps=config.num_sampling_steps,
                noise=noise_expanded
            )
            
            # Loss is MSE between predicted actions and ground truth
            mse_loss = jnp.mean(jnp.square(predicted_actions - actions))
            
            # 4. KL divergence regularization (relative to standard normal)
            kl_loss = 0.0
            kl_value = 0.0
            
            # Extract base distribution for KL computation
            d = dist
            if not isinstance(d, distrax.MultivariateNormalDiag):
                # For TanhNormal, get the underlying normal distribution
                d = dist.distribution
            
            if isinstance(d, distrax.MultivariateNormalDiag):
                # KL divergence to standard normal N(0, I)
                prior = distrax.MultivariateNormalDiag(
                    loc=jnp.zeros_like(d.loc),
                    scale_diag=jnp.ones_like(d.scale_diag)
                )
                kl = d.kl_divergence(prior)
                kl_value = kl.mean()
                kl_loss = beta * kl_value
            
            total_loss = mse_loss + kl_loss
            
            # Metrics for logging
            metrics = {
                'mse_loss': mse_loss,
                'kl': kl_value,
                'kl_loss': kl_loss,
                'entropy': -log_prob.mean(),
                'mean_noise_norm': jnp.linalg.norm(d.loc, axis=-1).mean(),
                'std_noise_norm': jnp.linalg.norm(d.scale_diag, axis=-1).mean(),
            }
            
            return total_loss, (metrics, new_batch_stats)
        
        # Compute loss and gradients
        (loss, (metrics, new_batch_stats)), grads = jax.value_and_grad(
            loss_fn, has_aux=True
        )(noise_policy_state.params)
        
        # Apply gradients
        if new_batch_stats is not None:
            new_noise_policy_state = noise_policy_state.apply_gradients(
                grads=grads,
                batch_stats=new_batch_stats
            )
        else:
            new_noise_policy_state = noise_policy_state.apply_gradients(grads=grads)
        
        # Add gradient norm and learning rate to metrics
        grad_norm = optax.global_norm(grads)
        lr = lr_schedule(noise_policy_state.step)
        
        info = {
            'loss': loss,
            'grad_norm': grad_norm,
            'learning_rate': lr,
            **metrics,
        }
        
        return new_noise_policy_state, info
    
    # Return a closure that carries the frozen pi0_state
    def wrapped_train_step(noise_policy_state, batch, rng):
        return train_step(
            noise_policy_state,
            pi0_state,
            batch['noise_obs'],  # For noise policy (64x64 images)
            batch['observation'],  # For Pi0 (full resolution)
            batch['actions'],
            rng
        )
        
    return wrapped_train_step


def create_eval_step(pi0_model, config):
    """Create a JIT-compiled evaluation step function."""
    pi0_def, pi0_state = nnx.split(pi0_model._model)
    
    @jax.jit
    def eval_step(
        noise_policy_state,
        pi0_state,
        noise_obs,  # Dict for noise policy
        pi0_obs: _model.Observation,  # Pi0 Observation
        actions: _model.Actions,
        rng: at.KeyArrayLike
    ) -> Dict[str, Any]:
        """Execute one evaluation step."""
        pi0 = nnx.merge(pi0_def, pi0_state)
        
        # Forward pass through noise policy
        if noise_policy_state.batch_stats is not None:
            dist = noise_policy_state.apply_fn(
                {'params': noise_policy_state.params, 'batch_stats': noise_policy_state.batch_stats},
                noise_obs,
                training=False
            )
        else:
            dist = noise_policy_state.apply_fn(
                {'params': noise_policy_state.params},
                noise_obs
            )
        
        # Sample noise
        rng_sample, rng_loss = jax.random.split(rng)
        sampled_noise, log_prob = dist.sample_and_log_prob(seed=rng_sample)
        beta = config.beta
        noise_expanded = jnp.tile(sampled_noise[:, None, :], (1, pi0.action_horizon, 1))
        
        # 3. Compute Pi0's predicted actions using the sampled noise
        # sample_actions_train is a differentiable sampler using jax.lax.scan
        predicted_actions = pi0.sample_actions(
            rng_loss,
            pi0_obs,
            num_steps=config.num_sampling_steps,
            noise=noise_expanded
        )
        
        # Loss is MSE between predicted actions and ground truth
        mse_loss = jnp.mean(jnp.square(predicted_actions - actions))
        
        # 4. KL divergence regularization (relative to standard normal)
        kl_loss = 0.0
        kl_value = 0.0
        
        # Extract base distribution for KL computation
        d = dist
        if not isinstance(d, distrax.MultivariateNormalDiag):
            # For TanhNormal, get the underlying normal distribution
            d = dist.distribution
        
        if isinstance(d, distrax.MultivariateNormalDiag):
            # KL divergence to standard normal N(0, I)
            prior = distrax.MultivariateNormalDiag(
                loc=jnp.zeros_like(d.loc),
                scale_diag=jnp.ones_like(d.scale_diag)
            )
            kl = d.kl_divergence(prior)
            kl_value = kl.mean()
            kl_loss = beta * kl_value
        
        # Metrics for logging
        metrics = {
            'mse_loss': mse_loss,
            'kl': kl_value,
            'kl_loss': kl_loss,
            'entropy': -log_prob.mean(),
            'mean_noise_norm': jnp.linalg.norm(d.loc, axis=-1).mean(),
            'std_noise_norm': jnp.linalg.norm(d.scale_diag, axis=-1).mean(),
        }
        
        return metrics

    def wrapped_eval_step(noise_policy_state, batch, rng):
        return eval_step(
            noise_policy_state,
            pi0_state,
            batch['noise_obs'],
            batch['observation'],
            batch['actions'],
            rng
        )
        
    return wrapped_eval_step

