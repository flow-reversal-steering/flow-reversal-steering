from typing import Dict, Tuple

import distrax
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from jaxrl2.data.dataset import DatasetDict
from jaxrl2.types import Params, PRNGKey


def update_actor(key: PRNGKey, actor: TrainState, critic: TrainState,
        temp: TrainState, batch: DatasetDict, cross_norm:bool=False, critic_reduction:str='min', beta: float = 0.0, use_entropy: int = 1, kl_exponent: int = 1) -> Tuple[TrainState, Dict[str, float]]:
    
    key, key_act = jax.random.split(key, num=2)

    def actor_loss_fn(
            actor_params: Params) -> Tuple[jnp.ndarray, Dict[str, float]]:
        if hasattr(actor, 'batch_stats') and actor.batch_stats is not None:
            dist, new_model_state = actor.apply_fn({'params': actor_params, 'batch_stats': actor.batch_stats}, batch['observations'], mutable=['batch_stats'])
            if cross_norm:
                next_dist = actor.apply_fn({'params': actor_params, 'batch_stats': actor.batch_stats}, batch['next_observations'], mutable=['batch_stats'])
            else:
                next_dist = actor.apply_fn({'params': actor_params, 'batch_stats': actor.batch_stats}, batch['next_observations'])
            if type(next_dist) == tuple:
                next_dist, new_model_state = next_dist
        else:
            dist = actor.apply_fn({'params': actor_params}, batch['observations'])
            next_dist = actor.apply_fn({'params': actor_params}, batch['next_observations'])
            new_model_state = {}
        
        # For logging only
        d = dist
        if not isinstance(d, distrax.MultivariateNormalDiag):
            d = dist.distribution
        
        mean_dist = d._loc
        std_diag_dist = d._scale_diag
        mean_dist_norm = jnp.linalg.norm(mean_dist, axis=-1)
        std_dist_norm = jnp.linalg.norm(std_diag_dist, axis=-1)

        
        actions, log_probs = dist.sample_and_log_prob(seed=key_act)

        if hasattr(critic, 'batch_stats') and critic.batch_stats is not None:
            qs, _ = critic.apply_fn({'params': critic.params, 'batch_stats': critic.batch_stats}, batch['observations'],
                            actions, mutable=['batch_stats'])
        else:    
            qs = critic.apply_fn({'params': critic.params}, batch['observations'], actions)
        
        if critic_reduction == 'min':
            q = qs.min(axis=0)
        elif critic_reduction == 'mean':
            q = qs.mean(axis=0)
        else:
            raise ValueError(f"Invalid critic reduction: {critic_reduction}")
        
        # KL Penalty
        kl_loss = 0.0
        kl_value = 0.0
        if isinstance(d, distrax.MultivariateNormalDiag):
             prior = distrax.MultivariateNormalDiag(
                loc=jnp.zeros_like(d.loc),
                scale_diag=jnp.ones_like(d.scale_diag)
            )
             kl = d.kl_divergence(prior)
             kl_value = kl.mean()
             kl_loss = beta * jnp.pow(kl_value, kl_exponent)

        # TODO: remove temperature and see if it helps
        # actor_loss = ( - q).mean()
        direct_loss = (use_entropy * log_probs * temp.apply_fn({'params': temp.params}) - q).mean()
        
        actor_loss = direct_loss + kl_loss

        things_to_log = {
            'actor_loss': actor_loss,
            'kl': kl_value,
            'non_regularized_loss': direct_loss,
            'entropy': -log_probs.mean(),
            'q_pi_in_actor': q.mean(),
            'mean_pi_norm': mean_dist_norm.mean(),
            'std_pi_norm': std_dist_norm.mean(),
            'mean_pi_avg': mean_dist.mean(),
            'mean_pi_max': mean_dist.max(),
            'mean_pi_min': mean_dist.min(),
            'std_pi_avg': std_diag_dist.mean(),
            'std_pi_max': std_diag_dist.max(),
            'std_pi_min': std_diag_dist.min(),
        }
        return actor_loss, (things_to_log, new_model_state)

    grads, (info, new_model_state) = jax.grad(actor_loss_fn, has_aux=True)(actor.params)
    
    if 'batch_stats' in new_model_state:
        new_actor = actor.apply_gradients(grads=grads, batch_stats=new_model_state['batch_stats'])
    else:
        new_actor = actor.apply_gradients(grads=grads)

    return new_actor, info


# ### RESIDUAL CHANGES ###
# Residual SAC only: no temp; actor loss = -q.mean() (no entropy term, no KL).
# overflow_threshold: for each dim, penalize when |mean| > overflow_threshold (ramps 0 -> 4 over first 400k steps).
def update_actor_residual(
    key: PRNGKey,
    actor: TrainState,
    critic: TrainState,
    batch: DatasetDict,
    critic_reduction: str = "mean",
    overflow_threshold: float = 3.0,
) -> Tuple[TrainState, Dict[str, float]]:
    key, key_act = jax.random.split(key, num=2)

    def actor_loss_fn(actor_params: Params) -> Tuple[jnp.ndarray, Dict[str, float]]:
        if hasattr(actor, "batch_stats") and actor.batch_stats is not None:
            dist, new_model_state = actor.apply_fn(
                {"params": actor_params, "batch_stats": actor.batch_stats},
                batch["observations"],
                mutable=["batch_stats"],
            )
        else:
            dist = actor.apply_fn({"params": actor_params}, batch["observations"])
            new_model_state = {}

        d = dist
        if not isinstance(d, distrax.MultivariateNormalDiag):
            d = dist.distribution
        mean_dist = d._loc
        std_diag_dist = d._scale_diag

        actions, log_probs = dist.sample_and_log_prob(seed=key_act)

        if hasattr(critic, "batch_stats") and critic.batch_stats is not None:
            qs, _ = critic.apply_fn(
                {"params": critic.params, "batch_stats": critic.batch_stats},
                batch["observations"],
                actions,
                mutable=["batch_stats"],
            )
        else:
            qs = critic.apply_fn(
                {"params": critic.params}, batch["observations"], actions
            )

        if critic_reduction == "min":
            q = qs.min(axis=0)
        elif critic_reduction == "mean":
            q = qs.mean(axis=0)
        else:
            raise ValueError(f"Invalid critic reduction: {critic_reduction}")

        actor_loss = (-q).mean()

        # L2 penalty for each dim where |mean| > overflow_threshold (pre-tanh scale). Threshold ramps 0 -> 4 over first 400k steps.
        mean_abs = jnp.abs(mean_dist)
        overflow = jnp.maximum(0.0, mean_abs - overflow_threshold)
        mean_overflow_penalty = 100.0 * jnp.sum(overflow ** 2)
        actor_loss = actor_loss + mean_overflow_penalty

        mean_dist_norm = jnp.linalg.norm(mean_dist, axis=-1)
        std_dist_norm = jnp.linalg.norm(std_diag_dist, axis=-1)
        things_to_log = {
            "actor_loss": actor_loss,
            "mean_overflow_penalty": mean_overflow_penalty,
            "overflow_threshold": overflow_threshold,
            "entropy": -log_probs.mean(),
            "q_pi_in_actor": q.mean(),
            "mean_pi_norm": mean_dist_norm.mean(),
            "std_pi_norm": std_dist_norm.mean(),
            "mean_pi_avg": mean_dist.mean(),
            "mean_pi_max": mean_dist.max(),
            "mean_pi_min": mean_dist.min(),
            "std_pi_avg": std_diag_dist.mean(),
            "std_pi_max": std_diag_dist.max(),
            "std_pi_min": std_diag_dist.min(),
            "mean_pi_histogram": jnp.ravel(mean_dist),
            "std_pi_histogram": jnp.ravel(std_diag_dist),
        }
        return actor_loss, (things_to_log, new_model_state)

    grads, (info, new_model_state) = jax.grad(actor_loss_fn, has_aux=True)(actor.params)
    if "batch_stats" in new_model_state:
        new_actor = actor.apply_gradients(
            grads=grads, batch_stats=new_model_state["batch_stats"]
        )
    else:
        new_actor = actor.apply_gradients(grads=grads)
    return new_actor, info


# ### END RESIDUAL CHANGES ###
