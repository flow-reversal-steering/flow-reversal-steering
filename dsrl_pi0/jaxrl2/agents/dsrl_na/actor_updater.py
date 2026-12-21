from typing import Dict, Tuple
import distrax
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from jaxrl2.data.dataset import DatasetDict
from jaxrl2.types import Params, PRNGKey

def update_actor(
    key: PRNGKey,
    actor: TrainState,
    qw_critic: TrainState,
    temp: TrainState,
    batch: DatasetDict,
    critic_reduction: str = 'mean',
    beta: float = 0.0,
    use_entropy: int = 1,
    kl_exponent: int = 1
) -> Tuple[TrainState, Dict[str, float]]:
    """Update latent noise actor pi^w using DSRL-NA Step 6."""
    
    key, key_act = jax.random.split(key, num=2)

    def actor_loss_fn(
            actor_params: Params) -> Tuple[jnp.ndarray, Dict[str, float]]:
        # Observations for actor pi^w(s)
        dist = actor.apply_fn({'params': actor_params}, batch['observations'])
        
        # Sample w
        w, log_probs = dist.sample_and_log_prob(seed=key_act)

        # Qw(s, w)
        qs = qw_critic.apply_fn({'params': qw_critic.params}, batch['observations'], w)
        
        if critic_reduction == 'min':
            q = qs.min(axis=0)
        elif critic_reduction == 'mean':
            q = qs.mean(axis=0)
        else:
            raise ValueError(f"Invalid critic reduction: {critic_reduction}")
        
        # KL Penalty (against standard Gaussian prior)
        kl_loss = 0.0
        kl_value = 0.0
        # dist is usually a TanhNormal or ConstraintNormal
        # For logging, we need the raw distribution
        d = dist
        if not isinstance(d, distrax.MultivariateNormalDiag):
            d = dist.distribution
        
        if isinstance(d, distrax.MultivariateNormalDiag):
             prior = distrax.MultivariateNormalDiag(
                loc=jnp.zeros_like(d.loc),
                scale_diag=jnp.ones_like(d.scale_diag)
            )
             kl = d.kl_divergence(prior)
             kl_value = kl.mean()
             kl_loss = beta * jnp.pow(kl_value, kl_exponent)

        # SAC loss with entropy
        direct_loss = (use_entropy * log_probs * temp.apply_fn({'params': temp.params}) - q).mean()
        actor_loss = direct_loss + kl_loss

        things_to_log = {
            'actor_loss': actor_loss,
            'kl': kl_value,
            'entropy': -log_probs.mean(),
            'q_pi_in_actor': q.mean(),
        }
        return actor_loss, things_to_log

    grads, info = jax.grad(actor_loss_fn, has_aux=True)(actor.params)
    new_actor = actor.apply_gradients(grads=grads)

    return new_actor, info
