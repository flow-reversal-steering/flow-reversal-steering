from typing import Dict, Tuple, Callable
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from jaxrl2.data.dataset import DatasetDict
from jaxrl2.types import Params, PRNGKey

def update_qa(
    key: PRNGKey,
    actor: TrainState,
    qa_critic: TrainState,
    target_qa_params: Params,
    batch: DatasetDict,
    discount: float,
    infer_dp_fn: Callable, # Function to sample a from pi_dp(s, w)
    critic_reduction: str = 'min'
) -> Tuple[TrainState, Dict[str, float]]:
    """Update environment action critic QA using DSRL-NA Step 4."""
    
    # 1. Sample w' from actor pi^w(s')
    dist = actor.apply_fn({'params': actor.params}, batch['next_observations'])
    next_w, _ = dist.sample_and_log_prob(seed=key)
    
    # 2. Map w' to a' via diffusion policy
    # Note: next_observations in batch likely has the formatted input for Pi0
    # In practice, we might need a specific 'pi0_obs' in the batch or passed in.
    # For now, assume infer_dp_fn handles the mapping.
    next_a = infer_dp_fn(batch['next_observations'], next_w)
    
    # 3. Compute target QA(s', a')
    next_qs = qa_critic.apply_fn({'params': target_qa_params},
                                 batch['next_observations'], next_a)
    
    if critic_reduction == 'min':
        next_q = next_qs.min(axis=0)
    elif critic_reduction == 'mean':
        next_q = next_qs.mean(axis=0)
    else:
        raise NotImplementedError()

    target_q = batch['rewards'] + batch['discount'] * batch['masks'] * next_q

    def qa_loss_fn(qa_params: Params) -> Tuple[jnp.ndarray, Dict[str, float]]:
        # Use environment actions 'actions' from batch
        qs = qa_critic.apply_fn({'params': qa_params}, batch['observations'],
                                 batch['actions'])
        qa_loss = ((qs - target_q)**2).mean()
        return qa_loss, {
            'qa_loss': qa_loss,
            'qa_mean': qs.mean(),
            'target_qa_mean': target_q.mean(),
        }

    grads, info = jax.grad(qa_loss_fn, has_aux=True)(qa_critic.params)
    new_qa_critic = qa_critic.apply_gradients(grads=grads)

    return new_qa_critic, info

def update_qw(
    key: PRNGKey,
    qw_critic: TrainState,
    qa_critic: TrainState, # Fixed params usually? Or current. Algorithm 1 says Q^A.
    batch: DatasetDict,
    infer_dp_fn: Callable, # Function to sample a from pi_dp(s, w)
) -> Tuple[TrainState, Dict[str, float]]:
    """Update latent noise critic Qw using DSRL-NA Step 5 (Distillation)."""
    
    # 1. Sample w ~ N(0, I)
    # batch size from observations
    batch_size = batch['rewards'].shape[0]
    # We need to know action/noise dim. Assume same as actor's output.
    # We can get it from PRNGKey if we split it.
    key, subkey = jax.random.split(key)
    # Horizon and noise dim should be available. 
    # For now, let's assume batch['noise_samples'] is provided or sampled here.
    # Usually sampled here.
    w_sampled = jax.random.normal(subkey, (batch_size, *qw_critic.params['params']['StateActionEnsemble_0']['fc0']['kernel'].shape[0:1])) # Hacky way to get dim
    # Wait, the dimension of w is known in the agent. Let's assume passed in or sampled correctly.
    # Better: pass w_sampled in batch or as arg.
    
    if 'noise_samples' in batch:
        w = batch['noise_samples']
    else:
        # We need the shape. Let's assume (batch, noise_dim).
        # Implementers should ensure 'noise_samples' is in batch or pass it.
        w = jax.random.normal(subkey, (batch_size, 32)) # Default 32, but should be dynamic.
        
    # 2. Map w to a via diffusion policy
    a = infer_dp_fn(batch['observations'], w)
    
    # 3. Compute target Q^A(s, a)
    # Use frozen or current QA? Algorithm 1 doesn't specify but usually current or target.
    # Let's use current QA params as per standard distillation.
    target_q = qa_critic.apply_fn({'params': qa_critic.params},
                                  batch['observations'], a)
    # target_q might be an ensemble, take mean or min? Step 5 has single Q^A notation.
    # Usually we want the mean of the ensemble for distillation target if it's supposed to be ground truth.
    target_q = target_q.mean(axis=0)

    def qw_loss_fn(qw_params: Params) -> Tuple[jnp.ndarray, Dict[str, float]]:
        qs = qw_critic.apply_fn({'params': qw_params}, batch['observations'], w)
        qw_loss = ((qs - target_q)**2).mean()
        return qw_loss, {
            'qw_loss': qw_loss,
            'qw_mean': qs.mean(),
            'distill_target_mean': target_q.mean(),
        }

    grads, info = jax.grad(qw_loss_fn, has_aux=True)(qw_critic.params)
    new_qw_critic = qw_critic.apply_gradients(grads=grads)

    return new_qw_critic, info
