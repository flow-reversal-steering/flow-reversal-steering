import jax
import jax.numpy as jnp
import optax
import numpy as np
from typing import Dict, Optional, Sequence, Tuple, Union, Callable, Any
from flax.core.frozen_dict import FrozenDict
from flax.training import train_state
from jaxrl2.agents.agent import Agent
from jaxrl2.data.dataset import DatasetDict
from jaxrl2.networks.encoders.networks import PixelMultiplexer
from jaxrl2.networks.values import StateActionEnsemble
from jaxrl2.networks.learned_std_normal_policy import LearnedStdTanhNormalPolicy, LearnedStdConstrainedNormalPolicy
from jaxrl2.agents.pixel_sac.temperature import Temperature
from jaxrl2.agents.pixel_sac.temperature_updater import update_temperature
from jaxrl2.agents.dsrl_na.critic_updater import update_qa, update_qw
from jaxrl2.agents.dsrl_na.actor_updater import update_actor
from jaxrl2.utils.target_update import soft_target_update

class TrainState(train_state.TrainState):
    batch_stats: Optional[Any] = None

class DSRLNALearner(Agent):
    def __init__(self,
                 seed: int,
                 observations: Union[jnp.ndarray, DatasetDict],
                 env_actions: jnp.ndarray, # a ~ D_off or online
                 noise_actions: jnp.ndarray, # w ~ N(0, I) or pi^w
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 temp_lr: float = 3e-4,
                 hidden_dims: Sequence[int] = (256, 256),
                 latent_dim: int = 50,
                 discount: float = 0.99,
                 tau: float = 0.005,
                 target_entropy: float = None,
                 beta: float = 0.0,
                 use_entropy: int = 1,
                 kl_exponent: int = 1,
                 encoder_def: Any = None, # Should be provided or created
                 num_qs: int = 10,
                 **kwargs
                 ):
        
        self.action_dim = np.prod(noise_actions.shape[-1:])
        self.discount = discount
        self.tau = tau
        self.beta = beta
        self.use_entropy = use_entropy
        self.kl_exponent = kl_exponent

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, qa_key, qw_key, temp_key = jax.random.split(rng, 5)

        # Actor pi^w(s)
        policy_def = LearnedStdTanhNormalPolicy(hidden_dims, self.action_dim)
        actor_def = PixelMultiplexer(encoder=encoder_def, network=policy_def, latent_dim=latent_dim)
        actor_init = actor_def.init(actor_key, observations)
        self._actor = TrainState.create(apply_fn=actor_def.apply, params=actor_init['params'], tx=optax.adam(learning_rate=actor_lr))

        # QA Critic Q^A(s, a)
        qa_def = PixelMultiplexer(encoder=encoder_def, network=StateActionEnsemble(hidden_dims, num_qs=num_qs), latent_dim=latent_dim)
        qa_init = qa_def.init(qa_key, observations, env_actions)
        self._qa = TrainState.create(apply_fn=qa_def.apply, params=qa_init['params'], tx=optax.adam(learning_rate=critic_lr))
        self._target_qa_params = qa_init['params']

        # Qw Critic Q^w(s, w)
        qw_def = PixelMultiplexer(encoder=encoder_def, network=StateActionEnsemble(hidden_dims, num_qs=num_qs), latent_dim=latent_dim)
        qw_init = qw_def.init(qw_key, observations, noise_actions)
        self._qw = TrainState.create(apply_fn=qw_def.apply, params=qw_init['params'], tx=optax.adam(learning_rate=critic_lr))
        
        # Temperature
        if target_entropy is None:
            target_entropy = -self.action_dim / 2
        self.target_entropy = target_entropy
        
        temp_def = Temperature(1.0)
        temp_init = temp_def.init(temp_key)
        self._temp = TrainState.create(apply_fn=temp_def.apply, params=temp_init['params'], tx=optax.adam(learning_rate=temp_lr))
        
        self._rng = rng

    def update(self, batch: FrozenDict, infer_dp_fn: Callable) -> Dict[str, float]:
        # 1. Update QA
        self._rng, key = jax.random.split(self._rng)
        self._qa, qa_info = update_qa(key, self._actor, self._qa, self._target_qa_params, batch, self.discount, infer_dp_fn)
        self._target_qa_params = soft_target_update(self._qa.params, self._target_qa_params, self.tau)
        
        # 2. Update Qw
        self._rng, key = jax.random.split(self._rng)
        self._qw, qw_info = update_qw(key, self._qw, self._qa, batch, infer_dp_fn)
        
        # 3. Update Actor
        self._rng, key = jax.random.split(self._rng)
        self._actor, actor_info = update_actor(key, self._actor, self._qw, self._temp, batch, beta=self.beta, use_entropy=self.use_entropy, kl_exponent=self.kl_exponent)
        
        # 4. Update Temperature
        self._temp, temp_info = update_temperature(self._temp, actor_info['entropy'], self.target_entropy)
        
        return {**qa_info, **qw_info, **actor_info, **temp_info}

    def sample_actions(self, observations: DatasetDict) -> jnp.ndarray:
        dist = self._actor.apply_fn({'params': self._actor.params}, observations)
        self._rng, key = jax.random.split(self._rng)
        return dist.sample(seed=key)

    def eval_actions(self, observations: DatasetDict) -> jnp.ndarray:
        dist = self._actor.apply_fn({'params': self._actor.params}, observations)
        return dist.mode()
