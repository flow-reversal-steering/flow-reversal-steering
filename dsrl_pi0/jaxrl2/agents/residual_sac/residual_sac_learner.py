"""Residual SAC learner: same as Pixel SAC but in residual_sac package for residual policy learning."""
import matplotlib
matplotlib.use('Agg')
from flax.training import checkpoints
import pathlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

import numpy as np
import copy
import functools
from typing import Dict, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import optax
from flax.core.frozen_dict import FrozenDict
from flax.training import train_state
from typing import Any

from jaxrl2.agents.agent import Agent
from jaxrl2.data.augmentations import batched_random_crop, color_transform
from jaxrl2.networks.encoders.networks import Encoder, PixelMultiplexer
from jaxrl2.networks.encoders.impala_encoder import ImpalaEncoder, SmallerImpalaEncoder
from jaxrl2.networks.encoders.resnet_encoderv1 import ResNet18, ResNet34, ResNetSmall
from jaxrl2.networks.encoders.resnet_encoderv2 import ResNetV2Encoder
from jaxrl2.data.dataset import DatasetDict
# ### RESIDUAL CHANGES ###
from jaxrl2.agents.residual_sac.actor_updater import update_actor_residual
from jaxrl2.agents.residual_sac.critic_updater import update_critic_residual
from jaxrl2.networks.fixed_std_normal_policy import FixedStdTanhNormalPolicy
# ### END RESIDUAL CHANGES ###
from jaxrl2.networks.values import StateActionEnsemble
from jaxrl2.types import Params, PRNGKey
from jaxrl2.utils.target_update import soft_target_update
from jaxrl2.utils.visualization_utils import fig_canvas_to_rgb


class TrainState(train_state.TrainState):
    batch_stats: Any


# Ramp overflow threshold from 0 to 4 over this many steps (for each dim, penalize when |mean| > threshold).
OVERFLOW_RAMP_STEPS = 400_000


@functools.partial(jax.jit, static_argnames=('critic_reduction', 'color_jitter',  'aug_next', 'num_cameras', 'update_actor'))
def _update_jit(
    rng: PRNGKey, actor: TrainState, critic: TrainState,
    target_critic_params: Params, batch: TrainState,
    discount: float, tau: float,
    critic_reduction: str, color_jitter: bool, aug_next: bool, num_cameras: int,
    update_actor: bool,
    grad_step: jnp.ndarray,
) -> Tuple[PRNGKey, TrainState, TrainState, Params, Dict[str, float]]:
    # Augmentation (shared with pixel_sac)
    aug_pixels = batch['observations']['pixels']
    aug_next_pixels = batch['next_observations']['pixels']
    if batch['observations']['pixels'].squeeze().ndim != 2:
        rng, key = jax.random.split(rng)
        aug_pixels = batched_random_crop(key, batch['observations']['pixels'])

        if color_jitter:
            rng, key = jax.random.split(rng)
            if num_cameras > 1:
                for i in range(num_cameras):
                    aug_pixels = aug_pixels.at[:,:,:,i*3:(i+1)*3].set((color_transform(key, aug_pixels[:,:,:,i*3:(i+1)*3].astype(jnp.float32)/255.)*255).astype(jnp.uint8))
            else:
                aug_pixels = (color_transform(key, aug_pixels.astype(jnp.float32)/255.)*255).astype(jnp.uint8)

    observations = batch['observations'].copy(add_or_replace={'pixels': aug_pixels})
    batch = batch.copy(add_or_replace={'observations': observations})

    key, rng = jax.random.split(rng)
    if aug_next:
        rng, key = jax.random.split(rng)
        aug_next_pixels = batched_random_crop(key, batch['next_observations']['pixels'])
        if color_jitter:
            rng, key = jax.random.split(rng)
            if num_cameras > 1:
                for i in range(num_cameras):
                    aug_next_pixels = aug_next_pixels.at[:,:,:,i*3:(i+1)*3].set((color_transform(key, aug_next_pixels[:,:,:,i*3:(i+1)*3].astype(jnp.float32)/255.)*255).astype(jnp.uint8))
            else:
                aug_next_pixels = (color_transform(key, aug_next_pixels.astype(jnp.float32)/255.)*255).astype(jnp.uint8)
        next_observations = batch['next_observations'].copy(
            add_or_replace={'pixels': aug_next_pixels})
        batch = batch.copy(add_or_replace={'next_observations': next_observations})

    # ### RESIDUAL CHANGES ###
    # No temp; use update_critic_residual; optionally skip actor update (e.g. first 20k steps).
    key, rng = jax.random.split(rng)
    target_critic = critic.replace(params=target_critic_params)
    new_critic, critic_info = update_critic_residual(key, actor, critic, target_critic, batch, discount, critic_reduction=critic_reduction)
    new_target_critic_params = soft_target_update(new_critic.params, target_critic_params, tau)

    key, rng = jax.random.split(rng)
    # overflow_threshold: 0 at step 0 -> 4 at step OVERFLOW_RAMP_STEPS; penalize when |mean| > threshold.
    overflow_threshold = 4.0 * jnp.minimum(
        jnp.asarray(grad_step, dtype=jnp.float32), float(OVERFLOW_RAMP_STEPS)
    ) / float(OVERFLOW_RAMP_STEPS)

    def _do_actor_update(key_rng):
        k, r = key_rng
        new_actor, actor_info = update_actor_residual(
            k, actor, new_critic, batch,
            critic_reduction=critic_reduction,
            overflow_threshold=overflow_threshold,
        )
        return r, new_actor, actor_info

    def _skip_actor_update(key_rng):
        _, r = key_rng
        # Same keys and array shapes as update_actor_residual return so jax.lax.cond type-checks.
        B = batch["observations"]["pixels"].shape[0]
        action_dim = batch["actions"].shape[-1]
        flat_size = B * action_dim
        dummy_info = {
            "actor_loss": jnp.array(0.0),
            "mean_overflow_penalty": jnp.array(0.0),
            "overflow_threshold": overflow_threshold,	
            "q_pi_in_actor": jnp.array(0.0),
            "entropy": jnp.array(0.0),
            "mean_pi_norm": jnp.array(0.0),
            "std_pi_norm": jnp.array(0.0),
            "mean_pi_avg": jnp.array(0.0),
            "mean_pi_max": jnp.array(0.0),
            "mean_pi_min": jnp.array(0.0),
            "std_pi_avg": jnp.array(0.0),
            "std_pi_max": jnp.array(0.0),
            "std_pi_min": jnp.array(0.0),
            "mean_pi_histogram": jnp.zeros(flat_size),
            "std_pi_histogram": jnp.zeros(flat_size),
        }
        return r, actor, dummy_info

    rng, new_actor, actor_info = jax.lax.cond(
        update_actor,
        _do_actor_update,
        _skip_actor_update,
        (key, rng),
    )

    return rng, new_actor, new_critic, new_target_critic_params, {
        **critic_info,
        **actor_info,
    }
    # ### END RESIDUAL CHANGES ###


class ResidualSACLearner(Agent):
    """Residual SAC: fixed-std policy, no temp; eval=eval_actions (mean), exploration=sample_actions."""

    def __init__(self,
                 seed: int,
                 observations: Union[jnp.ndarray, DatasetDict],
                 actions: jnp.ndarray,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 decay_steps: Optional[int] = None,
                 hidden_dims: Sequence[int] = (256, 256),
                 cnn_features: Sequence[int] = (32, 32, 32, 32),
                 cnn_strides: Sequence[int] = (2, 1, 1, 1),
                 cnn_padding: str = 'VALID',
                 latent_dim: int = 50,
                 discount: float = 0.99,
                 tau: float = 0.005,
                 critic_reduction: str = 'mean',
                 dropout_rate: Optional[float] = None,
                 encoder_type='resnet_34_v1',
                 encoder_norm='group',
                 color_jitter = True,
                 use_spatial_softmax=True,
                 softmax_temperature=1,
                 aug_next=True,
                 use_bottleneck=True,
                 num_qs: int = 2,
                 action_magnitude: float = 1.0,
                 num_cameras: int = 1,
                 fixed_std: float = 0.05,
                 ):
        """
        Residual SAC: fixed-std (0.05) policy, no entropy/temperature. Actor loss = -Q.
        For eval use eval_actions (deterministic mean); for exploration use sample_actions.
        """

        self.aug_next = aug_next
        self.color_jitter = color_jitter
        self.num_cameras = num_cameras

        self.action_dim = np.prod(actions.shape[-2:])
        self.action_chunk_shape = actions.shape[-2:]

        self.tau = tau
        self.discount = discount
        self.critic_reduction = critic_reduction
        print("ResidualSAC: fixed_std=%s, no entropy/temperature" % fixed_std)

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, critic_key = jax.random.split(rng, 3)

        if encoder_type == 'small':
            encoder_def = Encoder(cnn_features, cnn_strides, cnn_padding)
        elif encoder_type == 'impala':
            print('using impala')
            encoder_def = ImpalaEncoder()
        elif encoder_type == 'impala_small':
            print('using impala small')
            encoder_def = SmallerImpalaEncoder()
        elif encoder_type == 'resnet_small':
            encoder_def = ResNetSmall(norm=encoder_norm, use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature)
        elif encoder_type == 'resnet_18_v1':
            encoder_def = ResNet18(norm=encoder_norm, use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature)
        elif encoder_type == 'resnet_34_v1':
            encoder_def = ResNet34(norm=encoder_norm, use_spatial_softmax=use_spatial_softmax, softmax_temperature=softmax_temperature)
        elif encoder_type == 'resnet_small_v2':
            encoder_def = ResNetV2Encoder(stage_sizes=(1, 1, 1, 1), norm=encoder_norm)
        elif encoder_type == 'resnet_18_v2':
            encoder_def = ResNetV2Encoder(stage_sizes=(2, 2, 2, 2), norm=encoder_norm)
        elif encoder_type == 'resnet_34_v2':
            encoder_def = ResNetV2Encoder(stage_sizes=(3, 4, 6, 3), norm=encoder_norm)
        else:
            raise ValueError('encoder type not found!')

        if decay_steps is not None:
            actor_lr = optax.cosine_decay_schedule(actor_lr, decay_steps)

        if len(hidden_dims) == 1:
            hidden_dims = (hidden_dims[0], hidden_dims[0], hidden_dims[0])

        # ### RESIDUAL CHANGES ###
        policy_def = FixedStdTanhNormalPolicy(
            hidden_dims,
            self.action_dim,
            dropout_rate=dropout_rate,
            fixed_std=fixed_std,
            low=-action_magnitude,
            high=action_magnitude,
        )
        # ### END RESIDUAL CHANGES ###

        actor_def = PixelMultiplexer(encoder=encoder_def,
                                     network=policy_def,
                                     latent_dim=latent_dim,
                                     use_bottleneck=use_bottleneck
                                     )
        print(actor_def)
        actor_def_init = actor_def.init(actor_key, observations)
        actor_params = actor_def_init['params']
        actor_batch_stats = actor_def_init['batch_stats'] if 'batch_stats' in actor_def_init else None

        actor = TrainState.create(apply_fn=actor_def.apply,
                                  params=actor_params,
                                  tx=optax.adam(learning_rate=actor_lr),
                                  batch_stats=actor_batch_stats)

        critic_def = StateActionEnsemble(hidden_dims, num_qs=num_qs)
        critic_def = PixelMultiplexer(encoder=encoder_def,
                                      network=critic_def,
                                      latent_dim=latent_dim,
                                      use_bottleneck=use_bottleneck
                                      )
        print(critic_def)
        critic_def_init = critic_def.init(critic_key, observations, actions)
        self._critic_init_params = critic_def_init['params']

        critic_params = critic_def_init['params']
        critic_batch_stats = critic_def_init['batch_stats'] if 'batch_stats' in critic_def_init else None
        critic = TrainState.create(apply_fn=critic_def.apply,
                                   params=critic_params,
                                   tx=optax.adam(learning_rate=critic_lr),
                                   batch_stats=critic_batch_stats
                                   )
        target_critic_params = copy.deepcopy(critic_params)

        self._rng = rng
        self._actor = actor
        self._critic = critic
        self._target_critic_params = target_critic_params
        print("critic_reduction:", self.critic_reduction)
        

    def update(self, batch: FrozenDict, update_actor: bool = True, grad_step: int = 0) -> Dict[str, float]:
        new_rng, new_actor, new_critic, new_target_critic_params, info = _update_jit(
            self._rng,
            self._actor,
            self._critic,
            self._target_critic_params,
            batch,
            self.discount,
            self.tau,
            self.critic_reduction,
            self.color_jitter,
            self.aug_next,
            self.num_cameras,
            update_actor,
            jnp.array(grad_step),
        )
        self._rng = new_rng
        self._actor = new_actor
        self._critic = new_critic
        self._target_critic_params = new_target_critic_params
        return info

    def perform_eval(self, variant, i, wandb_logger, eval_buffer, eval_buffer_iterator, eval_env):
        from examples.train_utils_sim import make_multiple_value_reward_visulizations
        make_multiple_value_reward_visulizations(self, variant, i, eval_buffer, wandb_logger)

    def make_value_reward_visulization(self, variant, trajs):
        num_traj = len(trajs['rewards'])
        traj_images = []

        for itraj in range(num_traj):
            observations = trajs['observations'][itraj]
            next_observations = trajs['next_observations'][itraj]
            actions = trajs['actions'][itraj]
            rewards = trajs['rewards'][itraj]
            masks = trajs['masks'][itraj]

            q_pred = []

            for t in range(0, len(actions)):
                action = actions[t][None]
                obs_pixels = observations['pixels'][t]
                next_obs_pixels = next_observations['pixels'][t]

                obs_dict = {'pixels': obs_pixels[None]}
                for k, v in observations.items():
                    if 'pixels' not in k:
                        obs_dict[k] = v[t][None]
                next_obs_dict = {'pixels': next_obs_pixels[None]}
                for k, v in next_observations.items():
                    if 'pixels' not in k:
                        next_obs_dict[k] = v[t][None]

                q_value = get_value(action, obs_dict, self._critic)
                q_pred.append(q_value)

            traj_images.append(make_visual(q_pred, rewards, masks, observations['pixels']))
        print('finished reward value visuals.')
        return np.concatenate(traj_images, 0)

    @property
    def _save_dict(self):
        # ### RESIDUAL CHANGES ###: no temp in checkpoint
        return {
            "critic": self._critic,
            "target_critic_params": self._target_critic_params,
            "actor": self._actor,
        }

    def restore_checkpoint(self, dir):
        """Same restore policy as ``PixelSACLearner.restore_checkpoint`` (default first, then Orbax)."""
        assert pathlib.Path(dir).exists(), f"Checkpoint {dir} does not exist."
        d = str(pathlib.Path(dir))
        has_legacy = checkpoints.latest_checkpoint(d, prefix="checkpoint_") is not None
        has_modern = checkpoints.latest_checkpoint(d, prefix="checkpoint") is not None
        output_dict = checkpoints.restore_checkpoint(dir, self._save_dict)
        if not has_legacy and has_modern:
            output_dict = checkpoints.restore_checkpoint(
                dir, self._save_dict, step=None, prefix="checkpoint")
        self._actor = output_dict["actor"]
        self._critic = output_dict["critic"]
        self._target_critic_params = output_dict["target_critic_params"]
        # ### RESIDUAL CHANGES ###: no _temp to restore
        print("restored from", dir)
        
    
@functools.partial(jax.jit)
def get_value(action, observation, critic):
    input_collections = {'params': critic.params}
    q_pred = critic.apply_fn(input_collections, observation, action)
    return q_pred


def np_unstack(array, axis):
    arr = np.split(array, array.shape[axis], axis)
    arr = [a.squeeze() for a in arr]
    return arr

def make_visual(q_estimates, rewards, masks, images):

    q_estimates_np = np.stack(q_estimates, 0).squeeze()
    fig, axs = plt.subplots(4, 1, figsize=(8, 12))
    canvas = FigureCanvas(fig)
    plt.xlim([0, len(q_estimates_np)])

    assert len(images.shape) == 5
    images = images[..., -1]  # only taking the most recent image of the stack
    assert images.shape[-1] == 3

    interval = max(1, images.shape[0] // 4)
    sel_images = images[::interval]
    sel_images = np.concatenate(np_unstack(sel_images, 0), 1)

    axs[0].imshow(sel_images)
    if len(q_estimates_np.shape) == 2:
        for i in range(q_estimates_np.shape[1]):
            axs[1].plot(q_estimates_np[:, i], linestyle='--', marker='o')
    else:
        axs[1].plot(q_estimates_np, linestyle='--', marker='o')
    axs[1].set_ylabel('q values')
    axs[2].plot(rewards, linestyle='--', marker='o')
    axs[2].set_ylabel('rewards')
    axs[2].set_xlim([0, len(rewards)])
    
    axs[3].plot(masks, linestyle='--', marker='d')
    axs[3].set_ylabel('masks')
    axs[3].set_xlim([0, len(masks)])

    plt.tight_layout()

    out_image = fig_canvas_to_rgb(fig, canvas)
    plt.close(fig)
    return out_image
