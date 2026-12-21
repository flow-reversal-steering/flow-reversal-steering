"""Stochastic noise policy network for noise inversion."""
import jax
import jax.numpy as jnp
from flax.training import train_state
from typing import Any, Tuple
import optax

from jaxrl2.networks.encoders.networks import PixelMultiplexer
from jaxrl2.networks.encoders.impala_encoder import ImpalaEncoder, SmallerImpalaEncoder
from jaxrl2.networks.encoders.resnet_encoderv1 import ResNet18, ResNet34, ResNetSmall
from jaxrl2.networks.encoders.resnet_encoderv2 import ResNetV2Encoder
from jaxrl2.networks.learned_std_normal_policy import (
    LearnedStdNormalPolicy,
    LearnedStdTanhNormalPolicy,
    LearnedStdConstrainedNormalPolicy
)


class NoisePolicyTrainState(train_state.TrainState):
    """Training state for noise policy with batch stats."""
    batch_stats: Any


def create_noise_policy(
    rng: jax.random.PRNGKey,
    observations: Any,
    encoder_type: str = "resnet_34_v1",
    encoder_norm: str = "group",
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    latent_dim: int = 50,
    use_bottleneck: bool = True,
    use_spatial_softmax: bool = True,
    softmax_temperature: float = -1,
    tanh_distribution: bool = True,
    constrained_policy: bool = True,
    std_init_scale: float = 1e-2,
    action_magnitude: float = 1.0,
    noise_policy_lr: float = 3e-4,
    cnn_features: Tuple[int, ...] = (32, 32, 32, 32),
    cnn_strides: Tuple[int, ...] = (2, 1, 1, 1),
    cnn_padding: str = 'VALID',
    dropout_rate: float = None,
    decay_steps: int = None,
    warmup_steps: int = 0,
) -> NoisePolicyTrainState:
    """
    Create a stochastic noise policy network.
    
    Args:
        rng: JAX random key
        observations: Sample observation for initialization
        encoder_type: Type of encoder (resnet_34_v1, impala, etc.)
        encoder_norm: Normalization type (group, batch, none)
        hidden_dims: Hidden layer dimensions for policy head
        latent_dim: Latent dimension for encoder bottleneck
        use_bottleneck: Whether to use bottleneck layer
        use_spatial_softmax: Whether to use spatial softmax
        softmax_temperature: Temperature for spatial softmax (-1 for learnable)
        tanh_distribution: Use TanhNormal distribution vs Normal
        constrained_policy: Use constrained policy (bounds on mean/std)
        std_init_scale: Initialization scale for std
        action_magnitude: Action magnitude for tanh distribution
        noise_policy_lr: Learning rate
        cnn_features: CNN feature dimensions (only used for 'small' encoder)
        cnn_strides: CNN strides (only used for 'small' encoder)
        cnn_padding: CNN padding (only used for 'small' encoder)
        dropout_rate: Dropout rate for policy head
        decay_steps: Steps for cosine decay schedule (None for constant lr)
        warmup_steps: Number of warmup steps for the schedule
    
    Returns:
        NoisePolicyTrainState: Initialized training state
    """
    # Action dimension for Pi0 noise: 32
    action_dim = 32
    
    # Create encoder
    if encoder_type == 'small':
        encoder_def = jaxrl2.networks.encoders.networks.Encoder(
            cnn_features, cnn_strides, cnn_padding
        )
    elif encoder_type == 'impala':
        print('Using Impala encoder')
        encoder_def = ImpalaEncoder()
    elif encoder_type == 'impala_small':
        print('Using small Impala encoder')
        encoder_def = SmallerImpalaEncoder()
    elif encoder_type == 'resnet_small':
        encoder_def = ResNetSmall(
            norm=encoder_norm,
            use_spatial_softmax=use_spatial_softmax,
            softmax_temperature=softmax_temperature
        )
    elif encoder_type == 'resnet_18_v1':
        encoder_def = ResNet18(
            norm=encoder_norm,
            use_spatial_softmax=use_spatial_softmax,
            softmax_temperature=softmax_temperature
        )
    elif encoder_type == 'resnet_34_v1':
        encoder_def = ResNet34(
            norm=encoder_norm,
            use_spatial_softmax=use_spatial_softmax,
            softmax_temperature=softmax_temperature
        )
    elif encoder_type == 'resnet_small_v2':
        encoder_def = ResNetV2Encoder(stage_sizes=(1, 1, 1, 1), norm=encoder_norm)
    elif encoder_type == 'resnet_18_v2':
        encoder_def = ResNetV2Encoder(stage_sizes=(2, 2, 2, 2), norm=encoder_norm)
    elif encoder_type == 'resnet_34_v2':
        encoder_def = ResNetV2Encoder(stage_sizes=(3, 4, 6, 3), norm=encoder_norm)
    else:
        raise ValueError(f'Unknown encoder type: {encoder_type}')
    
    # Create policy head
    if tanh_distribution:
        policy_def = LearnedStdTanhNormalPolicy(
            hidden_dims,
            action_dim,
            dropout_rate=dropout_rate,
            low=-action_magnitude,
            high=action_magnitude
        )
    else:
        if constrained_policy:
            print(f"Using constrained normal policy with std_init_scale={std_init_scale}")
            policy_def = LearnedStdConstrainedNormalPolicy(
                hidden_dims,
                action_dim,
                dropout_rate=dropout_rate,
                std_init_scale=std_init_scale
            )
        else:
            print("Using normal policy")
            policy_def = LearnedStdNormalPolicy(
                hidden_dims,
                action_dim,
                dropout_rate=dropout_rate
            )
    
    # Combine encoder and policy head
    noise_policy_def = PixelMultiplexer(
        encoder=encoder_def,
        network=policy_def,
        latent_dim=latent_dim,
        use_bottleneck=use_bottleneck
    )
    
    print("Noise policy architecture:")
    print(noise_policy_def)
    
    # Initialize parameters
    policy_init = noise_policy_def.init(rng, observations)
    policy_params = policy_init['params']
    policy_batch_stats = policy_init.get('batch_stats', None)
    
    # Create optimizer
    if decay_steps is not None:
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=1e-10,
            peak_value=noise_policy_lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=1e-10,
        )
    else:
        lr_schedule = noise_policy_lr
    
    # Create training state
    policy_state = NoisePolicyTrainState.create(
        apply_fn=noise_policy_def.apply,
        params=policy_params,
        tx=optax.adam(learning_rate=lr_schedule),
        batch_stats=policy_batch_stats
    )
    
    return policy_state
