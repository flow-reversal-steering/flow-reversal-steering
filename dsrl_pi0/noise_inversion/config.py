"""Training configuration for noise policy inversion."""
import dataclasses
import pathlib
from typing import Optional


@dataclasses.dataclass
class NoiseInversionConfig:
    """Configuration for training the noise policy."""
    
    # Dataset paths
    dataset_repo_id: str = ""  # HuggingFace dataset repository ID
    
    # Model paths
    pi0_checkpoint: str = ""  # Path to frozen pi0 checkpoint
    
    # Network architecture
    encoder_type: str = "resnet_34_v1"  # Encoder architecture type
    encoder_norm: str = "group"  # Normalization type for encoder
    hidden_dims: tuple = (128, 128, 128)  # Hidden layer dimensions
    latent_dim: int = 50  # Latent dimension for bottleneck
    use_bottleneck: bool = True  # Whether to use bottleneck
    use_spatial_softmax: bool = True  # Whether to use spatial softmax
    softmax_temperature: float = -1  # Softmax temperature (-1 for learnable)
    
    # Policy distribution
    tanh_distribution: bool = True  # Use tanh distribution vs normal
    constrained_policy: bool = True  # Use constrained policy (bounds on mean/std)
    std_init_scale: float = 1e-2  # Initialization scale for std
    action_magnitude: float = 1.0  # Action magnitude for tanh distribution
    
    # Training hyperparameters
    noise_policy_lr: float = 1e-3  # Learning rate for noise policy
    batch_size: int = 16  # Batch size
    num_train_steps: int = 8000  # Number of training steps
    warmup_steps: int = 500  # Warmup steps for learning rate schedule
    seed: int = 42  # Random seed
    
    # Regularization
    beta: float = 0.0  # KL divergence penalty coefficient (relative to standard normal)

    # Sampling
    num_sampling_steps: int = 10  # Number of diffusion steps for training sampler
    
    # CNN architecture
    cnn_features: tuple = (32, 32, 32, 32)  # CNN feature dimensions
    cnn_strides: tuple = (2, 1, 1, 1)  # CNN strides
    cnn_padding: str = 'VALID'  # CNN padding
    
    # Multi-camera support
    num_cameras: int = 1  # Number of cameras
    
    # Logging and checkpointing
    log_interval: int = 10  # Logging interval
    save_interval: int = 1000  # Checkpoint save interval
    eval_interval: int = 100  # Evaluation interval
    checkpoint_dir: pathlib.Path = pathlib.Path("noise_inversion_checkpoints")  # Checkpoint directory
    
    # Wandb config
    wandb_enabled: bool = True  # Enable wandb logging
    wandb_project: str = "noise_inversion"  # Wandb project name
    wandb_entity: Optional[str] = None  # Wandb entity
    exp_name: str = "noise_inv_run"  # Experiment name
    
    # Data splits
    split_train: str = "train"  # Train split name
    split_val: str = "val"  # Val split name
    val_noop: bool = False  # Skip validation (only use train split)
    
    # Environment (for Pi0 model config)
    env: str = "libero"  # Environment type (libero, aloha_sim, etc.)
    
    def __post_init__(self):
        """Convert string paths to pathlib.Path objects."""
        if isinstance(self.checkpoint_dir, str):
            self.checkpoint_dir = pathlib.Path(self.checkpoint_dir)
