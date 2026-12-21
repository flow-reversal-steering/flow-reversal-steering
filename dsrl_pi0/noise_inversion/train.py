"""Main training script for noise policy inversion."""
import warnings
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

def _ignore_deprecation_warning(message, category, filename, lineno, file=None, line=None):
    if category is DeprecationWarning:
        return
    return warnings._showwarning_orig(message, category, filename, lineno, file, line)

warnings._showwarning_orig = warnings.showwarning
warnings.showwarning = _ignore_deprecation_warning
warnings.simplefilter("ignore", DeprecationWarning)

import argparse
import collections
import dataclasses
import logging
import pathlib
import pickle
import json

import jax
import jax.numpy as jnp
import numpy as np
import wandb
import tqdm
import optax

# OpenPI imports
from openpi.models import pi0_config
from openpi.models import pi0 as pi0_module
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from openpi.shared import download

# Noise inversion imports
from dsrl_pi0.noise_inversion.config import NoiseInversionConfig
from dsrl_pi0.noise_inversion.noise_policy import create_noise_policy
from dsrl_pi0.noise_inversion.data_loader import create_data_loader
from dsrl_pi0.noise_inversion.train_step import create_train_step, create_eval_step

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)


def load_pi0_model(config: openpi_config.TrainConfig, checkpoint_path: str):
    """Load frozen Pi0 model from checkpoint."""
    logger.info(f"Loading Pi0 model from {checkpoint_path}")
    checkpoint_dir = pathlib.Path(checkpoint_path)
    if not checkpoint_dir.exists():
        checkpoint_dir = download.maybe_download(checkpoint_path)

    model = policy_config.create_trained_policy(config, checkpoint_dir)
    return model


def init_wandb(config: NoiseInversionConfig, resume: bool = False):
    """Initialize wandb logging."""
    if not config.wandb_enabled:
        wandb.init(mode="disabled")
        return
    
    # Simple init
    wandb.init(
        name=config.exp_name,
        config=dataclasses.asdict(config),
        project=config.wandb_project,
        entity=config.wandb_entity
    )
    
    # Create checkpoint dir
    config.checkpoint_dir = config.checkpoint_dir / wandb.run.name
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Checkpoints will be saved to: {config.checkpoint_dir}")


def save_checkpoint(checkpoint_dir: pathlib.Path, state, config: NoiseInversionConfig):
    """Save checkpoint."""
    step = state.step
    ckpt_dir = checkpoint_dir / f"step_{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    state_dict = {
        'params': state.params,
        'opt_state': state.opt_state,
        'batch_stats': state.batch_stats,
        'step': step,
        'config': config,
    }
    
    with open(ckpt_dir / "noise_policy_state.pkl", 'wb') as f:
        pickle.dump(state_dict, f)
    
    logger.info(f"Saved checkpoint to {ckpt_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train noise policy for Pi0")
    parser.add_argument("--dataset_repo_id", type=str, required=True, help="HuggingFace dataset repository ID")
    parser.add_argument("--pi0_checkpoint", type=str, required=True, help="Path to Pi0 checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default="noise_inversion_checkpoints", help="Checkpoint directory")
    
    # Network architecture
    parser.add_argument("--encoder_type", type=str, default="resnet_34_v1", help="Encoder type")
    parser.add_argument("--encoder_norm", type=str, default="group", help="Encoder normalization")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[128, 128, 128], help="Hidden layer dimensions")
    parser.add_argument("--latent_dim", type=int, default=50, help="Latent dimension")
    parser.add_argument("--use_bottleneck", type=int, default=1, help="Use bottleneck")
    parser.add_argument("--use_spatial_softmax", type=int, default=1, help="Use spatial softmax")
    parser.add_argument("--softmax_temperature", type=float, default=-1, help="Softmax temperature")
    
    # Policy distribution
    parser.add_argument("--tanh_distribution", type=int, default=1, help="Use tanh distribution")
    parser.add_argument("--constrained_policy", type=int, default=1, help="Use constrained policy")
    parser.add_argument("--std_init_scale", type=float, default=1e-2, help="Std initialization scale")
    parser.add_argument("--action_magnitude", type=float, default=1.0, help="Action magnitude")
    
    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--num_train_steps", type=int, default=8000, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=500, help="Warmup steps")
    
    # Regularization
    parser.add_argument("--beta", type=float, default=0.001, help="KL penalty coefficient")
    
    # Sampling
    parser.add_argument("--num_sampling_steps", type=int, default=10, help="Steps for training sampler")
    
    # Logging
    parser.add_argument("--log_interval", type=int, default=10, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=1000, help="Checkpoint save interval")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation interval")
    
    # Wandb
    parser.add_argument("--wandb_project", type=str, default="noise_inversion", help="Wandb project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity")
    parser.add_argument("--exp_name", type=str, default="noise-inv-run", help="Experiment name")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb")
    
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Data splits
    parser.add_argument("--split_train", type=str, default="train", help="Train split name")
    parser.add_argument("--split_val", type=str, default="val", help="Val split name")
    parser.add_argument("--val_noop", action="store_true", help="Skip validation")
    
    # Environment
    parser.add_argument("--env", type=str, default="libero", help="Environment type")

    args = parser.parse_args()
    
    # Create NoiseInversionConfig
    noise_config = NoiseInversionConfig(
        dataset_repo_id=args.dataset_repo_id,
        pi0_checkpoint=args.pi0_checkpoint,
        checkpoint_dir=pathlib.Path(args.checkpoint_dir),
        encoder_type=args.encoder_type,
        encoder_norm=args.encoder_norm,
        hidden_dims=tuple(args.hidden_dims),
        latent_dim=args.latent_dim,
        use_bottleneck=bool(args.use_bottleneck),
        use_spatial_softmax=bool(args.use_spatial_softmax),
        softmax_temperature=args.softmax_temperature,
        tanh_distribution=bool(args.tanh_distribution),
        constrained_policy=bool(args.constrained_policy),
        std_init_scale=args.std_init_scale,
        action_magnitude=args.action_magnitude,
        noise_policy_lr=args.lr,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        warmup_steps=args.warmup_steps,
        beta=args.beta,
        num_sampling_steps=args.num_sampling_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        eval_interval=args.eval_interval,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        exp_name=args.exp_name,
        wandb_enabled=not args.no_wandb,
        seed=args.seed,
        split_train=args.split_train,
        split_val=args.split_val,
        val_noop=args.val_noop,
        env=args.env,
    )
    
    # Standard OpenPI config for Pi0
    if noise_config.env == "libero":
        pi0_cfg = openpi_config.get_config("pi0_libero_90")
    elif noise_config.env == "aloha_sim":
        pi0_cfg = openpi_config.get_config("pi0_aloha_sim")
    else:
        raise ValueError(f"Unknown environment: {noise_config.env}")
    
    # JAX Cache
    import etils.epath as epath
    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    # Update config with dataset
    pi0_cfg = dataclasses.replace(
        pi0_cfg,
        batch_size=noise_config.batch_size,
        seed=noise_config.seed,
        data=dataclasses.replace(pi0_cfg.data, repo_id=noise_config.dataset_repo_id)
    )

    init_wandb(noise_config)

    # 1. Load Pi0 Model
    pi0_model = load_pi0_model(pi0_cfg, noise_config.pi0_checkpoint)
    logger.info("Loaded Pi0 model")

    # 2. Create Noise Policy
    # Get sample observation for initialization
    s = "train" if noise_config.val_noop else "all"
    temp_loaders = create_data_loader(
        pi0_cfg,
        shuffle=False,
        split=s,
        split_train=noise_config.split_train,
        split_val=noise_config.split_val,
    )
    
    if not noise_config.val_noop:
        temp_loader = temp_loaders["train"]
    else:
        temp_loader = temp_loaders
    
    sample_batch = next(iter(temp_loader))
    # Use noise_obs for noise policy (dict with 'pixels' and optionally 'state')
    sample_noise_obs = sample_batch["noise_obs"]
    logger.info(f"Sample noise_obs keys: {sample_noise_obs.keys()}")
    logger.info(f"Sample pixels shape: {sample_noise_obs['pixels'].shape}")
    if 'state' in sample_noise_obs:
        logger.info(f"Sample state shape: {sample_noise_obs['state'].shape}")
    
    rng = jax.random.PRNGKey(noise_config.seed)
    rng, policy_rng = jax.random.split(rng)
    
    noise_policy_state = create_noise_policy(
        rng=policy_rng,
        observations=sample_noise_obs,  # Use noise_obs dict, not Pi0 Observation
        encoder_type=noise_config.encoder_type,
        encoder_norm=noise_config.encoder_norm,
        hidden_dims=noise_config.hidden_dims,
        latent_dim=noise_config.latent_dim,
        use_bottleneck=noise_config.use_bottleneck,
        use_spatial_softmax=noise_config.use_spatial_softmax,
        softmax_temperature=noise_config.softmax_temperature,
        tanh_distribution=noise_config.tanh_distribution,
        constrained_policy=noise_config.constrained_policy,
        std_init_scale=noise_config.std_init_scale,
        action_magnitude=noise_config.action_magnitude,
        noise_policy_lr=noise_config.noise_policy_lr,
        decay_steps=noise_config.num_train_steps,
        warmup_steps=noise_config.warmup_steps,
    )
    logger.info("Created noise policy")
    
    # 3. Data
    loaders = create_data_loader(
        pi0_cfg,
        shuffle=True,
        split=s,
        split_train=noise_config.split_train,
        split_val=noise_config.split_val,
    )
    
    if not noise_config.val_noop:
        train_loader = loaders["train"]
        train_iter = iter(train_loader)
        val_loader = loaders["val"]
        val_iter = iter(val_loader)
    else:
        train_iter = iter(loaders)

    # 4. Step Functions
    train_step_fn = create_train_step(pi0_model, noise_config)
    if not noise_config.val_noop:
        eval_step_fn = create_eval_step(pi0_model, noise_config)
    
    # 5. Training Loop
    logger.info("Starting training...")
    metrics_buffer = collections.deque(maxlen=100)
    
    for step in tqdm.tqdm(range(noise_config.num_train_steps), desc="Training"):
        try:
            batch = next(train_iter)
        except StopIteration:
            # Recreate iterator
            loaders = create_data_loader(
                pi0_cfg, shuffle=True, split="train",
                split_train=noise_config.split_train,
                split_val=noise_config.split_val,
            )
            if not noise_config.val_noop:
                train_loader = loaders["train"]
            else:
                train_loader = loaders
            train_iter = iter(train_loader)
            batch = next(train_iter)
            
        rng, step_rng = jax.random.split(rng)
        noise_policy_state, info = train_step_fn(noise_policy_state, batch, step_rng)
        
        metrics_buffer.append(info)
        
        if (step + 1) % noise_config.log_interval == 0:
            avg_metrics = {
                f"train/{k}": float(jnp.mean(jnp.stack([m[k] for m in metrics_buffer])))
                for k in metrics_buffer[0].keys()
            }
            wandb.log(avg_metrics, step=step)
            
        if not noise_config.val_noop and (step + 1) % noise_config.eval_interval == 0:
            # Simple single batch eval
            try:
                eval_batch = next(val_iter)
            except StopIteration:
                val_iter = iter(val_loader)
                eval_batch = next(val_iter)
            
            rng, eval_rng = jax.random.split(rng)
            eval_metrics = eval_step_fn(noise_policy_state, eval_batch, eval_rng)
            eval_metrics = {f"eval/{k}": float(v) for k, v in eval_metrics.items()}
            wandb.log(eval_metrics, step=step)
            
        if (step + 1) % noise_config.save_interval == 0:
            save_checkpoint(noise_config.checkpoint_dir, noise_policy_state, noise_config)
             
    # Final checkpoint
    save_checkpoint(noise_config.checkpoint_dir, noise_policy_state, noise_config)
    wandb.finish()
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
