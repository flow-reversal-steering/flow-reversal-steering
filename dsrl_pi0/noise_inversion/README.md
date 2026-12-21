# Noise Policy Inversion

Train stochastic noise policies for Pi0 using flow matching loss.

## Overview

Noise policy inversion learns a CNN-based stochastic policy that predicts noise vectors for Pi0's flow matching model. Instead of learning prompt embeddings (like textual inversion), we directly learn a policy network that maps observations to noise distributions.

**Key Features:**
- Stochastic policy using reparameterization trick for gradient flow
- Reuses pixel SAC actor architecture (ResNet encoders + learned std policies)
- KL regularization to standard normal distribution
- MSE loss using differentiable Pi0 sampling loop
- Supports multiple encoder types and policy distributions

## Architecture

```
Observation (images + states)
    ↓
CNN Encoder (ResNet34, Impala, etc.)
    ↓
Latent Representation
    ↓
Policy Head (MLP → mean, std)
    ↓
Stochastic Distribution (Normal or TanhNormal)
    ↓ [sample using reparameterization]
Pi0 Differentiable Sampler (e.g., 10 steps)
    ↓
Predicted Actions
    ↓
MSE Loss against Expert Actions
```

## Installation

This module is part of `dsrl_pi0`. Ensure you have the following dependencies:

```bash
# Install dsrl_pi0 and openpi
pip install -e /path/to/dsrl_pi0
pip install -e /path/to/openpi

# Install lerobot for dataset loading
pip install lerobot
```

## Usage

### Basic Training

```bash
python -m dsrl_pi0.noise_inversion.train \
    --dataset_repo_id "lerobot/libero_spatial" \
    --pi0_checkpoint "s3://openpi-assets/checkpoints/pi0_libero" \
    --batch_size 16 \
    --num_train_steps 8000 \
    --lr 1e-3 \
    --wandb_project "noise_inversion" \
    --exp_name "libero_spatial_baseline"
```

### With KL Regularization

```bash
python -m dsrl_pi0.noise_inversion.train \
    --dataset_repo_id "lerobot/libero_spatial" \
    --pi0_checkpoint "s3://openpi-assets/checkpoints/pi0_libero" \
    --beta 0.1 \
    --exp_name "libero_spatial_kl0.1"
```

### Different Encoder Types

```bash
# ResNet-18
python -m dsrl_pi0.noise_inversion.train \
    --encoder_type resnet_18_v1 \
    --dataset_repo_id "lerobot/libero_spatial" \
    --pi0_checkpoint "s3://openpi-assets/checkpoints/pi0_libero"

# Impala
python -m dsrl_pi0.noise_inversion.train \
    --encoder_type impala \
    --dataset_repo_id "lerobot/libero_spatial" \
    --pi0_checkpoint "s3://openpi-assets/checkpoints/pi0_libero"
```

### Custom Architecture

```bash
python -m dsrl_pi0.noise_inversion.train \
    --dataset_repo_id "lerobot/libero_spatial" \
    --pi0_checkpoint "s3://openpi-assets/checkpoints/pi0_libero" \
    --encoder_type resnet_34_v1 \
    --hidden_dims 256 256 256 \
    --latent_dim 100 \
    --std_init_scale 0.01 \
    --tanh_distribution 1
```

## Arguments

### Required
- `--dataset_repo_id`: HuggingFace dataset repository ID (e.g., "lerobot/libero_spatial")
- `--pi0_checkpoint`: Path or S3 URI to frozen Pi0 checkpoint

### Network Architecture
- `--encoder_type`: CNN encoder type (default: "resnet_34_v1")
  - Options: `resnet_18_v1`, `resnet_34_v1`, `resnet_small`, `impala`, `impala_small`
- `--encoder_norm`: Normalization type (default: "group")
- `--hidden_dims`: Hidden layer dimensions (default: 128 128 128)
- `--latent_dim`: Latent dimension for bottleneck (default: 50)
- `--use_spatial_softmax`: Use spatial softmax (default: 1)

### Policy Distribution
- `--tanh_distribution`: Use TanhNormal vs Normal (default: 1)
- `--constrained_policy`: Constrain mean/std ranges (default: 1)
- `--std_init_scale`: Std initialization scale (default: 0.01)
- `--action_magnitude`: Action magnitude for tanh distribution (default: 1.0)

### Training
- `--batch_size`: Batch size (default: 16)
- `--num_train_steps`: Number of training steps (default: 8000)
- `--lr`: Learning rate (default: 1e-3)
- `--beta`: KL penalty coefficient (default: 0.0)
- `--num_sampling_steps`: Steps for training sampler (default: 10)

### Logging
- `--log_interval`: Steps between logging (default: 10)
- `--save_interval`: Steps between checkpoints (default: 1000)
- `--eval_interval`: Steps between evaluation (default: 100)
- `--wandb_project`: Wandb project name (default: "noise_inversion")
- `--no_wandb`: Disable wandb logging

## How It Works

### Reparameterization Trick

The key to training stochastic policies is the **reparameterization trick**:

```python
# ===== BEGIN REPAR =====
# 1. Forward pass: get distribution over noise
dist = noise_policy(observation)  # Returns Distrax distribution

# 2. Sample using reparameterization
# epsilon ~ N(0, I)
# noise = mean + std * epsilon
sampled_noise, log_prob = dist.sample_and_log_prob(seed=rng)
# ===== END REPAR =====

# 3. Compute predicted actions using differentiable sampler
# Pi0 will run num_sampling_steps of diffusion
predicted_actions = pi0.sample_actions_train(
    observation, 
    noise=sampled_noise,
    num_steps=10
)

# 4. Compute MSE loss
loss = mean_squared_error(predicted_actions, expert_actions)
```

This allows gradients to flow through the sampling operation back to the policy's mean and std parameters.

### KL Regularization

Similar to pixel SAC, we add KL divergence regularization to prevent the policy from deviating too far from a standard normal prior:

```python
prior = Normal(loc=0, scale=1)
kl = dist.kl_divergence(prior)
total_loss = flow_loss + beta * kl^kl_exponent
```

## Differences from Actual Inversion

| Feature | Actual Inversion | Noise Inversion |
|---------|------------------|-----------------|
| What's learned | Prompt embeddings | Noise policy network |
| Architecture | EmbeddingManager | CNN + Policy Head |
| Input | Text prompt | Images + states |
| Output | Modified embeddings | Noise distribution |
| Training | Deterministic | Stochastic (repar trick) |
| Use case | Prompt optimization | Visual policy learning |

## Output

Checkpoints are saved to `<checkpoint_dir>/<wandb_run_name>/step_<N>/`:
- `noise_policy_state.pkl`: Policy parameters, optimizer state, batch stats, config

## Tips

1. **Start with low KL penalty**: Begin with `beta=0.0` and gradually increase if the policy becomes unstable
2. **Monitor entropy**: Check `train/entropy` in wandb to ensure the policy remains stochastic
3. **Compare sampled vs mode**: The eval step computes loss for both sampled actions and mode (mean)
4. **Use cosine decay**: The learning rate automatically uses cosine decay over `num_train_steps`

## Citation

This implementation combines ideas from:
- Textual Inversion (Gal et al., 2022)
- Soft Actor-Critic (Haarnoja et al., 2018)
- Flow Matching for Generative Modeling (Lipman et al., 2023)
