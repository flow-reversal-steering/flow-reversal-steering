#!/bin/bash

# Base directory for openpi (assumed to be the current directory or parent)
# The original script cd's to dsrl_pi0. We are in openpi root usually.
# Let's assume we run this from openpi root.

cd dsrl_pi0
echo $PWD

if [ "$#" -ne 2 ]; then
	echo "Usage: $0 EXPERIMENT CUDA_VISIBLE"
	echo "Example: $0 10 0"
	exit 1
fi

EXPERIMENT=$1
CUDA=$2

# Constants for residual training
BETA=0.0 # No KL penalty for pure residual RL?
TANH_DISTRIBUTION=1 # Strict squashing to [-1, 1]
INIT_SCALE=0.01
UTD=20

proj_name=Pi0_Residual_Libero

export CUDA_VISIBLE_DEVICES=$CUDA
export DISPLAY=:0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl  
export MUJOCO_EGL_DEVICE_ID=$CUDA

# Set paths
export OPENPI_DATA_HOME=.. # NOTE: new location
export EXP=./logs/$proj_name
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Launch training using examples.launch_train_residual

python3 -m examples.launch_train_residual \
--algorithm pixel_sac \
--env libero \
--prefix residual_${EXPERIMENT}_pi0_libero \
--suffix beta_fixed_residual \
--wandb_project ${proj_name} \
--batch_size 256 \
--discount 0.999 \
--seed 7 \
--max_steps 500000  \
--eval_interval 10000 \
--log_interval 500 \
--eval_episodes 5 \
--multi_grad_step $UTD \
--start_online_updates 500 \
--resize_image 64 \
--action_magnitude 1.0 \
--query_freq 5 \
--hidden_dims 128 \
--task_id $EXPERIMENT \
--beta $BETA \
--tanh_distribution $TANH_DISTRIBUTION \
--std_init_scale $INIT_SCALE
