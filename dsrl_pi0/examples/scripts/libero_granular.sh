#!/bin/bash

cd dsrl_pi0
echo $PWD

if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
	    echo "Usage: $0 EXPERIMENT_ID CUDA_VISIBLE BETA USE_ENTROPY={0,1} [KL_EXPONENT]"
	    exit 1
fi

# NOTE: CHANGED QUERY_FREQ from 20 to 5
EXPERIMENT=$1
CUDA=$2
BETA=$3
USE_ENTROPY=$4

PROBE_FRACTION=${5-0.6}
KL_EXPONENT=${6:-1}
TANH_DISTRIBUTION=0
INIT_SCALE=0.01
UTD=20
# FREQ=$7
proj_name=libero_constrained_granular_fewer_logs_probe

export CUDA_VISIBLE_DEVICES=$CUDA
export DISPLAY=:0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl  
export MUJOCO_EGL_DEVICE_ID=$CUDA

export OPENPI_DATA_HOME=.. # NOTE: new location
export EXP=./logs/$proj_name; 
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# TODO: does not work
# pip install mujoco==3.3.1

python3 -m examples.launch_train_sim \
--algorithm pixel_sac \
--env libero \
--prefix dsrl_${EXPERIMENT}_pi0_libero \
--suffix beta_${BETA}_entropy_${USE_ENTROPY}_exponent_${KL_EXPONENT}_probe_${PROBE_FRACTION} \
--wandb_project ${proj_name} \
--batch_size 256 \
--discount 0.999 \
--seed 7 \
--max_steps 1000000  \
--eval_interval 40000 \
--log_interval 500 \
--eval_episodes 50 \
--multi_grad_step $UTD \
--start_online_updates 500 \
--resize_image 64 \
--action_magnitude 1.0 \
--query_freq 5 \
--hidden_dims 128 \
--task_id $EXPERIMENT \
--beta $BETA \
--tanh_distribution $TANH_DISTRIBUTION \
--std_init_scale $INIT_SCALE \
--use_entropy $USE_ENTROPY \
--kl_exponent $KL_EXPONENT \
--probe 1 \
--probe_fraction $PROBE_FRACTION
