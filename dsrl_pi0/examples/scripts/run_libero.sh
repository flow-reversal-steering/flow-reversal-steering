#!/bin/bash

cd dsrl_pi0
echo $PWD

if [ "$#" -ne 5 ]; then
	echo "Usage: $0 EXPERIMENT CUDA_VISIBLE BETA TANH_FLAG INIT_SCALE"
	exit 1
fi

# NOTE: CHANGED QUERY_FREQ from 20 to 5
EXPERIMENT=$1
CUDA=$2
BETA=$3
TANH_DISTRIBUTION=$4
INIT_SCALE=$5
proj_name=DSRL_pi0_Libero_WAIT_constrain_scaled

export CUDA_VISIBLE_DEVICES=$CUDA
export DISPLAY=:0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl  
export MUJOCO_EGL_DEVICE_ID=$CUDA

export OPENPI_DATA_HOME=.. # NOTE: new location
export EXP=./logs/$proj_name; 
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# TODO: does not work, multi-grad step set to 10 from 20
# pip install mujoco==3.3.1

python3 -m examples.launch_train_sim \
--algorithm pixel_sac \
--env libero \
--prefix dsrl_${EXPERIMENT}_pi0_libero \
--suffix beta_${BETA}_tanh_${TANH_DISTRIBUTION} \
--wandb_project ${proj_name} \
--batch_size 256 \
--discount 0.999 \
--seed 7 \
--max_steps 500000  \
--eval_interval 10000 \
--log_interval 500 \
--eval_episodes 50 \
--multi_grad_step 10 \
--start_online_updates 500 \
--resize_image 64 \
--action_magnitude 1.0 \
--query_freq 5 \
--hidden_dims 128 \
--task_id $EXPERIMENT \
--beta $BETA \
--tanh_distribution $TANH_DISTRIBUTION \
--std_init_scale $INIT_SCALE
