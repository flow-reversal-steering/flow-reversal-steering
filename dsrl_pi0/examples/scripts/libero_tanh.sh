#!/bin/bash

# Usage: ./dsrl_pi0/examples/scripts/libero_tanh.sh <TASK_ID_1> <TASK_ID_2> ...
# Example: ./dsrl_pi0/examples/scripts/libero_tanh.sh 73 42 15 10 12

if [ $# -eq 0 ]; then
    echo "Usage: $0 <TASK_ID_1> [TASK_ID_2] ... [TASK_ID_N]"
    echo "Example: $0 73 42 15 10 12"
    exit 1
fi

# Store all task IDs
TASK_IDS=("$@")

# Ensure we are in the dsrl_pi0 directory
if [ -d "dsrl_pi0" ]; then
    echo "Changing directory to dsrl_pi0"
    cd dsrl_pi0
fi

echo "Current Directory: $PWD"

# Configuration
# Train 5 tasks at a time on separate GPUs
GPUS=(0 1 2 3 4)
BATCH_SIZE=${#GPUS[@]}

# Fixed parameters requested by user
# beta doesn't matter because tanh_distribution=1
BETA=0.1 
TANH_DISTRIBUTION=1
INIT_SCALE=0.01
UTD=20
PROJ_NAME="DSRL_pi0_Libero_original"

# Environment Setup
export DISPLAY=:0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=..
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Set EXP directory for logs
export EXP=./logs/$PROJ_NAME

echo "=========================================="
echo "DSRL Consensus Training Loop (Tanh)"
echo "=========================================="
echo "Task IDs: ${TASK_IDS[*]}"
echo "GPUs Available: ${GPUS[*]}"
echo "Batch Size: $BATCH_SIZE"
echo "Tanh Distribution: $TANH_DISTRIBUTION"
echo "Project Name: $PROJ_NAME"
echo "Log Directory: $EXP"
echo "=========================================="
echo ""

# Create log dir if it doesn't exist
mkdir -p "$EXP"

# Loop through tasks in batches
TOTAL_TASKS=${#TASK_IDS[@]}

for ((i=0; i<TOTAL_TASKS; i+=BATCH_SIZE)); do
    # Extract current batch of tasks
    BATCH_TASKS=("${TASK_IDS[@]:i:BATCH_SIZE}")
    
    echo "=========================================="
    echo "Starting Batch $((i/BATCH_SIZE + 1))"
    echo "Tasks in this batch: ${BATCH_TASKS[*]}"
    echo "=========================================="
    
    PIDS=()
    
    for ((j=0; j<${#BATCH_TASKS[@]}; j++)); do
        TASK_ID=${BATCH_TASKS[j]}
        # Assign GPU based on index within the batch
        GPU_ID=${GPUS[j]}
        
        # Define Experiment Name vars similar to original script
        EXPERIMENT=$TASK_ID
        
        echo "  [GPU $GPU_ID] Launching Task ID: $TASK_ID"
        
        # Export GPU specific env var for this sub-process
        (
            export MUJOCO_EGL_DEVICE_ID=$GPU_ID
            export CUDA_VISIBLE_DEVICES=$GPU_ID
            
            # NOTE: We run in background
            python3 -m examples.launch_train_sim \
                --algorithm pixel_sac \
                --env libero \
                --prefix dsrl_${EXPERIMENT}_pi0_libero \
                --suffix tanh_${TANH_DISTRIBUTION}_scale_${INIT_SCALE}_utd_${UTD} \
                --wandb_project ${PROJ_NAME} \
                --batch_size 256 \
                --discount 0.999 \
                --seed 7 \
                --max_steps 600000 \
                --eval_interval 50000 \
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
                > "${EXP}/task_${TASK_ID}_gpu_${GPU_ID}.log" 2>&1
        ) &
        
        # Store PID
        PIDS+=($!)
    done
    
    #echo ""
    #echo "Waiting for batch to complete (PIDs: ${PIDS[*]})..."
    
    # Wait for all processes in this batch
    #for pid in "${PIDS[@]}"; do
    #    wait $pid
    #done
    
    #echo "Batch completed successfully."
    echo ""
done

echo "=========================================="
echo "ALL DSRL TRAIN LOOPS COMPLETED"
echo "=========================================="
