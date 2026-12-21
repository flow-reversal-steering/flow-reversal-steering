#!/bin/bash

# Sweep values for num_offline_successes
SUCCESS_LEVELS=(1 2 4 8 16 50)
TASK_ID=58
WANDB_PROJECT="dsrl_offline_sweeps_task58"

for N in "${SUCCESS_LEVELS[@]}"
do
    JOB_NAME="dsrl_na_t58_N${N}"
    
    echo "Submitting job for num_offline_successes=$N"
    
    sbatch <<EOT
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --output=logs/${JOB_NAME}_%j.out
#SBATCH --error=logs/${JOB_NAME}_%j.err
#SBATCH --time=48:00:00

# Set environment
export OPENPI_DATA_HOME=..
export PYTHONPATH=$(pwd):${PYTHONPATH}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

# Ensure logs directory exists
mkdir -p logs

# Run from dsrl_pi0 directory using uv
cd dsrl_pi0
uv run python3 -m examples.train_sim_offline \
    --task_id ${TASK_ID} \
    --num_offline_successes ${N} \
    --offline_data_dir ../gathered_dsrl_trajectories \
    --wandb_project ${WANDB_PROJECT} \
    --prefix ${JOB_NAME} \
    --exp_dir ../logs_offline_sweeps
EOT

done
