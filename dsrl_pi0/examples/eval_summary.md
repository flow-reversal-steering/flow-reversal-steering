# Evaluation Summary

This document summarizes the current evaluation logic implemented in `dsrl_pi0/examples/eval_sim.py`.

## Supported Experiments

The evaluation script supports checkpoints from the following experiment folders:
- `libero_constrained_schedule_upgrade`
- `libero_constrained_granular_long`
- `libero_constrained_granular_fewer_logs`

## Parameter Determination

The script automatically determines hyperparameters (`beta`, `use_entropy`, etc.) based on the checkpoint path and experiment type.

### 1. Schedule Experiments (`libero_constrained_schedule_upgrade`)

These experiments use a step-based schedule for the `beta` parameter.

- **Beta Schedule**:
    - `0.3` for steps `[0, drop_every)`
    - `0.1` for steps `[drop_every, 2 * drop_every)`
    - `0.03` for steps `[2 * drop_every, 3 * drop_every)`
    - `0.01` for steps `[3 * drop_every, infinity)`
- **Drop Every**: Extracted from path (e.g., `sched_80000`), defaults to `80000`.
- **Step**: Extracted from checkpoint folder name (e.g., `checkpoint210000` -> step 210000).
- **Other Params**:
    - `tanh_distribution`: `False`
    - `use_entropy`: `True`

### 2. Granular Experiments (`libero_constrained_granular_*`)

These experiments use fixed parameters encoded in the folder name.

- **Beta**: Extracted from path (e.g., `beta_0.1`).
- **Use Entropy**: Extracted from path (e.g., `entropy_1` -> `True`).
- **Other Params**:
    - `tanh_distribution`: `False`

## Usage

### Evaluation
```bash
python -m examples.eval_sim /path/to/checkpoint/folder
```

### Serving
```bash
python scripts/serve_dsrl.py --dsrl_dir /path/to/checkpoint/folder ...
```

Both scripts will validate the path and print/log the inferred parameters before running.
