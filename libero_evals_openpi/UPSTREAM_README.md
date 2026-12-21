# VLM steering evals

For steering, use a VLA that was **not** trained on the split you are testing (cross-split generalization).

Run from `scripts/eval` with the OpenPi venv active (same as the quickstart below).

Note that you can specify which task IDs to consider by changing `split_task_ids` in `libero_vlm_steering_evals_minimal.py`. Also, set CLI `--debug True` to view the images being sent to Gemini as they are sent.

### π₀.₅ LIBERO on `libero_90` (trained on libero-not-90 only)

```bash
CUDA_VISIBLE_DEVICES=0 uv run libero_vlm_steering_evals_minimal.py --model_family "pi05_libero" \
    --pretrained_checkpoint "/path/to/pi05_libero" \
    --task_suite_name "libero_90" --parallel_processes 0 --total_splits 1 \
    --flip_horizontally True \
    --prompt_settings "andy_prompt_hint_action_amount" \
    --run_id_note "<name of run>"
```

### π₀.₅ DROID→LIBERO full finetune on another split (trained on libero-90 only)

Uses `full_chunk_len 15` (not the default of 10) for noise generation. Note that it also does not flip, while base pi0.5-libero does.

```bash
CUDA_VISIBLE_DEVICES=0 uv run libero_vlm_steering_evals_minimal.py --model_family "pi05_droid_libero_fullfinetune" \
    --pretrained_checkpoint "/path/to/arhan_pi05_libero_90" \
    --task_suite_name "libero_spatial" --parallel_processes 0 --total_splits 1 \
    --flip_horizontally False --full_chunk_len 15 \
    --prompt_settings "andy_prompt_hint_action_amount_transfer" \
    --run_id_note "<name of run>"
```

## Rollout outputs

By default, rollouts are saved under:

```
scripts/eval/TEMP_outputs/rollouts/<prefix>-<task_suite_name>-<model_family>/
├── videos/   # side-by-side agentview + wrist MP4s
└── traj/     # per-episode .json (VLM chunks) and .npy (states, actions, etc.)
```

- Override the base directory with `--rollout_dir`.
- With an empty `--prefix` (default), the folder name looks like `-libero_90-pi05_libero`.
- `--run_id_note` is appended to the run ID in logs, not the rollout folder name.

## Viewing rollouts (`ViewData.ipynb`)

[`scripts/analysis/ViewData.ipynb`](scripts/analysis/ViewData.ipynb) plays rollout videos with projected VLM motion vectors on the front camera, plus a text panel with task, timestep, vector motion (`fine` / `coords` / `motion_amount`), and VLM reasoning.

1. Open the notebook from `scripts/analysis/` (so relative paths resolve).
2. Run the imports cell, then the visualization-helpers cell (fonts, projection, overlays).
3. Set `data_dir` to your rollout folder, e.g. `TEMP_outputs/rollouts/-libero_90-pi05_libero` (absolute path also works).
4. In the helpers cell, load the camera matrix file that matches your suite, e.g. `libero_90_camera_transform_matrices.npy` under `src/camera_calibration_matrices/`.
5. Run the data-loading cell (picks the first successful episode by default; edit the loop to browse others).
6. Run the playback cell to display the annotated video in the notebook.

Dependencies: `mediapy`, `numpy`, `Pillow` (same stack as the eval scripts). Monospace text uses whatever mono font PIL can find on the system.

# LIBERO Evals (OpenPI)

Evaluate [OpenPI](https://github.com/thewindsofwinter/openpi) π₀.₅ checkpoints on [LIBERO](https://libero-project.github.io/) task suites. This repo wraps the eval script in `scripts/eval/libero_evals_minimal.py` and depends on the `steerable_rl` branch of this repo plus the `will-flow-reversal` branch of OpenPI.

## Quickstart

Copy-paste the block below. Update checkpoint paths (and `CUDA_VISIBLE_DEVICES` if needed). Run setup once, then pick **one** of the two eval commands at the bottom—not both.

```bash
# Install OpenPi with flow reversal
git clone git@github.com:thewindsofwinter/openpi.git
cd openpi
git checkout will-flow-reversal
uv sync --group=rlds
source .venv/bin/activate

# Install this repo
cd ..
git clone git@github.com:verityw/libero_evals_openpi.git
cd libero_evals_openpi
git checkout steerable_rl

# Run the eval script
cd scripts/eval
CUDA_VISIBLE_DEVICES=0 uv run libero_evals_minimal.py --model_family "pi05_libero" \
    --pretrained_checkpoint "/path/to/pi05_libero" \
    --task_suite_name "libero_spatial" --parallel_processes 0 --total_splits 1 --flip_horizontally True

# or

CUDA_VISIBLE_DEVICES=0 uv run libero_evals_minimal.py --model_family "pi05_droid_libero_fullfinetune" \
    --pretrained_checkpoint "/path/to/arhan_pi05_libero_90" \
    --task_suite_name "libero_90" --parallel_processes 0 --total_splits 1 --flip_horizontally False
```

## Prerequisites

- CUDA-capable GPU
- [uv](https://docs.astral.sh/uv/) for Python env management
- SSH access to clone the private forks below (or use HTTPS if you have tokens configured)

## Setup

### 1. OpenPI

```bash
git clone git@github.com:thewindsofwinter/openpi.git
cd openpi
git checkout will-flow-reversal

# RLDS extras required for training/data tooling used by this eval stack
uv sync --group=rlds
source .venv/bin/activate
```

### 2. This repo

From the parent directory of your `openpi` clone:

```bash
cd ..
git clone git@github.com:verityw/libero_evals_openpi.git
cd libero_evals_openpi
git checkout steerable_rl
cd scripts/eval
```

Eval commands below assume you run them from `scripts/eval` with the OpenPI venv still activated (or `uv` resolving the same environment).

## Running evaluations

Logs and rollouts are written under `scripts/eval/TEMP_outputs/` by default.

### π₀.₅ LIBERO (spatial suite)

Base π₀.₅ checkpoint fine-tuned on LIBERO. Use horizontal flip so camera images match training.

```bash
# single-process eval; no task sharding; flip images to match training
CUDA_VISIBLE_DEVICES=0 uv run libero_evals_minimal.py \
    --model_family "pi05_libero" \
    --pretrained_checkpoint "/path/to/pi05_libero" \
    --task_suite_name "libero_spatial" \
    --parallel_processes 0 \
    --total_splits 1 \
    --flip_horizontally True
```

| Flag | Value | Notes |
|------|-------|-------|
| `model_family` | `pi05_libero` | OpenPI config for the LIBERO-finetuned π₀.₅ model |
| `task_suite_name` | `libero_spatial` | 10 spatial-reasoning tasks |
| `parallel_processes` | `0` | Single process; no split workers |
| `total_splits` | `1` | Run all tasks in one job (no sharding) |
| `flip_horizontally` | `True` | Flip agentview + wrist images to match training |

### π₀.₅ DROID → LIBERO full finetune (90-task suite)

Full-finetune checkpoint on the larger LIBERO-90 benchmark. Do **not** flip images for this checkpoint.

```bash
# LIBERO-90 full finetune; no horizontal flip for this checkpoint
uv run libero_evals_minimal.py \
    --model_family "pi05_droid_libero_fullfinetune" \
    --pretrained_checkpoint "/path/to/arhan_pi05_libero_90" \
    --task_suite_name "libero_90" \
    --parallel_processes 0 \
    --total_splits 1 \
    --flip_horizontally False
```

| Flag | Value | Notes |
|------|-------|-------|
| `model_family` | `pi05_droid_libero_fullfinetune` | DROID-pretrained model fully finetuned on LIBERO-90 |
| `task_suite_name` | `libero_90` | 90 tasks across spatial, object, goal, and 10-task suites |
| `flip_horizontally` | `False` | This checkpoint was trained without horizontal flip |

Replace `/path/to/...` with your local checkpoint directories. Set `CUDA_VISIBLE_DEVICES` when you want a specific GPU (as in the spatial example).

## Optional flags

See `GenerateConfig` in `scripts/eval/libero_evals_minimal.py` for the full CLI (e.g. `num_trials_per_task`, `chunk_steps`, `seed`, `split` / `parallel_id` for multi-GPU sharding when `parallel_processes > 0`).
