# libero_evals_openpi experiments

## Baseline launcher

```bash
bash libero_evals_openpi/scripts/run_baselines.sh quick <method>
bash libero_evals_openpi/scripts/run_baselines.sh full <method> [split]
CHECK=1 bash libero_evals_openpi/scripts/run_baselines.sh full <method> [split]
```

The launcher sets the repo Python, LIBERO paths, and EGL devices. `CHECK=1` validates the launch and exits.

| Chart | Methods | Quick tasks | Full split |
|---|---|---|---|
| Zero-shot | base, frs, direct, partial_noise, sample_and_rank | 13, 31, 35, 52 | hard62, spatial, object, goal |
| DSBC | base, frs, dsbc, standard_bc | 13, 31, 35, 52 | easy15 |
| RL | dsrl_frs, dsrl_vanilla, residual | 13, 31, 35, 52 | easy15 and hard10 |
| Hard RL reward | robometer | 13, 31, 35, 52 | hard10 |

Partial noising uses t=0.5 and 5 denoising steps. Sample-and-rank draws 16 chunks and keeps the highest cosine similarity to the VLM reference. Direct executes the decoded VLM action chunk.

Spatial, Object, and Goal use `libero_90_only_expert` (`pi05_droid_libero_fullfinetune`, no horizontal flip). Set `OPENPI_CHECKPOINT_OVERRIDE_LIBERO_90_ONLY_EXPERT` to the π₀.₅ checkpoint trained only on LIBERO-90. The public `pi05_libero` weights are the LIBERO-90 eval policy, not this checkpoint. RoboMeter needs `ROBOMETER_SERVER_URL`.


Experiments are defined under [`conf/`](conf/) and launched via [`launcher/run_eval.py`](launcher/run_eval.py) (`type: base` and `type: vlm_eval`) or [`launcher/run_dsrl_vlm_steering.py`](launcher/run_dsrl_vlm_steering.py) (`type: dsrl_vlm`).

Policy checkpoints are resolved from [`checkpoint_map.json`](checkpoint_map.json) (defaults to public `gs://openpi-assets/checkpoints/pi05_libero`).

Hardware target: one NVIDIA **A6000** or **L40S** on IRIS (`CUDA_VISIBLE_DEVICES`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.55`).

## Paper task splits (LIBERO-90 IDs)

| Split | Task IDs |
|-------|----------|
| DSRL / DSBC easy (15) | 13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81 |
| DSRL hard (10) | 1, 3, 18, 25, 36, 37, 49, 63, 69, 78 |
| Zero-shot also covers | full Spatial / Object / Goal + 62-task hard subset (App. E.1) |

## Debug (fewer tasks; same hyperparameters as the full run)

| Conf | Tasks |
|------|-------|
| [`conf/vlm/debug.yaml`](conf/vlm/debug.yaml) | Spatial `[0,1]`, Object `[0,1]`, Goal `[0,1]`, libero_90 `[0,1]` |
| [`conf/dsrl/easy_debug.yaml`](conf/dsrl/easy_debug.yaml) | easy split `[13, 31]` (same dsrl knobs as `easy.yaml`) |
| [`conf/dsrl/hard_debug.yaml`](conf/dsrl/hard_debug.yaml) | hard split `[1, 3]` (same dsrl knobs as `hard.yaml`) |

## Prompt debug (task 58) + VLM backends

Dumps every VLM prompt/response under `outputs/debug_vlm/<session>/prompts/`.

| Conf | Backend |
|------|---------|
| [`conf/vlm/prompt_debug_task58.yaml`](conf/vlm/prompt_debug_task58.yaml) | Gemini ER 2 |
| [`conf/vlm/prompt_debug_task58_qwen.yaml`](conf/vlm/prompt_debug_task58_qwen.yaml) | `Qwen/Qwen3-VL-8B-Instruct` |
| [`conf/vlm/prompt_debug_task58_cosmos.yaml`](conf/vlm/prompt_debug_task58_cosmos.yaml) | `nvidia/Cosmos-Reason2-8B` |
| [`conf/vlm/prompt_debug_task58_cosmos3.yaml`](conf/vlm/prompt_debug_task58_cosmos3.yaml) | `nvidia/Cosmos3-Nano` Reasoner |

Presets (`vlm.model_preset`): `gemini_er2`, `qwen3_vl_8b`, `cosmos_reason2_8b`, `cosmos3`.

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering DISPLAY=:0
bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh gemini   # or qwen | cosmos | cosmos3
# HEADLESS=1 to keep prompt dumps without the OpenCV/Xserv window
```

Zero-shot base vs steering on the paper easy 15 tasks:

```bash
# Gemini (1 GPU):
export OPENPI_ROOT=/path/to/flow-reversal-steering GEMINI_API_KEY=...
bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh base
bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh steer

# Cosmos3-Nano Reasoner on 2 GPUs â€” Terminal A (GPU 1):
bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
# Terminal B (GPU 0), 4 task-shard workers:
export OPENPI_ROOT=/path/to/flow-reversal-steering CUDA_VISIBLE_DEVICES=0
PARALLEL_PROCESSES=4 VLM_BACKEND=cosmos3 \
  bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh steer

# Sweep cosmos (Reason2) â†’ qwen â†’ cosmos3 on 2 GPUs (serve GPU 1, policyÃ—5 on GPU 0):
bash libero_evals_openpi/scripts/run_easy_15_steer_vlm_backends.sh
```

One-shot IRIS smoke test (interactive or local GPU):

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering GEMINI_API_KEY=...
bash libero_evals_openpi/scripts/run_debug_iris.sh
```

IRIS **iris8** (A4500) via Slurm:

```bash
export GEMINI_API_KEY=...
bash libero_evals_openpi/scripts/slurm/submit_debug_iris8.sh
# or individually:
# sbatch libero_evals_openpi/scripts/slurm/debug_vlm_iris8.sbatch
# sbatch libero_evals_openpi/scripts/slurm/debug_dsrl_easy_iris8.sbatch
# sbatch libero_evals_openpi/scripts/slurm/debug_dsrl_hard_iris8.sbatch
```

## Production configs

| Conf | Type | Description |
|------|------|-------------|
| [`conf/base/libero_90_expert.yaml`](conf/base/libero_90_expert.yaml) | base | Ï€â‚€.â‚… on libero-90 |
| [`conf/vlm/pi05_libero_90_steer_vlm_lift.yaml`](conf/vlm/pi05_libero_90_steer_vlm_lift.yaml) | vlm_eval | VLM lift task set |
| [`conf/base/easy_15_zero_shot.yaml`](conf/base/easy_15_zero_shot.yaml) | base | Ï€â‚€.â‚… zero-shot on paper easy 15 tasks |
| [`conf/vlm/easy_15_zero_shot.yaml`](conf/vlm/easy_15_zero_shot.yaml) | vlm_eval | VLM+FRS zero-shot (Gemini ER 2) |
| [`conf/vlm/easy_15_zero_shot_cosmos.yaml`](conf/vlm/easy_15_zero_shot_cosmos.yaml) | vlm_eval | Same 15 tasks with Cosmos Reason 2 (vLLM) |
| [`conf/vlm/easy_15_zero_shot_cosmos3.yaml`](conf/vlm/easy_15_zero_shot_cosmos3.yaml) | vlm_eval | Same 15 tasks with Cosmos3-Nano Reasoner |
| [`conf/dsrl/easy.yaml`](conf/dsrl/easy.yaml) | dsrl_vlm | Paper 15-task easy DSRL |
| [`conf/dsrl/hard.yaml`](conf/dsrl/hard.yaml) | dsrl_vlm | Paper 10-task hard DSRL |

## How to run

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering
export GEMINI_API_KEY=...
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.55

# Debug (2 tasks / section)
uv run python libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/debug.yaml

uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/easy_debug.yaml

# Full paper splits
uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/easy.yaml

uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/hard.yaml
```

`debug=true` uses 3 trials per task (unless `num_trials_per_task` is set). Easy-15 confs use `num_trials_per_task: 20`. Set `vlm.dump_prompts: true` (all `prompt_debug_task58_*.yaml`) to print and save every VLM prompt/response under `outputs/debug_vlm/<session>/prompts/`.
