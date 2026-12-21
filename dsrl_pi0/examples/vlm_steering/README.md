# VLM Steering: Two-Env Server/Client Setup

Interactive harnesses for Flow Reversal Steering (FRS) on LIBERO. See [docs/FRS.md](../../docs/FRS.md) for the full guide.

## Architecture

- **openpi env** (`.venv`, Python 3.11): runs π₀ policy server (`scripts/serve_policy.py`)
- **env_libero env** (Python 3.8): runs LIBERO environment + steering client

Shell scripts in `shell/` start both automatically.

## Setup

From repo root:

```bash
# Base server env (python 3.11)
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# LIBERO client env (python 3.8)
uv venv --python 3.8 env_libero
source env_libero/bin/activate
uv pip install --no-build-isolation -r examples/libero/requirements.txt
uv pip install --no-build-isolation -r third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
deactivate
```

## Representative runs

### VLM steering (displayed)

```bash
export OPENPI_ROOT=/path/to/openpi
export GEMINI_API_KEY=...   # or use local vLLM (default)

bash dsrl_pi0/examples/vlm_steering/shell/run_displayed_task58.sh
bash dsrl_pi0/examples/vlm_steering/shell/run_displayed_task58.sh environment.task_id=49 client=gemini
```

### Human steering

```bash
# Interactive: human approves each VLM suggestion
bash dsrl_pi0/examples/vlm_steering/shell/run_interactive_task58.sh

# Manual: type steering text at stdin (no VLM)
bash dsrl_pi0/examples/vlm_steering/shell/run_manual_task58.sh
```

### DSBC (VLM collect → BC → optional RL)

```bash
bash dsrl_pi0/examples/vlm_steering/shell/run_inversion_qwen_dsbc.sh
```

Requires local vLLM with Qwen3-VL. Key knobs: `STEERING_SUCCESSES`, `DSBC_STEPS`, `BC_WEIGHT`.

## Unified Python entrypoint

```bash
source env_libero/bin/activate
cd dsrl_pi0

# VLM steering
python -m examples.vlm_steering.run script=displayed environment.task_id=1

# Human interactive
python -m examples.vlm_steering.run script=interactive client=gemini

# Human manual (typed steering)
python -m examples.vlm_steering.run script=manual prompt=verb_coords_one_stage
```

## Override checkpoint

```bash
bash dsrl_pi0/examples/vlm_steering/shell/run_displayed_task58.sh \
  script.checkpoint_config=pi05_libero \
  script.checkpoint_dir=gs://openpi-assets/checkpoints/pi05_libero
```

Environment variables: `OPENPI_ROOT`, `OPENPI_ENV`, `LIBERO_CLIENT_ENV`, `POLICY_GPU`, `VLM_MODEL`, `GEMINI_API_KEY`.
