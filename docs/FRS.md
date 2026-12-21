# Flow Reversal Steering (FRS)

Official code release for [Improving Robotic Generalist Policies via Flow Reversal Steering](https://arxiv.org/abs/2606.13675) (Tang et al., 2026).

FRS steers flow-matching generalist policies (Ï€â‚€ / Ï€â‚€.â‚…) by passing coarse reference actions through the flow model in reverse to find latent noises that map to improved actions. This enables zero-shot steering from humans or vision-language models (VLMs), fast adaptation via **DSBC** (noise-space behavioral cloning), and policy improvement via **DSRL** (diffusion steering via reinforcement learning).

## Core FRS code

| Path | Role |
|------|------|
| [`libero_evals_openpi/src/steerable_rl/steer/frs.py`](../libero_evals_openpi/src/steerable_rl/steer/frs.py) | **FRS primitives**: `reverse_infer_noises`, `denoise_with_noise` |
| [`libero_evals_openpi/src/steerable_rl/steer/harness.py`](../libero_evals_openpi/src/steerable_rl/steer/harness.py) | **`SteeringHarness`**: abstract `query()` + `decode_action()` for FRS |
| [`libero_evals_openpi/src/steerable_rl/steer/harnesses/`](../libero_evals_openpi/src/steerable_rl/steer/harnesses/) | Gemini (paper) + Cosmos single-prompt harnesses |
| [`libero_evals_openpi/src/steerable_rl/steer/pipeline.py`](../libero_evals_openpi/src/steerable_rl/steer/pipeline.py) | Annotate â†’ harness â†’ FRS replan loop |
| [`noise_reversal_examples/`](noise_reversal_examples/) | Notebooks that reverse the flow velocity field |

### Steering harness (any model â†’ action for FRS)

```python
from steerable_rl.steer.harnesses import GeminiPaperHarness, CosmosHarness
from steerable_rl.steer import frs

harness = GeminiPaperHarness()          # paper single prompt + Gemini ER 2
# harness = CosmosHarness(preset="cosmos3")  # same prompt, local vLLM

hint = harness.query(annotated_image, language)
if hint.fine:
    noises = rng.normal(size=(1, H, 32))
else:
    expert = harness.decode_action(hint, policy, action_horizon=H)
    noises = frs.reverse_infer_noises(policy, obs, expert[..., :7], frs_cfg)
actions = frs.denoise_with_noise(policy, obs, noises, frs_cfg, rng=rng)
```

Skeletons: [`examples/frs_harness_gemini.py`](../libero_evals_openpi/examples/frs_harness_gemini.py),
[`examples/frs_harness_cosmos.py`](../libero_evals_openpi/examples/frs_harness_cosmos.py).

## Repository layout

| Path | Description |
|------|-------------|
| [`src/openpi/`](src/openpi/) | Ï€â‚€ / Ï€â‚€.â‚… base models and policy server |
| [`libero_evals_openpi/`](libero_evals_openpi/) | FRS harnesses, YAML eval, DSRL launchers for LIBERO |
| [`dsrl_pi0/`](dsrl_pi0/) | DSRL training, VLM/human steering scripts, DSBC pipeline |
| [`noise_reversal_examples/`](noise_reversal_examples/) | Jupyter notebooks demonstrating flow reversal |

## Installation

Follow the installation section in [README.md](../README.md), then set up the LIBERO client environment for steering:

```bash
# Base openpi env (Python 3.11)
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# LIBERO client env (Python 3.8) â€” required for steering harnesses
uv venv --python 3.8 env_libero
source env_libero/bin/activate
uv pip install --no-build-isolation -r examples/libero/requirements.txt
uv pip install --no-build-isolation -r third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
deactivate

# DSRL dependencies (JAX). transformers and tqdm-loggable are required by the OpenPI trainer imports.
cd dsrl_pi0 && uv sync && uv pip install -r requirements.txt && uv pip install 'transformers==4.53.2' 'tqdm-loggable==0.4.1' && cd ..
```

Set `OPENPI_ROOT` to this repo before running any FRS command:

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering
```

Checkpoints download automatically from `gs://openpi-assets` (cached in `~/.cache/openpi`).

## Quick start: representative configs

### 1. VLM steering (zero-shot)

Paper Gemini prompt (transfer) on LIBERO:

```bash
export GEMINI_API_KEY=...
uv run python libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/easy_15_zero_shot.yaml
# or lift set:
#   --conf libero_evals_openpi/conf/vlm/pi05_libero_90_steer_vlm_lift.yaml
```

Cosmos Reasoner (same paper prompt; serve vLLM on GPU 1 first):

```bash
bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
VLM_BACKEND=cosmos3 bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh steer
```

Interactive / Hydra shells (legacy `dsrl_pi0` path):

```bash
bash dsrl_pi0/examples/vlm_steering/shell/run_displayed_task58.sh \
  environment.task_id=49 client=gemini
```
### 2. Human steering

**Interactive** (human approves each VLM suggestion):

```bash
bash dsrl_pi0/examples/vlm_steering/shell/run_interactive_task58.sh
```

**Manual** (type steering commands at stdin, no VLM):

```bash
bash dsrl_pi0/examples/vlm_steering/shell/run_manual_task58.sh
```

Unified Python entrypoint:

```bash
# VLM steering (displayed)
cd dsrl_pi0 && source ../env_libero/bin/activate
python -m examples.vlm_steering.run script=displayed environment.task_id=1

# Human-typed steering
python -m examples.vlm_steering.run script=manual prompt=verb_coords_one_stage
```

### 3. DSBC (noise-space behavioral cloning)

Collect VLM-steered successes via flow reversal, then train a noise policy with BC:

```bash
# Requires local vLLM with Qwen3-VL (see dsrl_pi0/examples/vlm_steering/README.md)
bash dsrl_pi0/examples/vlm_steering/shell/run_inversion_qwen_dsbc.sh
```

Key environment variables:

```bash
STEERING_SUCCESSES=2    # Phase 1: collect this many VLM-steered successes
DSBC_STEPS=2000         # Phase 2: BC training steps on success buffer
BC_WEIGHT=0.5           # Phase 4: RL with BC penalty (0 = vanilla DSRL after DSBC)
```

### 4. DSRL (reinforcement learning with FRS cold-start)

Paper splits (LIBERO-90 task IDs):

- **Easy (15):** `13, 31, 35, 41, 43, 44, 49, 52, 69, 73, 74, 75, 78, 79, 81`
- **Hard (10):** `1, 3, 18, 25, 36, 37, 49, 63, 69, 78`

Target hardware: one IRIS **A6000** or **L40S** (`CUDA_VISIBLE_DEVICES=0`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.55`).

**Debug (2 tasks per section)** â€” Spatial/Object/Goal/libero_90 + easy + hard:

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering
export GEMINI_API_KEY=...
bash libero_evals_openpi/scripts/run_debug_iris.sh
```

On IRIS **iris8** (A4500):

```bash
export GEMINI_API_KEY=...
bash libero_evals_openpi/scripts/slurm/submit_debug_iris8.sh
```

Or individually:

```bash
uv run python libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/debug.yaml

uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/easy_debug.yaml

uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/hard_debug.yaml
```

**Full easy / hard:**

```bash
uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/easy.yaml

uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/hard.yaml
```

See [`libero_evals_openpi/conf/dsrl/`](libero_evals_openpi/conf/dsrl/) and [`libero_evals_openpi/EXPERIMENTS.md`](libero_evals_openpi/EXPERIMENTS.md).


## VLM backends (Gemini or local open-source)

FRS VLM steering supports:

| `vlm.model_preset` | Backend | Model |
|--------------------|---------|--------|
| `gemini_er2` (default) | Gemini API | `gemini-robotics-er-2-preview` |
| `qwen3_vl_8b` | OpenAI-compatible (vLLM) | `Qwen/Qwen3-VL-8B-Instruct` |
| `cosmos_reason2_8b` | OpenAI-compatible (vLLM) | `nvidia/Cosmos-Reason2-8B` |
| `cosmos3` | OpenAI-compatible (vLLM Reasoner) | `nvidia/Cosmos3-Nano` (Reasoner tower only) |

Two-GPU layout (recommended): Ï€â‚€.â‚… on GPU 0, VLM on GPU 1. For faster easy-15 /
full-suite evals, set `parallel_processes: 3`â€“`5` (or `PARALLEL_PROCESSES=4` on the
easy-15 script) to shard **tasks** across subprocesses on the policy GPU; lower
`XLA_PYTHON_CLIENT_MEM_FRACTION` (~`0.85/N`) so workers fit.

```bash
# Terminal A â€” local VLM
export OPENPI_ROOT=/path/to/flow-reversal-steering
bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
# or: bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos_reason2_8b
# or: bash libero_evals_openpi/scripts/serve_vlm_vllm.sh qwen3_vl_8b

# Terminal B â€” FRS eval (policy on GPU 0)
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.55
uv run python libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/prompt_debug_task58_cosmos3.yaml
```

**Cosmos3 Reasoner:** `serve_vlm_vllm.sh cosmos3` loads only
`Cosmos3ReasonerForConditionalGeneration` from `nvidia/Cosmos3-Nano` (~16â€“17 GB),
not the full omni generator. Requires vLLM with Cosmos3 Reasoner support
(`vllm>=0.23.0`, or `vllm-cosmos3`). For NIM, serve
`nvcr.io/nim/nvidia/cosmos3-reasoner` and override
`vlm.openai_model=nvidia/cosmos3-nano-reasoner`.

**Prompt debug (libero_90 task 58):** dumps every prompt + JSON under `outputs/debug_vlm/<session>/prompts/`, and opens an OpenCV window on `DISPLAY` (Xserv). Set `HEADLESS=1` to skip the window.

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering DISPLAY=:0

# Gemini
export GEMINI_API_KEY=...
bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh gemini

# Qwen / Cosmos-Reason2 / Cosmos3 (serve VLM on GPU 1 first)
bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh cosmos3
bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh cosmos   # Reason2
bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh qwen
```

Override without a new YAML: `--override vlm.model_preset=cosmos3 vlm.openai_base_url=http://127.0.0.1:8000/v1`.

## Flow reversal notebooks

Minimal examples of reversing the flow velocity field:

- [`noise_reversal_examples/LIBEROFlowReversalExample.ipynb`](noise_reversal_examples/LIBEROFlowReversalExample.ipynb)
- [`noise_reversal_examples/DROIDFlowReversalExample.ipynb`](noise_reversal_examples/DROIDFlowReversalExample.ipynb)

## Citation

```bibtex
@article{tang2026flow,
  title={Improving Robotic Generalist Policies via Flow Reversal Steering},
  author={Tang, Andy and Chen, William and Wagenmaker, Andrew and Finn, Chelsea and Levine, Sergey},
  journal={arXiv preprint arXiv:2606.13675},
  year={2026}
}
```

If you use DSRL components, please also cite [Wagenmaker et al., CoRL 2025](https://arxiv.org/abs/2506.15799).

## Acknowledgments

Built on [openpi](https://github.com/Physical-Intelligence/openpi) (Physical Intelligence) and [dsrl_pi0](https://github.com/nakamotoo/dsrl_pi0) (Wagenmaker et al.).
