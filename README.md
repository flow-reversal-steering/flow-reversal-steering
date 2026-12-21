# Flow Reversal Steering (FRS)

Official code for [Improving Robotic Generalist Policies via Flow Reversal Steering](https://arxiv.org/abs/2606.13675) (Tang et al., 2026).

For issues, open an issue or direct correspondence to andyyt2@cs.stanford.edu

FRS steers flow-matching policies (π₀ / π₀.₅) by reversing coarse reference actions through the flow model to recover latent noises, then denoising to improved actions. Use it for:

- **Zero-shot VLM / human steering**
- **DSBC** — noise-space behavioral cloning from steered successes
- **DSRL** — reinforcement learning in noise space

This tree is based on [openpi](https://github.com/Physical-Intelligence/openpi) plus the FRS harness / eval / DSRL stack. Checkpoints still download from `gs://openpi-assets`.

## Where to look first

| Path | Role |
|------|------|
| [`libero_evals_openpi/src/steerable_rl/steer/frs.py`](libero_evals_openpi/src/steerable_rl/steer/frs.py) | FRS: `reverse_infer_noises`, `denoise_with_noise` |
| [`libero_evals_openpi/src/steerable_rl/steer/harness.py`](libero_evals_openpi/src/steerable_rl/steer/harness.py) | Abstract `SteeringHarness`: `query()` → `decode_action()` |
| [`libero_evals_openpi/src/steerable_rl/steer/harnesses/`](libero_evals_openpi/src/steerable_rl/steer/harnesses/) | Paper Gemini + Cosmos single-prompt harnesses |
| [`libero_evals_openpi/src/steerable_rl/steer/pipeline.py`](libero_evals_openpi/src/steerable_rl/steer/pipeline.py) | Annotate → harness → FRS replan |
| [`libero_evals_openpi/EXPERIMENTS.md`](libero_evals_openpi/EXPERIMENTS.md) | Paper task splits + repro commands |
| [`docs/FRS.md`](docs/FRS.md) | Full FRS guide (install, DSBC, DSRL, backends) |
| [`noise_reversal_examples/`](noise_reversal_examples/) | Notebooks for flow reversal |

## Bring your own harness

Subclass `SteeringHarness`, implement `query()` (any model / prompt), reuse `decode_action()` (or override it), then hand the expert chunk to FRS:

```python
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer import frs

class MyHarness(SteeringHarness):
    def query(self, image, language, *, pixel_coords=None, **kwargs) -> SteeringHint:
        # call your VLM / human UI / oracle here
        return SteeringHint(fine=False, coords=[1, 0, 0], motion_amount="more", prompt="...")

harness = MyHarness()
hint = harness.query(annotated_image, language)
if hint.fine:
    noises = rng.normal(size=(1, H, 32))
else:
    expert = harness.decode_action(hint, policy, action_horizon=H)
    noises = frs.reverse_infer_noises(policy, obs, expert[..., :7], frs_cfg)
actions = frs.denoise_with_noise(policy, obs, noises, frs_cfg, rng=rng)
```

Paper harness:

- [`GeminiPaperHarness`](libero_evals_openpi/src/steerable_rl/steer/harnesses/gemini_paper.py) — Gemini Robotics ER 2 and the paper prompt

Cosmos is only an example local harness with that same prompt:

- [`CosmosHarness`](libero_evals_openpi/src/steerable_rl/steer/harnesses/cosmos.py) — local Cosmos via vLLM

Any other model can replace either one. Subclass `SteeringHarness`, or set `FRS_HARNESS` when launching an eval. Skeletons: [`examples/frs_harness_gemini.py`](libero_evals_openpi/examples/frs_harness_gemini.py), [`examples/frs_harness_cosmos.py`](libero_evals_openpi/examples/frs_harness_cosmos.py).

Wire a custom harness into evals by constructing `SteeringPipeline(cfg, policy, harness=MyHarness())` (see `pipeline.py`).

## Quick LIBERO-90 check

These four tasks are a small direct check, separate from the broader paper sweeps. Each cell is 50 episodes on π₀.₅-LIBERO, which was trained on the other LIBERO splits and not on LIBERO-90. The mean is the average of the four task success rates.

The paper used Gemini Robotics ER 1.6. That preview expired, so this repo uses Gemini Robotics ER 2. The Gemini numbers below are from ER 2 and will not match the paper's ER 1.6 results exactly.

| LIBERO-90 ID | Task | Base π₀.₅ | Gemini ER 2 + FRS | Direct | Partial noise |
|---|---|---|---|---|---|
| 13 | put the black bowl at the front on the plate | 0/50 (0%) | 31/50 (62%) | 4/50 (8%) | 4/50 (8%) |
| 31 | put the black bowl on top of the cabinet | 8/50 (16%) | 23/50 (46%) | 6/50 (12%) | 12/50 (24%) |
| 35 | open the microwave | 2/50 (4%) | 43/50 (86%) | 26/50 (52%) | 20/50 (40%) |
| 52 | pick up the milk and put it in the basket | 0/50 (0%) | 9/50 (18%) | 0/50 (0%) | 1/50 (2%) |
| Mean | | 5.0% | 53.0% | 18.0% | 18.5% |

Direct executes the decoded VLM action chunk. Partial noise uses t=0.5 and 5 denoising steps. Cosmos is only an example harness; the Gemini column uses the paper harness.

From the repo root, the launcher sets `OPENPI_ROOT`, the LIBERO paths, and the Python env. Checkpoints download to `~/.cache/openpi` unless `OPENPI_DATA_HOME` is set.

```bash
export GEMINI_API_KEY=...
export CUDA_VISIBLE_DEVICES=0

# Validate a command without starting the run
CHECK=1 bash libero_evals_openpi/scripts/run_baselines.sh quick base

# Reproduce the table, 50 episodes per task
bash libero_evals_openpi/scripts/run_baselines.sh quick base
bash libero_evals_openpi/scripts/run_baselines.sh quick frs
bash libero_evals_openpi/scripts/run_baselines.sh quick direct
bash libero_evals_openpi/scripts/run_baselines.sh quick partial_noise

# Optional example harness: local Cosmos via vLLM on GPU 1
# bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos_reason2_8b
# bash libero_evals_openpi/scripts/run_quick_libero90.sh cosmos
```

`DEBUG=1` runs 3 trials per task. `NUM_TRIALS=N` overrides the default 50. To plug in another harness, keep the same conf and set `FRS_HARNESS`.

## Paper baselines

The same launcher covers every paper chart. `quick` uses tasks 13, 31, 35, 52. `full` uses the paper split for that chart. `CHECK=1` loads the conf, resolves the checkpoint, and checks the trainer entrypoint without starting the run.

Zero-shot chart: `base`, `frs`, `direct`, `partial_noise`, `sample_and_rank`.

DSBC chart: `dsbc`, `standard_bc`, plus `base` and `frs`.

RL chart: `dsrl_frs`, `dsrl_vanilla`, `residual`. The hard split also has `robometer`.

```bash
export GEMINI_API_KEY=...
export CUDA_VISIBLE_DEVICES=0

# Quick 4-task check of every paper component
for method in base frs direct partial_noise sample_and_rank dsbc standard_bc dsrl_frs dsrl_vanilla residual; do
  bash libero_evals_openpi/scripts/run_baselines.sh quick "$method"
done

# Full zero-shot chart: 62 hard LIBERO-90 tasks, 50 episodes
for method in base frs direct partial_noise sample_and_rank; do
  bash libero_evals_openpi/scripts/run_baselines.sh full "$method" hard62
done

# Full DSBC chart and easy RL chart: paper easy-15
for method in base frs dsbc standard_bc dsrl_frs dsrl_vanilla residual; do
  bash libero_evals_openpi/scripts/run_baselines.sh full "$method" easy15
done

# Full hard RL chart
for method in dsrl_frs dsrl_vanilla residual; do
  bash libero_evals_openpi/scripts/run_baselines.sh full "$method" hard10
done

# RoboMeter needs a running reward server
export ROBOMETER_SERVER_URL=http://127.0.0.1:8001
bash libero_evals_openpi/scripts/run_baselines.sh full robometer hard10

# Spatial / Object / Goal use the π₀.₅ checkpoint trained only on LIBERO-90
# (Jain et al.; upstream name arhan_pi05_libero_90). That checkpoint is not
# the public pi05_libero weights, and it is not bundled in this repo.
export OPENPI_CHECKPOINT_OVERRIDE_LIBERO_90_ONLY_EXPERT=/path/to/libero_90_only_checkpoint
for split in spatial object goal; do
  bash libero_evals_openpi/scripts/run_baselines.sh full frs "$split"
  bash libero_evals_openpi/scripts/run_baselines.sh full base "$split"
done
```

`DEBUG=1` shortens a baseline launch. `PARALLEL_PROCESSES=N` shards zero-shot eval tasks. Gemini ER 2 is used because ER 1.6 expired, so those numbers will not match the paper exactly. RL logs to Weights & Biases in offline mode unless `WANDB_MODE` is set.

## Reproduce paper results (LIBERO)

Task IDs and configs: [`libero_evals_openpi/EXPERIMENTS.md`](libero_evals_openpi/EXPERIMENTS.md).

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering
export GEMINI_API_KEY=...   # for paper Gemini zero-shot / DSRL
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.55

# Full paper splits use the baseline launcher above.
# The older easy-15 and DSRL confs remain available:
bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh base
bash libero_evals_openpi/scripts/run_easy_15_zeroshot_base_and_steer.sh steer
bash libero_evals_openpi/scripts/run_baselines.sh full dsrl_frs easy15
bash libero_evals_openpi/scripts/run_baselines.sh full dsrl_frs hard10
```

Debug (2 tasks, same hyperparameters): `bash libero_evals_openpi/scripts/run_debug_iris.sh`.

Local Cosmos / Qwen: serve with `bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3` (or `qwen3_vl_8b`), then set `VLM_BACKEND=...` as in EXPERIMENTS.md.

## Installation

```bash
git clone https://github.com/flow-reversal-steering/flow-reversal-steering.git
cd flow-reversal-steering

# Base openpi env (Python 3.11)
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# LIBERO client env (Python 3.8) — steering / evals
uv venv --python 3.8 env_libero
source env_libero/bin/activate
uv pip install --no-build-isolation -r examples/libero/requirements.txt
uv pip install --no-build-isolation -r third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
deactivate

# DSRL (JAX). transformers and tqdm-loggable are required by the OpenPI trainer imports.
cd dsrl_pi0 && uv sync && uv pip install -r requirements.txt && uv pip install 'jaxtyping==0.2.36' omegaconf tyro torch sentencepiece 'jax[cuda12]==0.5.3' 'transformers==4.53.2' 'tqdm-loggable==0.4.1' && cd ..

export OPENPI_ROOT=/path/to/flow-reversal-steering
```

π₀.₅ LIBERO checkpoints resolve via [`libero_evals_openpi/checkpoint_map.json`](libero_evals_openpi/checkpoint_map.json) (public `gs://openpi-assets/checkpoints/pi05_libero` by default).

More detail: [`docs/FRS.md`](docs/FRS.md). Upstream openpi install / training docs remain in this tree for the base policy stack.

## Citation

```bibtex
@article{tang2026frs,
  title   = {Improving Robotic Generalist Policies via Flow Reversal Steering},
  author  = {Tang, et al.},
  journal = {arXiv preprint arXiv:2606.13675},
  year    = {2026}
}
```

If you use DSRL components, also cite [Wagenmaker et al., CoRL 2025](https://arxiv.org/abs/2506.15799).

## License

See [`LICENSE`](LICENSE) (openpi / Apache-style) and [`LICENSE_GEMMA.txt`](LICENSE_GEMMA.txt) for Gemma-related weights terms.
