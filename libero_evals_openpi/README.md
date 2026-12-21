# libero_evals_openpi

YAML-driven launchers for Flow Reversal Steering (FRS) experiments on LIBERO.

See [docs/FRS.md](../docs/FRS.md) for installation and the full quick-start guide.

## Layout

```
conf/           Experiment configs (base, vlm, dsrl)
examples/       Minimal FRS harness skeletons (Gemini paper / Cosmos)
launcher/       Python entrypoints
src/steerable_rl/steer/frs.py      FRS reverse_infer + denoise
src/steerable_rl/steer/harness.py  Abstract query() â†’ decode_action() for FRS
src/steerable_rl/steer/harnesses/  GeminiPaperHarness, CosmosHarness
checkpoint_map.json  Policy checkpoint resolution
```

## Hardware (IRIS)

All configs are intended for a single **A6000** or **L40S**:

```bash
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.55
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

## How to run

Set `OPENPI_ROOT` to the repo root (required):

```bash
export OPENPI_ROOT=/path/to/flow-reversal-steering
export GEMINI_API_KEY=...
```

### Debug (fewer tasks; same hyperparameters)

```bash
bash libero_evals_openpi/scripts/run_debug_iris.sh
```

| Conf | What it runs |
|------|----------------|
| `conf/vlm/debug.yaml` | 2Ã— Spatial, Object, Goal, libero_90 |
| `conf/dsrl/easy_debug.yaml` | easy split tasks 13, 31 (same knobs as `easy.yaml`) |
| `conf/dsrl/hard_debug.yaml` | hard split tasks 1, 3 (same knobs as `hard.yaml`) |

### VLM backends + prompt dump (task 58)

| Conf | Backend |
|------|---------|
| `conf/vlm/prompt_debug_task58.yaml` | Gemini ER 2 |
| `conf/vlm/prompt_debug_task58_qwen.yaml` | Qwen3-VL-8B (vLLM) |
| `conf/vlm/prompt_debug_task58_cosmos.yaml` | Cosmos Reason 2 8B (vLLM) |

```bash
# Local VLM on GPU 1
bash libero_evals_openpi/scripts/serve_vlm_vllm.sh qwen3_vl_8b

# Policy + FRS on GPU 0 with Xserv view
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.55 DISPLAY=:0
bash libero_evals_openpi/scripts/run_prompt_debug_task58.sh qwen
```

See [docs/FRS.md](../docs/FRS.md) for FRS primitives, the `SteeringHarness` API, and presets
(`gemini_er2`, `qwen3_vl_8b`, `cosmos_reason2_8b`, `cosmos3`).

Paper single-prompt harness skeletons:

- [`examples/frs_harness_gemini.py`](examples/frs_harness_gemini.py) â€” Gemini ER 2 (paper prompt)
- [`examples/frs_harness_cosmos.py`](examples/frs_harness_cosmos.py) â€” Cosmos Reasoner (same prompt)

### Full DSRL (paper splits)

```bash
uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/easy.yaml

uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \
  --conf libero_evals_openpi/conf/dsrl/hard.yaml
```

### Base / VLM eval

```bash
uv run python libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/base/libero_90_expert.yaml

uv run python libero_evals_openpi/launcher/run_eval.py \
  --conf libero_evals_openpi/conf/vlm/pi05_libero_90_steer_vlm_lift.yaml
```

Full experiment table: [EXPERIMENTS.md](EXPERIMENTS.md).
