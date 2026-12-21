# VLM steering package — top-level spec

Documentation layout: `SPEC.md` (this file), plus `SPEC.md` in each of `_common/`, `vlm_client/`, `vlm_client/prompts/`, `noise_steering/`, `scripts/`, and `shell/`.

This folder is the self-contained **VLM steering** stack for LIBERO + Pi0: shared RGB preprocessing, remote VLM clients, noise-space steering strategies, and harness scripts. DSRL training code (`examples.train_utils_sim_variable*`) **imports** the shared image path from `vlm_steering._common` so training, eval, and VLM calls see the same pixels.

## Subfolder specs

| Subfolder              | `SPEC.md` role |
|------------------------|----------------|
| `_common/`             | 224×224 + JPEG round-trip; YAML merge dump; Hydra cfg → flat resolver |
| `conf/`                | **Modular Hydra config tree** (one YAML per group/value) |
| `vlm_client/`          | OpenAI-compatible + Gemini HTTP, response parsing |
| `vlm_client/prompts/`  | Per-prompt builders (planar, two_axis) + registry |
| `noise_steering/`      | Pi0 noise / inversion / coordinate-opt strategies |
| `scripts/`             | Displayed + interactive LIBERO harnesses (library `run(cfg)` functions) |
| `shell/`               | Bash launchers wrapping `run.py` (vLLM bring-up + Hydra overrides) |

## Files at this level

| File | Purpose |
|------|---------|
| `run.py` | **Single Hydra entrypoint.** `python -m examples.vlm_steering.run script=<displayed|interactive> ...` composes `conf/` and dispatches to the right `scripts/<entry>.run(cfg)`. |
| `libero_env_wrapper.py` | `LiberoEnvWrapper` — reset retry + step; avoids importing `teleop` (which would flip Robosuite image convention vs Pi0). |
| `__init__.py` | Package marker. |

## Configuration (Hydra `compose` API)

Defaults live under `conf/` and are composed by group:

```
conf/
  config.yaml                # defaults list selecting one value per group
  script/
    displayed.yaml           # episode shape, post-policy, results paths
    interactive.yaml         # interactive UX
  environment/libero.yaml
  policy/pi05_libero_90.yaml
  image/default.yaml
  client/
    openai_compatible.yaml   # one YAML per VLM client backend
    gemini.yaml
  prompt/
    planar.yaml              # one YAML per prompt type
    two_axis.yaml
  noise/
    direct.yaml              # one YAML per noise steering method
    noise_direct.yaml
    coord_opt.yaml
    noise_inversion.yaml
    best_of_n.yaml           # exposed but not currently wired into displayed
  runtime_env/default.yaml
```

Override on the CLI without adding new flags:

```
uv run python -m examples.vlm_steering.run \
  script=displayed prompt=two_axis noise=coord_opt client=openai_compatible \
  environment.task_id=58 script.num_runs=20
```

## Cross-cutting rules

1. **Prefer adding a YAML over a new CLI flag.** New options go into the relevant `conf/<group>/*.yaml`; the only "CLI" is Hydra dotted overrides. The single resolver `_common/cfg_resolver.py` translates the composed `DictConfig` into the flat `SimpleNamespace` the scripts read.
2. **Legacy entrypoint:** `examples.vlm_steering_core` (parent `dsrl_pi0/examples/`) still hosts direction parsing / frame fixes used by `typed_response` and training. New code should use `vlm_steering.vlm_client` + `vlm_steering._common` directly.
3. **Pi0 + strings:** `Policy.infer` / `infer_inverted_noise` must leave string observation leaves (e.g. language `prompt`) as Python `str` — only numeric arrays are JAX-ified (see `openpi.policies.policy`).
4. **DSRL training launcher (`launch_train_sim_variable`)** lives **outside** this tree (`dsrl_pi0/examples/`) and still uses argparse. The Hydra migration here covers everything inside `vlm_steering/`; the training launcher's surface is unchanged.

## Relationship to `vlm_steering_core.py`

`vlm_steering_core.py` holds direction parsing, frame fixes, and steering→noise helpers used by `typed_response` and training. It is not duplicated inside each subfolder; this package layer sits **on top** of those utilities for HTTP clients and Libero scripts.
