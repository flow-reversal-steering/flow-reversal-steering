# `noise_steering` — Pi0 noise / action strategies

## Purpose

Map a **3D steering direction** (from VLM + `typed_response`) into a **full-horizon Pi0 action chunk** by manipulating **input noise** to `Policy.infer`, or by **flow inversion** (`infer_inverted_noise`).

**Requires a JAX Pi0** trained policy with `infer` and (for inversion) `infer_inverted_noise` / `reconstruct_noise`.

## Module map

| Module | Exports | Strategy |
|--------|---------|----------|
| `_common.py` | `build_iid_gaussian_noise_batch`, `select_best_noise_by_direction` | Shared Gaussian seeds + cosine pick |
| `steering_best_of_n.py` | `infer_pi0_best_of_n_gaussian_noise` | N IID noise samples → batch `infer` → best direction alignment |
| `steering_gradient_steps.py` | `infer_pi0_coordinate_optimize_noise` | FD steps in noise to raise direction score |
| `steering_inversion.py` | `infer_pi0_steering_via_inverted_noise` | Synthetic delta chunk → `infer_inverted_noise` → `infer` |
| `steering_direct.py` | `infer_pi0_steering_direct` | Optional full chunk from VLM; else 1× Gaussian + `infer` |

## Code path selection (displayed harness)

Selected via `noise=<name>` in the unified Hydra entrypoint (resolved internally to legacy `args.vlm_noise_steering`):

| Mode | YAML | Behavior | If no direction / `use_base_only` |
|------|------|----------|-----------------------------------|
| `direct` | `conf/noise/direct.yaml` | Parsed VLM delta to env; no Pi0 in loop for steering | Unguided `infer` or zero hold |
| `noise_direct` | `conf/noise/noise_direct.yaml` | `steering_direction_to_pi0_initial_noise` + `infer` with `noise=` | Unguided `infer` or zero |
| `coord_opt` | `conf/noise/coord_opt.yaml` | `infer_pi0_coordinate_optimize_noise` | Same |
| `noise_inversion` | `conf/noise/noise_inversion.yaml` | `infer_pi0_steering_via_inverted_noise` | Same |
| `best_of_n` | `conf/noise/best_of_n.yaml` | `infer_pi0_best_of_n_gaussian_noise` (exposed; not currently dispatched by displayed/interactive) | n/a |

**Validation:** Modes other than `direct` require **loaded Pi0** and (in current harness) `script.post_policy=checkpoint` and `script.checkpoint_dir`.

## Branches & fallbacks

- **`infer_inverted_noise` missing (PyTorch policy):** `NotImplementedError` / handled in harness with `noise_steering_fallback` JSON field and fallback to direct parsed or unguided.
- **String in obs** (e.g. `prompt`) passed to inversion: must remain `str` in the observation dict (JAX only converts numeric leaves) — see `openpi.policies.policy.Policy.infer_inverted_noise`.
- **Best-of-N / coord_opt** use cosine to direction on EE motion (delta or absolute) — if direction near zero, internal guards may return poor scores; caller should treat invalid VLM direction before entry.

## Constants (code — change only with care)

| Symbol / location | Typical value | Notes |
|-------------------|---------------|--------|
| `noise_dim` (Pi0) | `32` | OpenPI policy noise width |
| Inversion default `per_step_action_scale` | `1.0` | synthetic chunk step size; matches `conf/noise/noise_inversion.yaml: action_scale` and the training launcher default |
| Inversion default `invert_num_steps` | `10` | ODE / solver steps |
| `_common` cosine floor | `1e-8` | avoid div by zero in norms |
| Synthetic chunk gripper | `-1.0` on dim 6 | LIBERO-style open if `action_dim >= 7` |

## Changeable (YAML: `conf/noise/<mode>.yaml`)

One YAML per noise method; the union of fields used by the modes is below. `_common/cfg_resolver.py` reads only the fields relevant to the selected mode (others fall back to in-code defaults).

| Field | Modes that use it | Use |
|-------|-------------------|-----|
| `mode` | all | Selects the strategy (mirrors the YAML filename). |
| `direction_scale` | `noise_direct` | Scale on unit direction in initial noise (first 3 features per step). |
| `pre_final_noise_std` (legacy YAML key `k`) | `coord_opt` | **σ** — couples (1) default normalized gradient step length ``(1−σ)/2`` when `step_length` is unset, and (2) i.i.d. `N(0,σ)` on the full noise tensor after FD iterations, before the final `infer` (0 = no such noise). **Not** the same as `fd_delta` (per-axis central-difference step in noise). |
| `fd_delta` / `max_iters` / `score_num_steps` | `coord_opt`, `best_of_n` | FD per-axis h + iters + EE-rollout window for cosine. |
| `action_representation` | **Global** (`conf/config.yaml`); optional override in a per-noise YAML | See table below — only modes that **score** Pi0 chunks vs VLM direction read it. |
| `num_steps` / `action_scale` | `noise_inversion` | ODE solver steps + per-timestep delta size. |
| `n_seeds` / `noise_scale` | `best_of_n` | Sampling and scaling for the IID Gaussian batch. |
| `horizon` / `noise_dim` | informational | Default policy horizon / noise width when callers need a default. |

**Design goal:** to add a new noise method, drop a new module under `noise_steering/` (mirroring the registry-style pattern in `vlm_client/prompts/`), then add a sibling `conf/noise/<name>.yaml` and the displayed dispatcher branch.

## `action_representation` (global, with optional per-noise override)

**Where it matters:** only code that turns a predicted action chunk into a 3D vector and compares it to the VLM steering direction with a cosine (``coord_opt``, ``best_of_n``). Those paths call ``_endpoint_displacement`` / ``_score_actions`` in ``steering_gradient_steps.py`` or the parallel logic in ``steering_best_of_n.py``.

**Where it is ignored:** ``direct`` (VLM→env action, no Pi0 chunk scoring), ``noise_direct`` (direction is written into noise, no EE scoring). ``noise_inversion`` does **not** read this flag today: ``_synthetic_steering_chunk`` always fills per-step **deltas** along the direction; supporting ``absolute`` would require new code there.

**Default:** ``delta`` — matches OpenPI Pi0 on LIBERO (per-step EE deltas). ``absolute`` is for checkpoints whose first three action dims are world-frame EE positions; use only if that matches training.

| Value | Meaning in scoring |
|-------|------------------|
| `delta` | Net motion = sum of first ``score_num_steps`` rows' first 3 dims (per-step deltas). |
| `absolute` | Net motion = ``chunk[score_num_steps-1, :3] - current_eef`` |

Invalid string → ``ValueError`` in ``steering_gradient_steps`` / ``_common``.

**Config:** set once in ``conf/config.yaml`` as ``action_representation: delta``, or override on the CLI (``action_representation=absolute``) or in a per-noise YAML (``noise.action_representation=…``) which wins over the global default via ``cfg_resolver``.
