# `scripts` — LIBERO harnesses and training bridge

## Files

| Script | Role |
|--------|------|
| `displayed_steering_libero.py` | Non-interactive harness: VLM phase + optional post policy; JSON results, EEF plots. Library entrypoint: `run(cfg)`. |
| `interactive_steering_libero.py` | Human-in-the-loop: query VLM, accept/skip, step. **No Pi0** in this script — unguided = zero hold. Library entrypoint: `run(cfg)`. |
| `train_dsrl_with_steering.py` | One-line subprocess: `python -m dsrl_pi0.examples.launch_train_sim_variable` with `PYTHONPATH` and `cwd` set. **Not Hydra-migrated** — the upstream training launcher still uses argparse. |

## Single entrypoint

The recommended way to run any harness is the unified Hydra entrypoint at the package root:

```
uv run python -m examples.vlm_steering.run script=<displayed|interactive> ...
```

Each `scripts/<entry>.py` exposes `run(cfg: DictConfig) -> None`. `run.py` looks at `script.entry` (set in `conf/script/<name>.yaml`) and dispatches to that module's `run`.

If you need to run a single script directly (during development), each script also defines a thin `main()` that composes the same `conf/` tree with `script=<itself>` forced and forwards `sys.argv[1:]` as Hydra overrides.

## Shared flow (displayed)

1. `args_from_cfg(cfg)` flattens the composed Hydra config to the legacy `SimpleNamespace` shape.
2. **VLM phase** (first `vlm_steps` env steps per run): `obs_to_vlm_input` + query backend → `make_vlm_response_envelope` → `parse_vlm_steering_envelope` → `_vlm_action_chunk_for_noise_mode` (direct vs noise modes).
3. **Post policy** (remaining steps): `_post_policy_action` (checkpoint queue, random, zero, etc.).
4. On **no VLM direction** / `use_base_only` / VLM error: use **unguided `Policy.infer`** when Pi0 is loaded, else static zero+open.

## `displayed_steering_libero` — main branches

| Branch | Condition |
|--------|------------|
| VLM re-query | Every `script.checkpoint_query_freq` steps or cache empty. |
| Backend | `client.backend` `openai_compatible` → OpenAI queries; `gemini` → Gemini. |
| Steering prompt | `prompt.name=planar` vs `two_axis` → different query + `RESPONSE_TYPE`. |
| Noise mode | `noise.mode` ∈ {`direct`, `noise_direct`, `coord_opt`, `noise_inversion`}. |
| Post policy | `script.post_policy` ∈ {`checkpoint`, `zero`, `dummy`, `random`, `fixed`, `repeat_last_vlm`}. |
| Pi0 load | `post_policy==checkpoint` **or** non-`direct` noise **or** `vlm_steps>0` with `direct` and `checkpoint_dir` set (unguided VLM). |

## Fallbacks (displayed)

| Event | Action |
|-------|--------|
| Pi0 noise path raises | `noise_steering_fallback` in JSON; if `use_base_only` → unguided infer or zero; else `final_action` from parse |
| VLM request throws | Log error; `use_base_only`-style = unguided / zero; direction cleared for arrows |
| `post_policy=checkpoint` but empty queue | `infer`, enqueue `post_policy_steps_per_infer` (or full horizon if 0) |

## Constants (fixed; prefer not to add new)

| Item | Value / rule |
|------|----------------|
| VLM input size / JPEG | See `_common/SPEC.md` |
| `LIBERO_DUMMY_ACTION` | 6× `0.0` + grip `-1.0` for waits |
| Default horizon guess | `pi05` → 10 else 50 in `_pi0_action_horizon` |

## Configuration — **YAML-first via Hydra**

Pick the right group YAML (or override a single field on the CLI). Concrete mappings between the modular config and the legacy `args.*` names live in `_common/cfg_resolver.py`.

| Config knob | Hydra path | Legacy `args.*` |
|-------------|------------|-----------------|
| Task / benchmark | `environment.benchmark_name`, `environment.task_id` | `benchmark`, `task_id` |
| EE action semantics (for **coord_opt** / **best_of_n** scoring) | `action_representation` in root `config.yaml` or `noise.action_representation` | `action_representation` |
| Episode shape | `script.vlm_steps`, `script.max_steps`, `script.num_runs` | same |
| Post policy | `script.post_policy`, `script.checkpoint_dir`, `script.checkpoint_config` | same |
| Random hold scale | `script.random_scale` | same |
| Re-query / horizon | `script.checkpoint_query_freq`, `script.post_policy_steps_per_infer` | same |
| Steer scale / invert | `prompt.steer_scale`, `prompt.invert_vlm_steering` | `steer_scale`, `invert_vlm_steering` |
| Prompt selection | `prompt=<planar|two_axis>` | `steering_prompt` |
| Noise selection | `noise=<direct|noise_direct|coord_opt|noise_inversion>` | `vlm_noise_steering` |
| Noise hyperparams | `noise.direction_scale`, `noise.pre_final_noise_std` (legacy `k`), `noise.num_steps`, `noise.action_scale` | `vlm_noise_direction_scale`, `vlm_coord_opt_k`, `vlm_inversion_num_steps`, `vlm_inversion_action_scale` |
| Backend | `client=<openai_compatible|gemini>` | `vlm_backend` |
| OpenAI host/port/model | `client.host`, `client.port`, `client.model` | `vlm_host`, `vlm_port`, `vlm_model` |
| Gemini params | `client.model`, `client.timeout_s`, `client.thinking_budget`, `client.temperature`, `client.top_p`, `client.top_k` | `gemini_*` |
| Results dir/path | `script.results_dir`, `script.results_json`, `script.no_results_json` | same |

### `interactive_steering_libero`

Same composition mechanism (group `script=interactive`). Uses the per-prompt config the same way; the interactive UI currently assumes the planar JSON path. `use_base_only` here = **static zero hold** (no `infer`).

## Enumerated options

| Option | Allowed values | Notes |
|--------|----------------|-------|
| `client` (group) | `openai_compatible`, `gemini` | YAML name (mapped to legacy `args.vlm_backend = openai|gemini`). |
| `prompt` (group) | `planar`, `two_axis` | One YAML per prompt (sibling to a registry entry under `vlm_client/prompts/`). |
| `noise` (group) | `direct`, `noise_direct`, `coord_opt`, `noise_inversion`, `best_of_n` | `best_of_n` exists but isn't currently dispatched by displayed/interactive. |
| `action_representation` | `delta`, `absolute` | Only affects **coord_opt** (and **best_of_n** when wired). See `noise_steering/SPEC.md`. |
| `script.post_policy` | `checkpoint`, `zero`, `dummy`, `random`, `fixed`, `repeat_last_vlm` | `random` uses `script.random_scale`. |
| `script.vlm_only` | `true` / `false` | Stops at `script.vlm_steps`. |

## `train_dsrl_with_steering.py` — options

None. It forwards `sys.argv[1:]` to `dsrl_pi0.examples.launch_train_sim_variable`. That launcher still has its own argparse surface (outside this Hydra migration); see `dsrl_pi0/examples/launch_train_sim_variable.py`.
