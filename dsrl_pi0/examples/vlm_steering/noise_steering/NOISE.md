# `noise_steering` — action selection & chunk stepping per noise mode

This document is a precise, code-grounded reference for **what action gets stepped in the env, per
noise-steering mode**, and **what happens to the rest of the Pi0 chunk**. It complements
[`SPEC.md`](./SPEC.md) (which is the high-level catalog of strategies and YAML knobs).

All references are to the displayed harness:
[`scripts/displayed_steering_libero.py`](../scripts/displayed_steering_libero.py).

## TL;DR

For every noise mode **other than** `direct`, we:

1. Run a Pi0 inference at the current obs that produces a full action chunk
   `actions[H, action_dim]` (`H = 10` for pi05, `50` for pi0; selected by
   `_pi0_action_horizon(args.checkpoint_config)`).
2. Build a `vlm_action_queue` from the chunk prefix:
   `actions[:N, :action_dim]`, where `N = min(args.checkpoint_query_freq, H)` (default `N=5`).
3. Step one queued action per env step; when the queue is empty (or at a query boundary), re-query
   the VLM and rebuild the queue from a fresh Pi0 chunk.
4. **Rows `actions[N:]` are discarded** for steering purposes during the VLM phase.

Once `global_step >= args.vlm_steps`, the **post-policy** phase begins, which is independent of the
VLM noise mode — see ["Post-policy phase"](#post-policy-phase) below.

## Harness loop (VLM phase)

```text
for env_step in 0 .. vlm_steps - 1:
    if env_step % checkpoint_query_freq == 0 or vlm_action_queue is empty:
        # 1. Query VLM on current obs -> direction (3-vector) + parsed env action
        # 2. Build vlm_action_queue via _vlm_action_chunk_for_noise_mode(noise_mode, ...)
    action = vlm_action_queue.pop(0)    # shape (action_dim,)
    obs, reward, done, _ = env.step(action.tolist())
```

For non-`direct` modes, the VLM phase now steps a short, contiguous prefix from the Pi0 chunk (up to
`checkpoint_query_freq` rows), rather than repeating the first row. `direct` still reuses a single
parsed VLM action for the full window.

## Per-mode behavior

The dispatch is in
[`_vlm_action_chunk_for_noise_mode`](../scripts/displayed_steering_libero.py). The
table below uses these symbols:

- `parsed.final_action` — VLM-direction merged with a zero base (length `action_dim`).
- `parsed.use_base_only` — true when the VLM said "no steering / invalid"; the harness then runs
  one **unguided** Pi0 `infer` on the current obs and uses its first action row, or returns a
  zero-hold open-grip action if Pi0 isn't loaded.
- `H` — Pi0 action horizon (10 for pi05, 50 for pi0).
- `D = args.noise_dim = 32` — Pi0 noise feature width.

### `direct`

| Aspect | Behavior |
|---|---|
| Pi0 inference | **None** (unless `use_base_only`, which triggers an unguided `infer`). |
| Chunk construction | n/a |
| Stepped action | `parsed.final_action` (single env action), or unguided Pi0's first row when `use_base_only`. |
| Reused for | `checkpoint_query_freq` env steps. |
| Discarded | n/a |
| YAML knobs | `mode: direct` only. |

`applied_env_action` in the JSON is the full stepped prefix for this VLM query: shape `(N, action_dim)`
(list of `N` rows), with `N = min(checkpoint_query_freq, H)` (or `N` repeated identical rows for `direct`).

### `noise_direct`

| Aspect | Behavior |
|---|---|
| Pi0 noise tensor | `noise[0, :, :3] = direction_unit * vlm_noise_direction_scale`; remaining `noise[..., 3:] = 0`. Shape `(1, H, D)`. See `steering_direction_to_pi0_initial_noise` in `vlm_steering_core.py`. |
| Pi0 inference | One `agent_dp.infer(obs_pi, noise=…)` call. |
| Chunk built | `actions = out["actions"]` shape `(H, action_dim)`. |
| Stepped action | Prefix `actions[:N]`, `N = min(checkpoint_query_freq, H)`. |
| Reused for | n/a (one chunk row per env step). |
| Discarded | `actions[N:]` (`H-N` rows). |
| YAML knobs | `direction_scale` → `vlm_noise_direction_scale`. (`horizon` and `noise_dim` in YAML are nominal — actual horizon comes from `_pi0_action_horizon`; `noise_dim` is `args.noise_dim`.) |

### `coord_opt`

| Aspect | Behavior |
|---|---|
| Pi0 noise tensor | Starts at zeros `(1, H, D)`. For `max_iters` iterations: build batch `1 + 2D` (one center, +/- per noise dim with `fd_delta`), call `infer`, score each via `_score_actions` (cosine of EE motion to direction over `score_num_steps` rows), build numerical gradient, take normalized step `(1-σ)/2 / ‖grad‖` (default; `step_length` overrides). After iterations, optionally add `N(0, σ)` noise (only when `pre_final_noise_std > 0`). See `steering_gradient_steps.infer_pi0_coordinate_optimize_noise`. |
| Pi0 inferences per VLM query | `max_iters` batched calls (each batch size `1 + 2D = 65` at `D=32`) plus one final `infer`. |
| Chunk built | Final `infer` returns `actions[H, action_dim]`. |
| Stepped action | Prefix `actions[:N]`, `N = min(checkpoint_query_freq, H)`. |
| Reused for | n/a (one chunk row per env step). |
| Discarded | `actions[N:]` (`H-N` rows). The intermediate batches are also discarded — they exist only to compute the FD gradient. |
| YAML knobs | `pre_final_noise_std` (legacy `k`) → `vlm_coord_opt_k`; `fd_delta` → `vlm_coord_opt_fd_delta`; `max_iters` → `vlm_coord_opt_max_iters`; `score_num_steps` → `vlm_coord_opt_score_num_steps`; `action_representation` (delta vs absolute, see `SPEC.md`). |

Cosine scoring uses **only the first `score_num_steps` rows** of the *candidate* chunks during FD.
That is independent of how many rows are later stepped (`N = min(checkpoint_query_freq, H)`), so
`score_num_steps` still controls only the scoring window.

### `noise_inversion`

| Aspect | Behavior |
|---|---|
| Synthetic delta chunk | Constant per-step EE delta along unit direction × `vlm_inversion_action_scale` for the first 3 dims; gripper = `-1.0` on dim 6 if `action_dim ≥ 7`; other dims zero. Shape `(H_policy, action_dim)`. See `_synthetic_steering_chunk` in `steering_inversion.py`. |
| Pi0 noise tensor | Recovered by `agent_dp.infer_inverted_noise(obs_pi, actions=chunk, num_steps=vlm_inversion_num_steps)`. |
| Pi0 inference | Probe `infer` (to learn `H_policy`, `action_dim`) + one `infer_inverted_noise` + final `infer(obs_pi, noise=…)`. |
| Chunk built | Final `infer` returns `actions[H, action_dim]`. |
| Stepped action | Prefix `actions[:N]`, `N = min(checkpoint_query_freq, H)`. |
| Reused for | n/a (one chunk row per env step). |
| Discarded | `actions[N:]` (`H-N` rows). The synthetic delta chunk itself is **not** stepped — it's only the input to the inversion. |
| YAML knobs | `num_steps` → `vlm_inversion_num_steps`; `action_scale` → `vlm_inversion_action_scale`. (`horizon` is intentionally ignored — chunk length is set from a probe `infer`. `action_representation` is **not** consulted today; the synthetic chunk is always delta-style.) |
| Requires | JAX Pi0 with `Policy.infer_inverted_noise` / `_reconstruct_noise`. PyTorch policies raise `NotImplementedError`, which the harness catches and falls back via `noise_steering_fallback` JSON field. |

### `best_of_n`

Exposed by `steering_best_of_n.infer_pi0_best_of_n_gaussian_noise` but **not currently dispatched
by the displayed/interactive harnesses** — kept here because adding the branch is a one-liner.

| Aspect | Behavior (when wired) |
|---|---|
| Pi0 noise batch | `n_seeds` IID Gaussian seeds `(n_seeds, H, D)`, scaled by `noise_scale`. |
| Pi0 inference | One batched `infer` of size `n_seeds`. |
| Chunk built | Per-seed `actions[i, H, action_dim]`. |
| Selected | Seed index maximizing cosine of net EE motion vs direction over `score_num_steps` rows; `action_representation` selects delta sum vs absolute endpoint. |
| Stepped action | If wired, `actions[best_idx, 0]` only — same one-row policy as the others. |
| YAML knobs | `n_seeds`, `noise_scale`, `score_num_steps`, `action_representation`. |

## What `applied_env_action` in the JSON means

Per-VLM-query record fields written by the displayed harness:

| Field | Value |
|---|---|
| `merged_action` | `parsed.final_action` — VLM-direction merged with zero base. Always logged. |
| `applied_env_action` | The full VLM-phase env prefix after this query: `(N, action_dim)` JSON array (each row is one `env.step`). Always logged on successful parse. Rows after index `N-1` of the Pi0 chunk are not stored here (only the prefix that is stepped before the next VLM query). |

Compare `merged_action` (length `action_dim`) to row `0` of `applied_env_action` when you care whether the
first stepped action matches the direct VLM merge; later rows are only present for non-`direct` modes
(or repeated copies in `direct`).

## Post-policy phase

After `global_step` reaches `args.vlm_steps`, control passes to `_post_policy_action(...)`. The
noise mode no longer participates. Branches by `args.post_policy`:

| `post_policy` | Action source |
|---|---|
| `checkpoint` | Pi0 `infer(obs)` produces a fresh chunk; the first `min(post_policy_steps_per_infer, H)` rows (default `5`) are queued and dequeued one per env step; when empty, re-`infer`. |
| `dummy` / `zero` / `random` / `fixed` / `repeat_last_vlm` | Constant / scalar policies; no Pi0 chunk. |

`post_policy_steps_per_infer` controls post-policy chunk dequeue length exactly as before. During the
VLM phase, non-`direct` modes now also step a chunk prefix (`min(checkpoint_query_freq, H)` rows)
before re-querying.

## Quick math: Pi0 calls per VLM phase

For an episode with `vlm_steps = V` and `checkpoint_query_freq = Q`, the VLM phase makes
`ceil(V / Q)` VLM queries. Per query, Pi0 calls are:

| Mode | Pi0 `infer` calls per VLM query |
|---|---|
| `direct` | 0, or 1 (`use_base_only`) |
| `noise_direct` | 1 |
| `coord_opt` | `max_iters` (each batched `1 + 2·noise_dim`) + 1 final |
| `noise_inversion` | 1 probe + 1 `infer_inverted_noise` + 1 final |
| `best_of_n` (if wired) | 1 batched (size `n_seeds`) |

Useful when budgeting VLM-phase wall-clock against the post-policy phase, which only does
`ceil((max_steps − vlm_steps) / post_policy_steps_per_infer)` Pi0 calls.
