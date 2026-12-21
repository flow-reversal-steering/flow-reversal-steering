# Residual SAC Implementation Plan

**Implementation status:** Done. ResidualSAC uses fixed std 0.05, no entropy/temperature; ResIP-DSRL uses ResidualSACLearner with `eval_actions` at eval and `sample_actions` during exploration; `update(batch)` only.

See **DIFF_VS_PIXEL_SAC.md** in this folder for a side-by-side diff of actor updater, critic updater, and learner vs pixel_sac.

This document describes the residual-specific changes in `dsrl_pi0/jaxrl2/agents/residual_sac/` and how ResIP-DSRL uses them. Only code that differs from vanilla DSRL (pixel_sac) is fenced with:

```
### RESIDUAL CHANGES ###
...
### END RESIDUAL CHANGES ###
```

---

## 1. Fixed actor standard deviation (0.05)

**Goal:** The residual policy should use a fixed standard deviation of 0.05 for the action (residual) distribution, not a learned std. This keeps exploration simple and avoids collapse.

**Implementation:**

- Add a **fixed-std policy** in `jaxrl2/networks/fixed_std_normal_policy.py` (alongside `learned_std_normal_policy.py`): `FixedStdTanhNormalPolicy(hidden_dims, action_dim, fixed_std=0.05, low, high)` that returns `TanhMultivariateNormalDiag(loc=means, scale_diag=fixed_std)`. No learned log_std. Code in that file is fenced with `### RESIDUAL CHANGES ###`.

- In `residual_sac_learner.py`, use this fixed-std policy for the actor (import from `jaxrl2.networks.fixed_std_normal_policy`).

**Fence:** All new/changed code for fixed std lives under `### RESIDUAL CHANGES ###` or in residual_sac-only files.

---

## 2. Turn off entropy bonus and temperature losses

**Goal:** Simplify the learner by removing the entropy term in the actor loss and removing the temperature (alpha) state and its loss. The actor loss becomes **maximize Q** only (e.g. `-q.mean()`).

**Implementation:**

- **ResidualSACLearner (`residual_sac_learner.py`):**
  - Do **not** create or store `Temperature` or `_temp`. Do not pass `temp` into the update step.
  - `_update_jit`: remove `temp` and `target_entropy` arguments; do not call `update_temperature`; do not return or apply `new_temp`. Info dict can still include a dummy or omit `temperature` / `temperature_loss` for logging compatibility if needed.
  - `_save_dict` / `restore_checkpoint`: remove any reference to `temp`.

- **Residual SAC actor updater (`actor_updater.py`):**
  - Remove `temp` from the function signature and from the actor loss. Replace the entropy term (`use_entropy * log_probs * temp(...) - q`) with **`-q.mean()`** (or equivalent). No `use_entropy`, no `log_probs`, no temperature.
  - Keep logging keys that are still meaningful (e.g. `actor_loss`, `q_pi_in_actor`, `entropy` as diagnostic if easy, or drop them). Do not add try/except; if something is invalid, let it fail.

- **Temperature module:** Not used by ResidualSACLearner. With fixed policy std, entropy is constant so temperature is redundant. `temperature.py` and `temperature_updater.py` have been removed from the residual_sac folder.

**Fence:** All changes that remove or bypass temperature and the entropy term are under `### RESIDUAL CHANGES ###` in the relevant files.

---

## 3. Deterministic prediction at eval vs non-deterministic at training

**Goal:** At **eval** we use the **mean** of the policy (deterministic). At **training** we **sample** from the policy (non-deterministic). No try/except; fail clearly if the wrong path is used.

**Implementation:**

- **Base Agent API (unchanged):**
  - `sample_actions(observations)` → samples from the policy (for exploration / data collection).
  - `eval_actions(observations)` → returns `dist.mode()` (for evaluation; for Normal this is the mean; for TanhNormal it is tanh(mean) in the right space).

- **ResidualSACLearner** does not override `sample_actions` or `eval_actions`; it uses the base `Agent` implementation. The only requirement is that the policy’s `.mode()` returns the mean (or its tanh image). With a fixed-std Normal/TanhNormal, `mode()` is the mean, so we are good.

- **Confirmation (in code or tests):**
  - In `residual_action/resip_dsrl/`:
    - **Exploration / data collection:** use `agent.sample_actions(obs)` so trajectories are stochastic.
    - **Controlled evaluation:** use `agent.eval_actions(obs)` so evaluation is deterministic (predict mean only).
  - Add a short comment or assert in the eval function that we are using `eval_actions` for evaluation (and optionally a print the first time: “ResIP eval: using eval_actions (deterministic mean)”). Do not swallow errors; if the wrong method is used, let it fail or assert.

**Fence:** Any residual-specific comments/asserts about eval vs train are under `### RESIDUAL CHANGES ###` or in resip_dsrl code that is already ResIP-specific.

---

## 4. ResIP-DSRL integration (three differences from normal DSRL examples)

ResIP-DSRL should use the new isolated ResidualSACLearner and stay simple.

1. **Predict action edit (residual), not noise init for policy:** We predict a **delta** per step; executed action = base_action + clip(delta). The replay buffer stores (obs, delta). No change to the plan above: the residual_sac policy already outputs “action” which in ResIP is the delta.

2. **Predict residual at each step given the most recent observation:** Each env step we get the current obs and call the agent once to get the residual for this step. ResIP already does this in `collect_traj_resip_dsrl` and `perform_control_eval_resip_dsrl`. Keep that; just ensure exploration uses `sample_actions` and eval uses `eval_actions`.

3. **Condition on state and predicted base action:** Observation includes `base_action` (and optionally `state`). The dummy env and obs dict already include `base_action`. PixelMultiplexer + MLP’s `_flatten_dict` will concatenate all keys (pixels → encoded, state, base_action), so the policy is conditioned on state and base action. No extra change in residual_sac for this; just ensure the observation dict passed to the agent always has `base_action` at collection and eval.

**Concrete ResIP-DSRL changes:**

- **train_resip_dsrl.py:** Use `ResidualSACLearner` instead of `PixelSACLearner`. Remove any kwargs that only existed for the entropy/temperature/ResIP hacks (e.g. `entropy_warmup_steps`, `update_entropy`, `action_l2_weight` passed into `agent.update`, and any `target_entropy` / `use_entropy` if ResidualSACLearner no longer uses them). Keep the same observation/action spaces and dummy env.
- **train_utils_resip_dsrl.py:**
  - **Exploration:** `collect_traj_resip_dsrl` continues to use `agent.sample_actions(obs_dict)` to get the delta. No change except possibly a print: “Exploration: using sample_actions (stochastic).”
  - **Eval:** `perform_control_eval_resip_dsrl` must use **`agent.eval_actions(obs_dict)`** instead of `agent.sample_actions(obs_dict)` so that evaluation is deterministic (mean prediction). Add a one-time print or comment: “Eval: using eval_actions (deterministic mean).”
  - **Training loop:** Call `agent.update(batch)` with no `step`, `action_l2_weight`, or `update_entropy` (ResidualSACLearner has a single, simple `update(batch)`). Remove the logic that toggles `update_entropy` and `action_l2_weight` after first success (those were ResIP hacks; with fixed std and no entropy, we don’t need them).
- **run_resip_dsrl.py:** No structural change; it just launches the ResIP-DSRL training. After the above, exploration = stochastic (sample_actions), eval = deterministic (eval_actions).

---

## 5. Fail-hard and clarity

- Do **not** use try/except to swallow errors that might be relevant. If a required key is missing or the wrong method is used, let the code raise.
- When in doubt, add **print** statements (e.g. “ResidualSACLearner: fixed_std=0.05”, “Eval: using eval_actions”, “Exploration: using sample_actions”) rather than silent branches.
- Keep residual_sac and resip_dsrl as **simple, correct, and clean** as possible; remove obsolete hacks so that behavior is easy to reason about.

---

## Summary checklist

- [x] ResidualSACLearner uses a fixed-std (0.05) policy; all related code fenced.
- [x] No Temperature in ResidualSACLearner; actor loss is -q.mean(); actor_updater has no entropy/temp; changes fenced.
- [x] Eval uses `eval_actions` (deterministic); exploration uses `sample_actions` (stochastic); confirmed in resip_dsrl.
- [x] ResIP-DSRL uses ResidualSACLearner only; update(batch) only; no update_entropy/action_l2_weight/entropy_warmup_steps.
- [x] No try/except swallowing; prints where helpful; fail hard on misuse.

---

## Confirmation: run_resip_dsrl and ResIP-DSRL flow

- **run_resip_dsrl.py** invokes `residual_action.resip_dsrl.launch_train_resip_dsrl` for each task (e.g. LIBERO). It does not contain eval/exploration logic itself.
- **Exploration:** In `trajwise_alternating_training_loop_resip_dsrl`, each trajectory is collected via `collect_traj_resip_dsrl`, which uses **`agent.sample_actions(obs_dict)`** (stochastic). So exploration gathers stochastic exploration trajectories.
- **Controlled evaluation:** When `i % eval_interval == 0`, the loop calls `perform_control_eval_resip_dsrl`, which uses **`agent.eval_actions(obs_dict)`** (deterministic mean). So controlled evaluation predicts the mean only.
- No try/except is used to swallow errors; optional one-time prints confirm which path is used (“ResIP exploration: using sample_actions”, “ResIP eval: using eval_actions”).
