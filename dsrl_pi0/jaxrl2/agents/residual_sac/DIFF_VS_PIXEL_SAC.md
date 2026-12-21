# Diff: residual_sac vs pixel_sac

## actor_updater.py

| Aspect | pixel_sac | residual_sac |
|--------|-----------|--------------|
| **update_actor** | Same in both (residual_sac fixes typo: no `from audioop import cross`). Takes `temp`, `beta`, `use_entropy`, `kl_exponent`; loss = `(use_entropy * log_probs * temp - q).mean() + kl_loss`; full logging. | Unchanged copy (shared). |
| **Extra function** | — | **update_actor_residual**: no `temp`; signature `(key, actor, critic, batch, critic_reduction)`. No cross_norm/next_dist. Loss = **(-q).mean()** only. Smaller log dict (actor_loss, q_pi_in_actor, entropy, mean_pi_norm, std_pi_norm). |

**Residual-only:** The additional function `update_actor_residual` (no temperature/entropy/KL; maximize Q only).

---

## critic_updater.py

| Aspect | pixel_sac | residual_sac |
|--------|-----------|--------------|
| **update_critic** | Takes `temp`, `backup_entropy`; if `backup_entropy`: `target_q -= discount * masks * temp * next_log_probs`. Full logging. | Identical copy (shared). |
| **Extra function** | — | **update_critic_residual**: no `temp`; signature `(key, actor, critic, target_critic, batch, discount, critic_reduction)`. **No backup_entropy** branch. Fewer log keys. |

**Residual-only:** The additional function `update_critic_residual` (no temp; target_q = r + discount * masks * next_q only).

---

## residual_sac_learner.py vs pixel_sac_learner.py

| Aspect | pixel_sac_learner | residual_sac_learner |
|--------|-------------------|----------------------|
| **Imports** | update_actor, update_critic, update_temperature, Temperature, LearnedStd* policies | update_actor_residual, update_critic_residual, **FixedStdTanhNormalPolicy** (no temp/temperature) |
| **_update_jit** | Takes `temp`, `target_entropy`, `beta`, `use_entropy`, `kl_exponent`. Calls update_critic(..., temp, ...), update_actor(..., temp, ...), update_temperature. Returns (rng, actor, critic, target_params, **new_temp**, {**alpha_info}). | No `temp`/target_entropy/beta/use_entropy/kl_exponent. Calls **update_critic_residual**, **update_actor_residual**. No update_temperature. Returns 5-tuple (no new_temp), info without alpha_info. |
| **Class / __init__** | PixelSACLearner. temp_lr, init_temperature, num_qs, target_entropy, tanh_distribution, constrained_policy, std_init_scale, beta, use_entropy, kl_exponent. Creates Temperature, policy from LearnedStd*. 4 rng keys (actor, critic, temp). | ResidualSACLearner. No temp_lr/init_temperature/target_entropy/tanh_distribution/constrained_policy/std_init_scale/beta/use_entropy/kl_exponent. **fixed_std** param. No Temperature. Policy = **FixedStdTanhNormalPolicy**. 3 rng keys. |
| **update()** | Passes step, temp, target_entropy, beta, use_entropy, kl_exponent; updates self._temp. | **update(batch)** only; no temp. |
| **_save_dict / restore_checkpoint** | Includes 'temp'; restores _temp. | No temp. |
| **Rest** | perform_eval, make_value_reward_visulization, get_value, np_unstack, make_visual | Identical (shared). |

**Residual-only:** Different imports; _update_jit signature and body (residual updaters, no temp/alpha); ResidualSACLearner __init__ (no temp, FixedStdTanhNormalPolicy, fewer kwargs); update() signature; _save_dict/restore_checkpoint (no temp).
