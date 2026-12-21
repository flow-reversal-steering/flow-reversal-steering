"""DSRL + VLM cold-start settings (maps to ``dsrl_pi0`` launch CLI)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class DsrlTrainingConfig:
    """Phase 1–4 knobs for ``dsrl_pi0.examples.vlm_steering.training.launch_train_with_vlm_steering``."""

    # Phase 1 (FRS cold-start): run at least ``steering_min_trials``; then stop if any
    # success, else continue until the first success (cap ``steering_max_trials``).
    steering_min_trials: int = 10
    steering_max_trials: int = 20
    phase1_omit_failures_from_rl_buffer: bool = False
    render_phase1: bool = False
    vlm_steering_max_timesteps: int = 60

    # DSRL loop (Phases 2–4).
    max_steps: int = 600_000
    batch_size: int = 16
    query_freq: int = 10
    resize_image: int = 84
    delay: int = 10
    start_online_updates: int = 1000
    multi_grad_step: int = 10
    log_interval: int = 500
    eval_interval: int = 50_000
    checkpoint_interval: int = 50_000
    eval_episodes: int = 15
    use_eval_interval_schedule: bool = False
    exploration_outcome_window: int = 50
    dsbc_steps: int = 0
    critic_warmup_steps: int = 0
    bc_mode: str = "success"
    bc_weight: float = 0.0
    bc_weight_decay_halve_on_exploration_success: bool = False
    phase12_eval_interval: int = 500

    # SAC noise actor.
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    beta: float = 0.005
    tanh_distribution: int = 1
    std_init_scale: float = 1e-2
    use_entropy: int = 0
    # Paper DSBC / easy DSRL tanh clip. Exported as the CLIP env var for the SAC actor.
    clip: float = 1.0
    # Residual RL (PLD-style) max edit distance.
    action_magnitude: float = 0.5
    # Standard BC / DSBC gradient steps when those launchers are used.
    bc_max_steps: int = 12500
    robometer_server_url: str = ""
    robometer_reward_mode: str = "progress"

    # Logging.
    exp_dir: str = "logs_dsrl"
    wandb_project: str = "dsrl_vlm_steering"
    launch_group_id: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> DsrlTrainingConfig:
        if not raw:
            return cls()
        raw = dict(raw)
        # Legacy yaml keys.
        if "steering_min_successes" in raw and "steering_min_trials" not in raw:
            raw["steering_min_trials"] = raw.pop("steering_min_successes")
        if "steering_max_trajs" in raw and "steering_max_trials" not in raw:
            raw["steering_max_trials"] = raw.pop("steering_max_trajs")
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in known:
                continue
            if key == "hidden_dims" and isinstance(value, list):
                kwargs[key] = tuple(int(x) for x in value)
            else:
                kwargs[key] = value
        cfg = cls(**kwargs)
        if cfg.steering_min_trials > cfg.steering_max_trials:
            raise ValueError(
                f"steering_min_trials ({cfg.steering_min_trials}) must be <= "
                f"steering_max_trials ({cfg.steering_max_trials})"
            )
        return cfg
