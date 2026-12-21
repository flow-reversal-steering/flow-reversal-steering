"""Dispatch experiment type to the appropriate runner."""

from __future__ import annotations

from pathlib import Path

from steerable_rl.eval.base_runner import run_base_eval
from steerable_rl.eval.config import ExperimentConfig
from steerable_rl.eval.parallel_runner import run_eval_parallel_workers
from steerable_rl.dsrl.launch import (
    run_dsrl_residual_training,
    run_dsrl_vanilla_training,
    run_dsrl_vlm_training,
    run_standard_bc_training,
)
from steerable_rl.eval.expert_runner import run_expert_eval
from steerable_rl.eval.vlm_runner import run_vlm_eval


def run_experiment(
    cfg: ExperimentConfig,
    pkg_root: Path,
    *,
    cli_override_pairs: list[str] | None = None,
) -> None:
    if cfg.type in ("base", "vlm_eval") and cfg.parallel_processes > 1:
        run_eval_parallel_workers(
            cfg,
            pkg_root,
            cli_override_pairs=cli_override_pairs,
        )
        return

    if cfg.type == "base":
        policy = cfg.resolve_base_policy()
        run_base_eval(cfg, policy, pkg_root)
    elif cfg.type == "expert":
        if cfg.parallel_processes > 1:
            raise NotImplementedError(
                "parallel_processes > 1 is only implemented for type=base|vlm_eval"
            )
        base = cfg.resolve_base_policy()
        expert = cfg.resolve_expert_policy()
        if expert is None:
            raise ValueError("type=expert requires expert_policy in checkpoint_map")
        run_expert_eval(cfg, base, expert, cfg.resolve_expert_steering(), pkg_root)
    elif cfg.type == "vlm_eval":
        policy = cfg.resolve_base_policy()
        run_vlm_eval(cfg, policy, cfg.resolve_vlm_steering(), pkg_root)
    elif cfg.type == "dsrl_vlm":
        if cfg.parallel_processes > 1:
            raise NotImplementedError(
                "parallel_processes > 1 is only implemented for type=base|vlm_eval"
            )
        policy = cfg.resolve_base_policy()
        run_dsrl_vlm_training(
            cfg, policy, cfg.resolve_dsrl_training(), cfg.resolve_vlm_steering(), pkg_root
        )
    elif cfg.type == "dsrl_vanilla":
        if cfg.parallel_processes > 1:
            raise NotImplementedError(
                "parallel_processes > 1 is only implemented for type=base|vlm_eval"
            )
        policy = cfg.resolve_base_policy()
        run_dsrl_vanilla_training(cfg, policy, cfg.resolve_dsrl_training(), pkg_root)
    elif cfg.type == "dsrl_residual":
        if cfg.parallel_processes > 1:
            raise NotImplementedError(
                "parallel_processes > 1 is only implemented for type=base|vlm_eval"
            )
        policy = cfg.resolve_base_policy()
        run_dsrl_residual_training(cfg, policy, cfg.resolve_dsrl_training(), pkg_root)
    elif cfg.type == "standard_bc":
        if cfg.parallel_processes > 1:
            raise NotImplementedError(
                "parallel_processes > 1 is only implemented for type=base|vlm_eval"
            )
        policy = cfg.resolve_base_policy()
        run_standard_bc_training(
            cfg, policy, cfg.resolve_dsrl_training(), cfg.resolve_vlm_steering(), pkg_root
        )
    else:
        raise ValueError(f"Unknown experiment type: {cfg.type!r}")


def run_experiment_via_websocket(
    cfg: ExperimentConfig,
    pkg_root: Path,
    *,
    host: str,
    port: int,
    cli_override_pairs: list[str] | None = None,
) -> None:
    """Run base eval connecting to ``scripts/serve_policy.py`` listening on ``host:port``."""
    _ = cli_override_pairs  # reserved for symmetry with worker plumbing
    if cfg.type != "base":
        raise ValueError(f"websocket eval only implemented for type=base, got {cfg.type!r}")
    if cfg.parallel_processes > 1:
        raise ValueError(
            "run_experiment_via_websocket expects parallel_processes<=1 "
            "(multiple workers need one server/port each; not wired yet)."
        )
    policy = cfg.resolve_base_policy()
    run_base_eval(cfg, policy, pkg_root, websocket_host=host, websocket_port=port)
