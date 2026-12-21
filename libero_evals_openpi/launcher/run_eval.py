#!/usr/bin/env python3
"""Unified CLI for libero_evals_openpi experiments (``type: base`` and ``type: vlm_eval``)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


def _ensure_eval_logging_visible() -> None:
    """So checkpoint resolve / OpenPI download / load logs appear when using this launcher."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _setup_paths() -> None:
    repo = _repo_root()
    pkg = _pkg_root()
    src = pkg / "src"
    for p in (str(repo), str(src)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from steerable_rl.eval import require_openpi_root
    from steerable_rl.serve.env import configure_serve_env

    require_openpi_root()
    configure_serve_env()


def _parse_override_pairs(pairs: list[str]) -> dict:
    """Parse key=value overrides; supports dotted keys."""
    import yaml

    result: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid override {pair!r}; expected key=value")
        key, raw = pair.split("=", 1)
        value = yaml.safe_load(raw)
        parts = key.split(".")
        cursor = result
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return result


def _validate_experiment(cfg) -> None:
    if cfg.type not in ("base", "vlm_eval"):
        raise ValueError(
            f"run_eval supports type=base and type=vlm_eval; got {cfg.type!r}."
        )
    if cfg.type == "vlm_eval":
        steer = cfg.resolve_vlm_steering()
        if steer.backend == "gemini" and not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY is required when vlm.backend=gemini "
                "(or unset backend / model_preset=gemini_er2)."
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a libero_evals_openpi experiment from conf/ (base or vlm_eval)."
    )
    parser.add_argument(
        "--conf",
        required=True,
        type=Path,
        help="Experiment YAML under libero_evals_openpi/conf/ (e.g. conf/base/ or conf/vlm/).",
    )
    parser.add_argument(
        "--override",
        action="append",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values (repeatable), e.g. "
        "--override debug=true --override task_conf.libero_90.task_ids=[13]",
    )
    args = parser.parse_args()

    _ensure_eval_logging_visible()
    _setup_paths()

    from steerable_rl.eval.config import load_experiment_config
    from steerable_rl.eval.registry import run_experiment

    conf_path = args.conf.resolve()
    if not conf_path.is_file():
        raise FileNotFoundError(f"Config not found: {conf_path}")

    # action=append + nargs="+" -> list[list[str]]; flatten so repeated --override work.
    override_pairs = [p for group in (args.override or []) for p in group]
    overrides = _parse_override_pairs(override_pairs) if override_pairs else None
    cfg = load_experiment_config(conf_path, overrides=overrides)
    _validate_experiment(cfg)

    if cfg.type == "vlm_eval":
        task_summary = {
            name: (spec.task_ids if spec.task_ids is not None else "all")
            for name, spec in cfg.task_conf.items()
        }
        print(
            f"Running vlm_eval base_policy={cfg.base_policy} "
            f"prompt_settings={cfg.vlm.get('prompt_settings')} "
            f"debug={cfg.debug} headless={cfg.headless} "
            f"task_conf={task_summary}",
            flush=True,
        )
    else:
        print(
            f"Running base eval base_policy={cfg.base_policy} "
            f"debug={cfg.debug} headless={cfg.headless}",
            flush=True,
        )

    run_experiment(cfg, _pkg_root(), cli_override_pairs=override_pairs or None)


if __name__ == "__main__":
    main()
