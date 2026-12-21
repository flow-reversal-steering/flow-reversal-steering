#!/usr/bin/env python3
"""Vanilla online DSRL via ``dsrl_pi0`` (no VLM steering).

Example::

    export OPENPI_ROOT=/path/to/flow-reversal-steering

    uv run python libero_evals_openpi/launcher/run_dsrl_vanilla.py \\
      --conf libero_evals_openpi/conf/dsrl/libero_90_vanilla_terminal_eval.yaml \\
      --override "task_conf.libero_90.task_ids=[37]"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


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

    from steerable_rl.eval.checkpoint_resolver import require_openpi_root
    from steerable_rl.serve.env import configure_serve_env

    require_openpi_root()
    configure_serve_env()


def _parse_override_pairs(pairs: list[str]) -> dict:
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


def main() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    parser = argparse.ArgumentParser(description="Vanilla online DSRL (dsrl_pi0)")
    parser.add_argument("--conf", required=True, type=Path)
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(h)

    _setup_paths()

    from steerable_rl.eval.config import load_experiment_config
    from steerable_rl.eval.registry import run_experiment

    conf_path = args.conf.resolve()
    overrides = _parse_override_pairs(args.override) if args.override else None
    cfg = load_experiment_config(conf_path, overrides=overrides)
    if cfg.type != "dsrl_vanilla":
        raise ValueError(f"Expected type=dsrl_vanilla, got {cfg.type!r}")

    run_experiment(cfg, _pkg_root())


if __name__ == "__main__":
    main()
