#!/usr/bin/env python3
"""Launch any libero_evals_openpi experiment type from a YAML conf."""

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
    parser = argparse.ArgumentParser(description="Run a libero_evals_openpi experiment.")
    parser.add_argument("--conf", required=True, type=Path)
    parser.add_argument(
        "--override",
        action="append",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values. Repeatable.",
    )
    args = parser.parse_args()

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)

    _setup_paths()
    from steerable_rl.eval.config import load_experiment_config
    from steerable_rl.eval.registry import run_experiment

    override_pairs = [pair for group in (args.override or []) for pair in group]
    overrides = _parse_override_pairs(override_pairs) if override_pairs else None
    cfg = load_experiment_config(args.conf.resolve(), overrides=overrides)
    run_experiment(cfg, _pkg_root())


if __name__ == "__main__":
    main()
