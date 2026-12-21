#!/usr/bin/env python3
"""DSRL with FRS+VLM cold-start (libero_evals_openpi), then RL via ``dsrl_pi0``.

Phase 1: FRS+VLM steering cold-start (same pipeline as ``type: vlm_eval``).
Phase 4: online SAC via ``dsrl_pi0``.

Requires vendored ``dsrl_pi0`` and Pi0 with ``reconstruct_noise``.
Runs on one IRIS A6000 or L40S (set ``CUDA_VISIBLE_DEVICES``).

Example::

    export OPENPI_ROOT=/path/to/flow-reversal-steering
    export GEMINI_API_KEY=...

    # Easy: paper 15-task LIBERO-90 split
    uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \\
      --conf libero_evals_openpi/conf/dsrl/easy.yaml

    # Hard: paper 10-task LIBERO-90 split
    uv run python libero_evals_openpi/launcher/run_dsrl_vlm_steering.py \\
      --conf libero_evals_openpi/conf/dsrl/hard.yaml

    # Fewer tasks, same hyperparameters: easy_debug.yaml / hard_debug.yaml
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
    parser = argparse.ArgumentParser(description="DSRL + VLM steering cold-start (dsrl_pi0)")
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
    if cfg.type != "dsrl_vlm":
        raise ValueError(f"Expected type=dsrl_vlm, got {cfg.type!r}")

    run_experiment(cfg, _pkg_root())


if __name__ == "__main__":
    main()
