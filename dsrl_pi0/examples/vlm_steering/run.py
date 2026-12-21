#!/usr/bin/env python3
"""Unified entrypoint for the ``vlm_steering`` scripts (OmegaConf compose, no Hydra runtime).

Selects the script via the ``script`` group (default: ``displayed``); each per-script YAML carries
its ``entry`` field which names the module under ``examples.vlm_steering.scripts`` providing
``run(cfg)``.

Examples:
    # Default: displayed harness on task 58, planar prompt, OpenAI-compatible vLLM, direct mode.
    uv run python -m examples.vlm_steering.run

    # Pick a different prompt + noise mode and override an env var.
    uv run python -m examples.vlm_steering.run prompt=two_axis noise=coord_opt environment.task_id=14

    # Switch to Gemini and the interactive harness.
    uv run python -m examples.vlm_steering.run script=interactive client=gemini

    # Human-typed steering (no VLM); same envelope parse as interactive.
    uv run python -m examples.vlm_steering.run script=manual prompt=verb_coords_one_stage

    # Pass arbitrary harness overrides (dotted notation).
    uv run python -m examples.vlm_steering.run script.num_runs=5 script.checkpoint_dir=/tmp/ckpt

The list of available group values comes from the YAML files under ``vlm_steering/conf/<group>/``
(adding e.g. ``conf/prompt/my_prompt.yaml`` makes ``prompt=my_prompt`` selectable here).
"""
from __future__ import annotations

import importlib
import os
import pathlib
import sys
from typing import Sequence

if os.environ.get("OPENPI_SKIP_ENV_ASSERT", "").lower() not in {"1", "true", "yes"}:
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError(
            "[env assert] dsrl_pi0/examples/vlm_steering/run.py must run under Python 3.8 (env_libero client env). "
            "Do not run this from the base openpi env even if libero imports there."
        )

_here = pathlib.Path(__file__).resolve()
_DSR_PI0 = _here.parents[2]
_REPO_ROOT = _DSR_PI0.parent
for _p in (_REPO_ROOT, _DSR_PI0):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from examples.vlm_steering._common import compose_vlm_steering_cfg  # noqa: E402

def _resolve_entry_module(cfg) -> str:
    """Return the dotted module path under ``examples.vlm_steering.scripts`` to dispatch to.

    Each ``conf/script/<name>.yaml`` MUST declare ``entry: <module_basename>`` (we look the
    module up under ``examples.vlm_steering.scripts.<entry>``). This avoids a hard-coded
    name <-> module table.
    """
    sc = cfg.get("script") or {}
    name = sc.get("entry")
    if not name:
        raise ValueError(
            "Selected ``conf/script/*.yaml`` is missing ``entry``; add e.g. "
            "``entry: displayed_steering_libero``."
        )
    return f"examples.vlm_steering.scripts.{name}"


def main(overrides: Sequence[str] | None = None) -> None:
    cli_overrides = list(sys.argv[1:]) if overrides is None else list(overrides)
    cfg = compose_vlm_steering_cfg(cli_overrides)
    module_path = _resolve_entry_module(cfg)
    mod = importlib.import_module(module_path)
    if not hasattr(mod, "run"):
        raise AttributeError(f"{module_path} does not expose ``run(cfg)``")
    mod.run(cfg)


if __name__ == "__main__":
    main()
