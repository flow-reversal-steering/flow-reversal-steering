"""Semantic output directory names for eval rollouts and logs."""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from pathlib import Path

from steerable_rl.eval.config import ExperimentConfig

logger = logging.getLogger(__name__)

RUN_SESSION_ENV = "LIBERO_EVAL_RUN_SESSION_ID"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def session_id_from_env() -> str | None:
    raw = os.environ.get(RUN_SESSION_ENV, "").strip()
    if not raw:
        return None
    if not _SESSION_ID_RE.fullmatch(raw):
        logger.warning(
            "%s must match [A-Za-z0-9_.-]+; ignoring invalid value",
            RUN_SESSION_ENV,
        )
        return None
    return raw


def conf_output_label(cfg: ExperimentConfig) -> str:
    """Filesystem-safe label from conf path, e.g. ``base__libero_splits_all``."""
    if cfg.conf_path is None:
        return (cfg.type or "run").replace("/", "_")
    parts = cfg.conf_path.resolve().parts
    if "conf" in parts:
        i = parts.index("conf")
        rel = parts[i + 1 :]
        if rel:
            return "__".join(rel).removesuffix(".yaml").removesuffix(".yml")
    return cfg.conf_path.stem


def build_run_session_id(cfg: ExperimentConfig) -> str:
    """``rollouts/<id>/`` and ``logs/<id>/`` — conf name, debug/headless flags, timestamp."""
    override = session_id_from_env()
    if override is not None:
        return override

    conf = conf_output_label(cfg)
    debug = "debug1" if cfg.debug else "debug0"
    headless = "headless1" if cfg.headless else "headless0"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    return f"{conf}__{debug}__{headless}__{stamp}-{uid}"


def output_root(cfg: ExperimentConfig, pkg_root: Path) -> Path:
    out = Path(cfg.output_dir)
    if not out.is_absolute():
        out = pkg_root / out
    return out
