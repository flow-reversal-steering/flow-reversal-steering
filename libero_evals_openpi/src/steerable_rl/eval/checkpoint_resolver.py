"""Resolve checkpoint_map.json entries to policy load parameters."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


class OpenPIRootError(RuntimeError):
    """OPENPI_ROOT is missing or invalid."""


@dataclass
class ResolvedPolicy:
    name: str
    model_family: str
    pretrained_checkpoint: str
    flip_horizontally: bool


def _checkpoint_map_path() -> Path:
    return Path(__file__).resolve().parents[3] / "checkpoint_map.json"


def require_openpi_root() -> Path:
    """Return OPENPI_ROOT; fail hard if unset or not an existing directory."""
    raw = os.environ.get("OPENPI_ROOT", "").strip()
    if not raw:
        raise OpenPIRootError(
            "OPENPI_ROOT environment variable must be set to the flow-reversal-steering repository root "
            "(e.g. export OPENPI_ROOT=/path/to/flow-reversal-steering)."
        )
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise OpenPIRootError(f"OPENPI_ROOT is not an existing directory: {root}")
    return root


def load_checkpoint_map() -> dict:
    with open(_checkpoint_map_path()) as f:
        return json.load(f)


def _is_valid_checkpoint_dir(path: Path) -> bool:
    """True if directory looks like an OpenPI checkpoint (JAX or PyTorch)."""
    if not path.is_dir():
        return False
    if (path / "params").is_dir():
        return True
    if (path / "model.safetensors").is_file():
        return True
    return False


def _parse_gs_checkpoint_path(gcs_url: str) -> tuple[str, str | None]:
    """Extract (model_name, step) from a gs:// URL.

    Examples:
        gs://openpi-assets/checkpoints/pi05_libero/7999 -> ("pi05_libero", "7999")
        gs://openpi-assets/checkpoints/pi05_libero -> ("pi05_libero", None)
    """
    if not gcs_url.startswith("gs://"):
        return "", None
    path_parts = gcs_url[5:].split("/")
    if len(path_parts) < 2:
        return "", None
    rest = path_parts[1:]
    if not rest:
        return "", None
    if rest[-1].isdigit():
        step = rest[-1]
        model_name = rest[-2] if len(rest) >= 2 else rest[-1]
        return model_name, step
    return rest[-1], None


def _local_checkpoint_path(
    openpi_root: Path,
    model_family: str,
    model_name: str,
    step: str | None,
) -> Path:
    """Exact local path: OPENPI_ROOT/checkpoints/{model_family}/{model_name}/[{step}]."""
    path = openpi_root / "checkpoints" / model_family / model_name
    if step is not None:
        path = path / step
    return path


def resolve_checkpoint_path(
    checkpoint: str,
    model_family: str,
    *,
    openpi_root: Path | None = None,
) -> str:
    """Prefer a local checkpoint under OPENPI_ROOT before remote download.

    OPENPI_ROOT must be set in the environment and must exist. There is no
    fallback that infers the repo root from this file's location.

    Layout::
        {OPENPI_ROOT}/checkpoints/{model_family}/{model_name}/[{step}]

    If that exact directory exists and contains a valid checkpoint, it is used.
    Otherwise the original gs:// URI is returned for ``download.maybe_download``.
    """
    checkpoint = checkpoint.strip()
    if not checkpoint:
        return checkpoint

    if not checkpoint.startswith("gs://"):
        local = Path(checkpoint).expanduser()
        if not local.is_absolute():
            local = (openpi_root if openpi_root is not None else require_openpi_root()) / local
        if local.is_dir() and _is_valid_checkpoint_dir(local):
            logger.info("Using local checkpoint: %s", local)
            return str(local.resolve())
        raise FileNotFoundError(
            f"Checkpoint directory is missing or incomplete: {local}. "
            "Set OPENPI_CHECKPOINT_OVERRIDE_<POLICY> to a directory that contains params/."
        )

    root = openpi_root if openpi_root is not None else require_openpi_root()
    model_name, step = _parse_gs_checkpoint_path(checkpoint)
    if not model_name:
        return checkpoint

    candidate = _local_checkpoint_path(root, model_family, model_name, step)
    if _is_valid_checkpoint_dir(candidate):
        resolved = candidate.resolve()
        logger.info(
            "Using local checkpoint at %s (skipped download of %s)",
            resolved,
            checkpoint,
        )
        return str(resolved)

    logger.info("No local checkpoint at %s; using remote URI %s", candidate, checkpoint)
    return checkpoint


def resolve_policy(key: str | None) -> ResolvedPolicy | None:
    if key is None:
        return None
    checkpoint_map = load_checkpoint_map()
    if key not in checkpoint_map:
        raise KeyError(f"Unknown checkpoint_map key: {key!r}. Available: {list(checkpoint_map)}")

    entry = checkpoint_map[key]
    override_env = f"OPENPI_CHECKPOINT_OVERRIDE_{key.upper()}"
    checkpoint = os.environ.get(override_env, entry["pretrained_checkpoint"])
    if override_env in os.environ:
        logger.info(
            "Checkpoint for %r from %s (not checkpoint_map pretrained_checkpoint)",
            key,
            override_env,
        )
    else:
        logger.info(
            "Checkpoint for %r from checkpoint_map (model_family=%s)",
            key,
            entry["model_family"],
        )
    model_family = entry["model_family"]
    checkpoint = resolve_checkpoint_path(checkpoint, model_family)
    logger.info("Policy %r: final checkpoint path / URI passed to loader: %s", key, checkpoint)

    return ResolvedPolicy(
        name=key,
        model_family=model_family,
        pretrained_checkpoint=checkpoint,
        flip_horizontally=bool(entry.get("flip_horizontally", True)),
    )
