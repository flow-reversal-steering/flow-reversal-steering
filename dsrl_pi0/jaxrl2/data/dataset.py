"""Minimal DatasetDict used by the vendored pixel-SAC learners."""

from __future__ import annotations

from flax.core import FrozenDict


class DatasetDict(FrozenDict):
    """Frozen batch dict. ``copy(add_or_replace=...)`` matches the learner call sites."""
