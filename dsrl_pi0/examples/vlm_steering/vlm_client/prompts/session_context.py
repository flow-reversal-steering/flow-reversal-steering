"""Resolve LIBERO language goal / task text for a manual steering session directory."""

from __future__ import annotations

import json
import pathlib
from typing import Any


def _ensure_custom_libero_benchmarks_loaded() -> None:
    """No-op: v1 release uses standard LIBERO suites only."""
    return


def _coerce_task_id(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None


def _libero_task_language(benchmark_name: str, task_id: int) -> str | None:
    try:
        _ensure_custom_libero_benchmarks_loaded()
        from libero.libero import benchmark as lb

        d = lb.get_benchmark_dict()
        key = str(benchmark_name).strip().lower()
        suite_factory = d.get(key)
        if suite_factory is None:
            return None
        task = suite_factory().get_task(int(task_id))
        s = (getattr(task, "language", None) or "").strip()
        return s or None
    except Exception:
        return None


def task_description_from_session_dir(session_root: pathlib.Path | str) -> str | None:
    """Best-effort task instruction string for prompts (e.g. replacing ``__TASK__`` in verb-coords).

    Reads ``run_meta.json`` fields ``task_language``, ``task_description``, ``language_goal`` (first
    non-empty). If none are set but ``benchmark`` and ``task_id`` are present, looks up LIBERO task
    language. Returns ``None`` only when no text can be resolved (caller may treat as unspecified).
    """
    root = pathlib.Path(session_root).expanduser().resolve()
    meta_f = root / "run_meta.json"
    if not meta_f.is_file():
        return None
    try:
        meta: dict[str, Any] = json.loads(meta_f.read_text(encoding="utf-8"))
    except Exception:
        return None
    for key in (
        "task_language",
        "task_description",
        "language_goal",
        "language",
        "instruction",
        "task_instruction",
        "goal",
    ):
        v = meta.get(key)
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    bench = meta.get("benchmark")
    tid = _coerce_task_id(meta.get("task_id"))
    if bench is None or tid is None:
        return None
    return _libero_task_language(str(bench), tid)
