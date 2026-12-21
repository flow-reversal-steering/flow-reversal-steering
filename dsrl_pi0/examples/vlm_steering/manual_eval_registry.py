"""YAML registry of manual-steering sessions for multi-benchmark Gemini (or other) VLM eval UIs.

Each **benchmark** groups one or more **session** directories (each with ``images/``,
``steering_events.jsonl``, ``run_meta.json``). Paths are relative to ``registry.root`` or absolute.
"""
from __future__ import annotations

import json
import os
import pathlib
from collections import defaultdict
from typing import Any

from omegaconf import OmegaConf

__all__ = [
    "load_registry",
    "save_registry",
    "registry_root_dir",
    "list_benchmarks_payload",
    "iter_selected_sessions",
    "list_session_image_basenames",
    "infer_display_setting_indices_for_sessions",
    "aggregate_registry_metrics",
    "registry_rate_tables",
    "sort_display_setting_keys",
    "parse_session_entry",
    "session_entry_to_yaml",
]


def infer_display_setting_indices_for_sessions(
    sessions: list[tuple[str, str, pathlib.Path, frozenset[str] | None]],
) -> list[int]:
    """Union of ``s#`` indices implied by image filenames across all sessions (registry eval).

    Parses ``*_s{n}`` before the image extension (same as eval). Respects ``include_images`` when
    set (non-empty). If a session has no matching images but has ``manual_preview_settings`` in
    ``run_meta.json``, uses ``0 .. len(settings)-1``. If that length is unknown, uses ``[0]``.
    """
    indices: set[int] = set()
    for _bid, _blab, sroot, inc_names in sessions:
        if inc_names is not None and len(inc_names) == 0:
            continue
        meta_f = sroot / "run_meta.json"
        n_meta = 1
        if meta_f.is_file():
            try:
                m = json.loads(meta_f.read_text(encoding="utf-8"))
                raw = m.get("manual_preview_settings", [[]])
                if isinstance(raw, list) and len(raw) > 0:
                    n_meta = len(raw)
            except Exception:
                pass
        any_eligible = False
        for name in list_session_image_basenames(sroot):
            if inc_names is not None and len(inc_names) > 0 and name not in inc_names:
                continue
            any_eligible = True
            stem = pathlib.Path(name).stem
            si = 0
            if "_s" in stem:
                try:
                    si = int(stem.rsplit("_s", 1)[1])
                except ValueError:
                    si = 0
            indices.add(si)
        if not any_eligible:
            for j in range(max(1, n_meta)):
                indices.add(j)
    if not indices:
        indices.add(0)
    return sorted(indices)


def load_registry(path: pathlib.Path) -> dict[str, Any]:
    raw = OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Registry must be a mapping, got {type(raw)}")
    return raw


def save_registry(path: pathlib.Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(data), str(path))


def _relpath_under(base: pathlib.Path, target: pathlib.Path) -> str:
    try:
        return str(pathlib.Path(target.resolve()).relative_to(base.resolve()))
    except ValueError:
        return str(target.resolve())


def parse_session_entry(
    entry: Any,
    *,
    registry_root: pathlib.Path,
) -> tuple[str, pathlib.Path, frozenset[str] | None]:
    """Return ``(relpath_for_display, resolved_session_dir, include_images_or_None)``.

    * **str** — whole session (no per-image filter).
    * **dict** with ``path`` / ``relpath`` / ``session`` — optional ``include_images``: list of
      basenames (must match files under ``images/``). Empty list means no images selected.
    """
    if isinstance(entry, str):
        rel_s = str(entry).strip()
        if not rel_s:
            raise ValueError("empty session path")
        sp = pathlib.Path(rel_s).expanduser()
        sess = sp.resolve() if sp.is_absolute() else (registry_root / sp).resolve()
        return rel_s, sess, None
    if isinstance(entry, dict):
        rel_s = str(
            entry.get("path") or entry.get("relpath") or entry.get("session") or ""
        ).strip()
        if not rel_s:
            raise ValueError("session dict missing path/relpath/session")
        sp = pathlib.Path(rel_s).expanduser()
        sess = sp.resolve() if sp.is_absolute() else (registry_root / sp).resolve()
        raw_inc = entry.get("include_images")
        if raw_inc is None:
            return rel_s, sess, None
        if not isinstance(raw_inc, list):
            raise ValueError("include_images must be a list of filename strings")
        names = [str(x).strip() for x in raw_inc if str(x).strip()]
        return rel_s, sess, frozenset(names)
    raise ValueError(f"invalid session entry type: {type(entry)}")


def session_entry_to_yaml(
    *,
    registry_root: pathlib.Path,
    session_dir: pathlib.Path,
    include_images: set[str] | None,
    all_basenames: frozenset[str],
) -> str | dict[str, Any]:
    """Serialize one session for ``sessions:`` list; use string if all images included."""
    rel = _relpath_under(registry_root, session_dir)
    if include_images is None:
        return rel
    if len(include_images) == 0:
        return {"path": rel, "include_images": []}
    if include_images == set(all_basenames):
        return rel
    return {"path": rel, "include_images": sorted(include_images)}


def list_session_image_basenames(session_dir: pathlib.Path) -> list[str]:
    """Sorted PNG/JPEG basenames under ``session_dir/images/``."""
    img = pathlib.Path(session_dir).expanduser().resolve() / "images"
    if not img.is_dir():
        return []
    ex = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    out = sorted(
        p.name for p in img.iterdir() if p.is_file() and p.suffix.lower() in ex
    )
    return out


def registry_root_dir(registry: dict[str, Any], *, openpi_root: pathlib.Path) -> pathlib.Path:
    r = str(registry.get("root") or ".").strip() or "."
    p = pathlib.Path(r).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (openpi_root / p).resolve()


def list_benchmarks_payload(registry: dict[str, Any], *, openpi_root: pathlib.Path) -> list[dict[str, Any]]:
    root = registry_root_dir(registry, openpi_root=openpi_root)
    out: list[dict[str, Any]] = []
    for b in list(registry.get("benchmarks") or []):
        if not isinstance(b, dict):
            continue
        bid = str(b.get("id", "")).strip() or "unnamed"
        label = str(b.get("label", bid)).strip()
        sessions_in: list[Any] = list(b.get("sessions") or [])
        sessions_out: list[dict[str, Any]] = []
        for rel in sessions_in:
            try:
                rel_disp, sess, inc = parse_session_entry(rel, registry_root=root)
            except Exception as e:
                sessions_out.append(
                    {
                        "relpath": str(rel),
                        "resolved": "",
                        "task_id": None,
                        "ok": False,
                        "error": str(e),
                    }
                )
                continue
            meta_f = sess / "run_meta.json"
            task_id: int | None = None
            ok = (sess / "images").is_dir() and (sess / "steering_events.jsonl").is_file()
            if meta_f.is_file():
                try:
                    meta = json.loads(meta_f.read_text(encoding="utf-8"))
                    task_id = int(meta.get("task_id")) if meta.get("task_id") is not None else None
                except Exception:
                    task_id = None
            all_im = frozenset(list_session_image_basenames(sess))
            n_sel = len(all_im) if inc is None else len(inc & all_im)
            sessions_out.append(
                {
                    "relpath": rel_disp,
                    "resolved": str(sess),
                    "task_id": task_id,
                    "ok": bool(ok),
                    "n_images_total": len(all_im),
                    "n_images_in_registry": n_sel,
                    "filtered": inc is not None,
                }
            )
        out.append({"id": bid, "label": label, "sessions": sessions_out})
    return out


def iter_selected_sessions(
    registry: dict[str, Any],
    benchmark_ids: set[str],
    *,
    openpi_root: pathlib.Path,
) -> list[tuple[str, str, pathlib.Path, frozenset[str] | None]]:
    """Return ``(benchmark_id, benchmark_label, session_path, include_images_or_None)``.

    ``include_images`` is a frozenset of basenames when the registry entry lists explicit
    ``include_images``; ``None`` means evaluate every image in the session (subject to display
    settings in the eval harness).
    """
    root = registry_root_dir(registry, openpi_root=openpi_root)
    out: list[tuple[str, str, pathlib.Path, frozenset[str] | None]] = []
    for b in list(registry.get("benchmarks") or []):
        if not isinstance(b, dict):
            continue
        bid = str(b.get("id", "")).strip() or "unnamed"
        if benchmark_ids and bid not in benchmark_ids:
            continue
        label = str(b.get("label", bid)).strip()
        for rel in list(b.get("sessions") or []):
            try:
                _rel_disp, sess, inc = parse_session_entry(rel, registry_root=root)
            except Exception:
                continue
            out.append((bid, label, sess, inc))
    return out


def sort_display_setting_keys(keys: list[str]) -> list[str]:
    """Sort ``s0``, ``s1``, ``s12`` numerically; other keys alphabetically after."""

    def sk(k: str) -> tuple[int, int, str]:
        if k.startswith("s") and len(k) > 1 and k[1:].isdigit():
            return (0, int(k[1:]), k)
        return (1, 0, k)

    return sorted(keys, key=sk)


def registry_rate_tables(rows: list[dict[str, Any]], *, match_key: str) -> dict[str, Any]:
    """Aggregate ``n`` / ``matches`` / ``match_pct`` by task, benchmark, display, and benchmark×display."""
    by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "matches": 0})
    by_bench: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "matches": 0})
    by_display: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "matches": 0})
    bench_by_ds: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"n": 0, "matches": 0})
    )
    for r in rows:
        tid = str(r.get("task_id", "?"))
        bid = str(r.get("benchmark_id", "?"))
        ds = str(r.get("display_setting", "?"))
        by_task[tid]["n"] += 1
        by_bench[bid]["n"] += 1
        by_display[ds]["n"] += 1
        bench_by_ds[bid][ds]["n"] += 1
        if r.get(match_key) is True:
            by_task[tid]["matches"] += 1
            by_bench[bid]["matches"] += 1
            by_display[ds]["matches"] += 1
            bench_by_ds[bid][ds]["matches"] += 1

    def _fmt(d: dict[str, dict[str, int]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in sorted(d.keys(), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x)):
            v = d[k]
            n, m = int(v["n"]), int(v["matches"])
            out[k] = {"n": n, "matches": m, "match_pct": round(100.0 * m / n, 1) if n else 0.0}
        return out

    def _fmt_by_display(d: dict[str, dict[str, int]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in sort_display_setting_keys(list(d.keys())):
            v = d[k]
            n, m = int(v["n"]), int(v["matches"])
            out[k] = {"n": n, "matches": m, "match_pct": round(100.0 * m / n, 1) if n else 0.0}
        return out

    def _fmt_benchmark_by_display(
        nested: dict[str, dict[str, dict[str, int]]],
    ) -> dict[str, Any]:
        out_outer: dict[str, Any] = {}
        for bid in sorted(
            nested.keys(),
            key=lambda x: (not str(x).isdigit(), int(x) if str(x).isdigit() else 0, str(x)),
        ):
            ds_map = nested[bid]
            inner_out: dict[str, Any] = {}
            for ds in sort_display_setting_keys(list(ds_map.keys())):
                v = ds_map[ds]
                n, m = int(v["n"]), int(v["matches"])
                inner_out[ds] = {
                    "n": n,
                    "matches": m,
                    "match_pct": round(100.0 * m / n, 1) if n else 0.0,
                }
            out_outer[str(bid)] = inner_out
        return out_outer

    return {
        "by_task": _fmt(by_task),
        "by_benchmark": _fmt(by_bench),
        "by_benchmark_by_display": _fmt_benchmark_by_display(bench_by_ds),
        "by_display": _fmt_by_display(by_display),
    }


def aggregate_registry_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact (full JSON) and verb-only rate tables; mismatches use exact match only."""
    exact = registry_rate_tables(rows, match_key="match")
    verb = registry_rate_tables(rows, match_key="verb_match")

    mism: list[dict[str, Any]] = []
    for r in rows:
        if r.get("match") is True:
            continue
        mism.append(
            {
                "task_id": r.get("task_id"),
                "image": r.get("image"),
                "session_dir": r.get("session_dir"),
                "benchmark_id": r.get("benchmark_id"),
                "benchmark_label": r.get("benchmark_label"),
                "display_setting": r.get("display_setting"),
                "ground_truth_json": r.get("ground_truth_json"),
                "predicted_json": r.get("predicted_json"),
            }
        )

    # Consolidate by (task_id, image, display_setting) → union benchmark ids
    keyed: dict[tuple[Any, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in mism:
        tid = r.get("task_id")
        key = (tid, str(r.get("image", "")), str(r.get("display_setting", "")))
        keyed[key].append(r)
    mismatches_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (tid, img, ds), rs in keyed.items():
        tid_s = str(tid if tid is not None else "?")
        bids = sorted({str(x.get("benchmark_id")) for x in rs if x.get("benchmark_id")})
        sess_dirs = sorted({str(x.get("session_dir")) for x in rs if x.get("session_dir")})
        mismatches_by_task[tid_s].append(
            {
                "image": img,
                "display_setting": ds,
                "benchmarks": bids,
                "session_dirs": sess_dirs,
                "ground_truth_json": rs[0].get("ground_truth_json") if rs else "",
                "predicted_json": rs[0].get("predicted_json") if rs else "",
            }
        )
    for tid in mismatches_by_task:
        mismatches_by_task[tid].sort(key=lambda x: (x.get("image") or "", x.get("display_setting") or ""))

    return {
        **exact,
        "verb": verb,
        "mismatches_flat": mism,
        "mismatches_by_task": {k: mismatches_by_task[k] for k in sorted(mismatches_by_task.keys(), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x))},
    }


def default_openpi_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("OPENPI_ROOT", ".")).expanduser().resolve()
