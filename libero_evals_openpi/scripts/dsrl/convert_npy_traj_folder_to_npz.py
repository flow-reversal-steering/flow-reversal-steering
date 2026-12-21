#!/usr/bin/env python3
"""Convert andy-dsrl-with-will-style ``.npy`` trajectory folders to delta-style ``.npz`` buffers.

Will / VLM rollouts store **one dict per episode** (query-indexed ``images`` / ``noises``,
plus per-step ``full_states``). Delta offline loaders expect ``task_{task_id}.npz`` with
object arrays::

    third_imgs, wrist_imgs, proprioception, noise_actions (or actions), success

Example::

    uv run python libero_evals_openpi/scripts/dsrl/convert_npy_traj_folder_to_npz.py \\
      --input-dir /path/to/traj \\
      --output-dir /path/to/gathered_dsrl_trajectories \\
      --task-id 80 \\
      --up-to-first-success

With ``--up-to-first-success`` the script:

1. Scans ``{task_id}-True-*.npy`` and reports the minimum success ``epid`` (or errors).
2. Loads all ``{task_id}-False-*-epid_{K}*.npy`` with ``K < first_success_epid``.
3. Appends that first success trajectory.
4. Prints trajectory / transition counts, then writes ``task_{id}.npz``.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TRAJ_FILENAME_RE = re.compile(r"^(\d+)-(True|False)-(.+)\.npy$")
EPISODE_INDEX_RE = re.compile(r"ep(?:id)?[_-]?(\d+)", re.IGNORECASE)


@dataclass
class ConvertedTraj:
    third_imgs: np.ndarray
    wrist_imgs: np.ndarray
    proprioception: np.ndarray
    noise_actions: np.ndarray
    success: bool
    source_path: str
    n_query_steps: int
    n_control_steps: int


@dataclass
class TaskConversion:
    task_id: int
    trajectories: list[ConvertedTraj] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    first_success_epid: int | None = None


def parse_traj_filename(path: Path) -> tuple[int | None, bool | None]:
    """Return ``(task_id, success)`` parsed from filename when possible."""
    match = TRAJ_FILENAME_RE.match(path.name)
    if match:
        return int(match.group(1)), match.group(2) == "True"
    stem_parts = path.stem.split("-")
    if stem_parts and stem_parts[0].isdigit():
        task_id = int(stem_parts[0])
        success = None
        for token in stem_parts[1:3]:
            if token in {"True", "False"}:
                success = token == "True"
                break
        return task_id, success
    return None, None


def parse_episode_id(path: Path) -> int | None:
    match = EPISODE_INDEX_RE.search(path.name)
    return int(match.group(1)) if match else None


def _episode_sort_key(path: Path) -> tuple:
    ep = parse_episode_id(path)
    return (ep if ep is not None else 10**9, path.name)


def _as_uint8_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _noise_to_action(
    chunk: np.ndarray,
    *,
    mode: str,
    action_horizon: int,
) -> np.ndarray:
    """Map a saved Pi0 noise chunk to delta ``noise_actions`` row ``(1, 32)``."""
    out = np.asarray(chunk, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]
    if out.ndim == 1:
        if out.shape[0] >= 32 and mode in {"single_32", "first_32"}:
            out = out[:32].reshape(1, 32)
        elif out.shape[0] >= 7 and mode == "single_7":
            out = out[:7].reshape(1, 7)
        else:
            raise ValueError(f"Expected noise chunk (H, D), got 1D shape {out.shape}")
    if out.ndim != 2:
        raise ValueError(f"Expected noise chunk (H, D), got shape {out.shape}")

    if mode == "single_32":
        row = np.mean(out[:, :32], axis=0, keepdims=True)
    elif mode == "first_32":
        row = out[:1, :32]
    elif mode == "chunk_full":
        if out.shape[0] != action_horizon:
            raise ValueError(
                f"chunk_full expects horizon {action_horizon}, got {out.shape[0]}"
            )
        row = out[:, :32]
        return row.astype(np.float32)
    elif mode == "single_7":
        row = np.mean(out[:, :7], axis=0, keepdims=True)
    else:
        raise ValueError(f"Unsupported noise_action_mode {mode!r}")

    return row.astype(np.float32)


def _noise_chunks_from_raw(raw: dict[str, Any]) -> list[np.ndarray]:
    if "noise_actions" in raw:
        arr = np.asarray(raw["noise_actions"], dtype=object)
        if arr.dtype == object:
            return [np.asarray(x) for x in arr.ravel()]
        if arr.ndim == 3:
            return [arr[i] for i in range(len(arr))]
        if arr.ndim == 2:
            return [arr[i : i + 1] for i in range(len(arr))]
        return [arr]

    if "noises" not in raw:
        raise KeyError("missing noises/noise_actions")

    noise_arr = np.asarray(raw["noises"])
    if noise_arr.ndim == 0:
        item = noise_arr.item()
        if isinstance(item, (list, tuple)):
            return [np.asarray(n) for n in item]
        return [np.asarray(item)]
    if noise_arr.ndim == 3 and noise_arr.dtype != object:
        return [noise_arr[i] for i in range(len(noise_arr))]
    if noise_arr.ndim == 2 and noise_arr.dtype != object:
        return [noise_arr]
    if noise_arr.dtype == object:
        return [np.asarray(n) for n in noise_arr.ravel()]
    return [np.asarray(noise_arr[i]) for i in range(len(noise_arr))]


def _expand_query_to_control_timeline(
    query_frames: np.ndarray,
    *,
    query_freq: int,
    control_len: int,
    terminal_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Hold query frames across env steps; pad to ``control_len`` (will-style npy layout)."""
    frames = np.asarray(query_frames)
    if control_len <= 0:
        return frames[:0]
    if len(frames) == 0:
        raise ValueError("cannot expand empty query frames")

    q = max(1, int(query_freq))
    out = np.empty((control_len, *frames.shape[1:]), dtype=frames.dtype)
    n_query = len(frames)
    for step in range(control_len):
        qi = min(step // q, n_query - 1)
        out[step] = frames[qi]
    if terminal_frame is not None and control_len > 0:
        out[-1] = np.asarray(terminal_frame)
    return out


def _resolve_control_len(raw: dict[str, Any], *, n_query: int, query_freq: int) -> int:
    if "full_states" in raw:
        return len(np.asarray(raw["full_states"]))
    if "full_actions" in raw:
        return len(np.asarray(raw["full_actions"]))
    q = max(1, int(query_freq))
    return max(1, (n_query - 1) * q + 1)


def _load_npy_traj(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.shape == ():
        item = data.item()
        if isinstance(item, dict):
            return item
    if isinstance(data, np.lib.npyio.NpzFile):
        return {k: data[k] for k in data.files}
    raise ValueError(f"{path} is not a pickled trajectory dict")


def convert_npy_file(
    path: Path,
    *,
    query_freq: int,
    noise_action_mode: str,
    action_horizon: int,
    filename_success: bool | None,
) -> ConvertedTraj:
    """Convert one will-style npy dict to delta npz trajectory fields."""
    raw = _load_npy_traj(path)

    success = bool(raw.get("success", False))
    if filename_success is not None:
        success = filename_success

    third_key = next((k for k in ("third_imgs", "images", "agentview_images") if k in raw), None)
    if third_key is None:
        raise KeyError(f"{path.name}: missing images/third_imgs")

    third_query = _as_uint8_rgb(np.asarray(raw[third_key]))
    wrist_key = next((k for k in ("wrist_imgs", "wrist_images") if k in raw), None)
    if wrist_key is not None:
        wrist_query = _as_uint8_rgb(np.asarray(raw[wrist_key]))
    else:
        wrist_query = third_query.copy()

    chunks = _noise_chunks_from_raw(raw)
    noise_actions = np.stack(
        [
            _noise_to_action(
                chunk,
                mode=noise_action_mode,
                action_horizon=action_horizon,
            )
            for chunk in chunks
        ],
        axis=0,
    )
    n_query = len(noise_actions)

    if "full_states" in raw:
        proprio = np.asarray(raw["full_states"], dtype=np.float32)
    elif "proprioception" in raw:
        proprio = np.asarray(raw["proprioception"], dtype=np.float32)
    elif "states" in raw:
        proprio = np.asarray(raw["states"], dtype=np.float32)
    else:
        raise KeyError(f"{path.name}: missing full_states/states/proprioception")

    control_len = _resolve_control_len(raw, n_query=n_query, query_freq=query_freq)

    # Will traj_prefill expects N+1 query observations; VLM runner often saves N.
    terminal_third = None
    terminal_wrist = None
    if len(third_query) == n_query + 1:
        query_third = third_query[:n_query]
        terminal_third = third_query[n_query]
    elif len(third_query) == n_query:
        query_third = third_query
    elif len(third_query) == control_len:
        return ConvertedTraj(
            third_imgs=third_query,
            wrist_imgs=wrist_query if len(wrist_query) == control_len else third_query,
            proprioception=proprio[:control_len],
            noise_actions=noise_actions,
            success=success,
            source_path=str(path.resolve()),
            n_query_steps=n_query,
            n_control_steps=control_len,
        )
    else:
        raise ValueError(
            f"{path.name}: expected {n_query} or {n_query + 1} query images "
            f"(or {control_len} control images), got {len(third_query)}"
        )

    if len(wrist_query) == n_query + 1:
        query_wrist = wrist_query[:n_query]
        terminal_wrist = wrist_query[n_query]
    elif len(wrist_query) == n_query:
        query_wrist = wrist_query
    else:
        query_wrist = query_third if len(wrist_query) != len(third_query) else wrist_query[: len(query_third)]
        if len(query_wrist) != len(query_third):
            raise ValueError(
                f"{path.name}: wrist/query image count mismatch "
                f"({len(wrist_query)} vs {len(query_third)})"
            )

    if len(proprio) != control_len and len(proprio) == n_query + 1:
        proprio = proprio[:control_len] if control_len <= len(proprio) else proprio
    if len(proprio) < control_len and len(proprio) == n_query:
        # Query-indexed proprio only: expand like images.
        proprio = _expand_query_to_control_timeline(
            proprio, query_freq=query_freq, control_len=control_len
        )
    elif len(proprio) != control_len:
        raise ValueError(
            f"{path.name}: proprio length {len(proprio)} != control_len {control_len}"
        )

    third_control = _expand_query_to_control_timeline(
        query_third,
        query_freq=query_freq,
        control_len=control_len,
        terminal_frame=terminal_third,
    )
    wrist_control = _expand_query_to_control_timeline(
        query_wrist,
        query_freq=query_freq,
        control_len=control_len,
        terminal_frame=terminal_wrist if terminal_wrist is not None else terminal_third,
    )

    return ConvertedTraj(
        third_imgs=third_control,
        wrist_imgs=wrist_control,
        proprioception=proprio,
        noise_actions=noise_actions,
        success=success,
        source_path=str(path.resolve()),
        n_query_steps=n_query,
        n_control_steps=control_len,
    )


def find_first_success_epid(paths: list[Path], task_id: int) -> tuple[Path, int]:
    """Return the success file with minimum ``epid`` for ``task_id``."""
    success_paths: list[Path] = []
    for path in paths:
        file_task, file_success = parse_traj_filename(path)
        if file_task != task_id or file_success is not True:
            continue
        success_paths.append(path)

    if not success_paths:
        raise FileNotFoundError(
            f"No success trajectories matching {task_id}-True-*.npy under input dir"
        )

    first_path = min(success_paths, key=_episode_sort_key)
    epid = parse_episode_id(first_path)
    if epid is None:
        raise ValueError(
            f"Could not parse epid from first success trajectory: {first_path.name}"
        )
    return first_path, epid


def select_paths_up_to_first_success(paths: list[Path], task_id: int) -> tuple[list[Path], int]:
    """Failures with ``epid < first_success_epid``, then the first success file."""
    first_path, first_epid = find_first_success_epid(paths, task_id)
    print(
        f"task_{task_id}: first success epid={first_epid} -> {first_path.name}",
        flush=True,
    )

    failure_paths: list[Path] = []
    for path in paths:
        file_task, file_success = parse_traj_filename(path)
        if file_task != task_id or file_success is not False:
            continue
        epid = parse_episode_id(path)
        if epid is None:
            continue
        if epid < first_epid:
            failure_paths.append(path)

    failure_paths = sorted(failure_paths, key=_episode_sort_key)
    selected = failure_paths + [first_path]
    print(
        f"task_{task_id}: selected {len(failure_paths)} failure(s) with epid < {first_epid} "
        f"+ 1 success",
        flush=True,
    )
    return selected, first_epid


def select_npy_paths(
    paths: list[Path],
    *,
    task_id: int,
    up_to_first_success: bool,
) -> tuple[list[Path], int | None]:
    if up_to_first_success:
        selected, first_epid = select_paths_up_to_first_success(paths, task_id)
        return selected, first_epid

    ordered = sorted(paths, key=_episode_sort_key)
    return [p for p in ordered if parse_traj_filename(p)[0] in (None, task_id)], None


def count_buffer_transitions(trajs: list[ConvertedTraj]) -> int:
    """Match ``train_sim_variable.py`` offline loader: one transition per query action."""
    return sum(t.n_query_steps for t in trajs)


def convert_task_folder(
    paths: list[Path],
    *,
    task_id: int,
    query_freq: int,
    noise_action_mode: str,
    action_horizon: int,
    up_to_first_success: bool,
) -> TaskConversion:
    result = TaskConversion(task_id=task_id)
    selected, first_epid = select_npy_paths(
        paths, task_id=task_id, up_to_first_success=up_to_first_success
    )
    result.first_success_epid = first_epid

    for path in selected:
        file_task, file_success = parse_traj_filename(path)
        if file_task is not None and file_task != task_id:
            result.skipped.append(f"{path.name} (task_id={file_task})")
            continue
        try:
            traj = convert_npy_file(
                path,
                query_freq=query_freq,
                noise_action_mode=noise_action_mode,
                action_horizon=action_horizon,
                filename_success=file_success,
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            result.skipped.append(f"{path.name}: {exc}")
            continue
        result.trajectories.append(traj)

    n_traj = len(result.trajectories)
    n_trans = count_buffer_transitions(result.trajectories)
    n_succ = sum(t.success for t in result.trajectories)
    print(
        f"task_{task_id}: buffer has {n_traj} trajectory/ies, "
        f"{n_trans} transition(s), {n_succ} success(es)",
        flush=True,
    )
    if result.skipped:
        _report_skipped(result)
    return result


def _report_skipped(task: TaskConversion) -> None:
    if not task.skipped:
        return
    print(f"  skipped {len(task.skipped)} file(s):", flush=True)
    for line in task.skipped:
        print(f"    - {line}", flush=True)


def write_task_npz(task: TaskConversion, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{task.task_id}.npz"
    if not task.trajectories:
        raise ValueError(
            f"No trajectories converted for task_id={task.task_id} "
            f"({len(task.skipped)} file(s) skipped; see messages above)"
        )

    payload = {
        "third_imgs": np.array([t.third_imgs for t in task.trajectories], dtype=object),
        "wrist_imgs": np.array([t.wrist_imgs for t in task.trajectories], dtype=object),
        "proprioception": np.array(
            [t.proprioception for t in task.trajectories], dtype=object
        ),
        "noise_actions": np.array(
            [t.noise_actions for t in task.trajectories], dtype=object
        ),
        "success": np.array([t.success for t in task.trajectories], dtype=bool),
    }
    np.savez_compressed(out_path, **payload)

    meta = {
        "task_id": task.task_id,
        "first_success_epid": task.first_success_epid,
        "n_trajectories": len(task.trajectories),
        "n_transitions": count_buffer_transitions(task.trajectories),
        "n_successes": int(sum(t.success for t in task.trajectories)),
        "source_files": [t.source_path for t in task.trajectories],
        "skipped": task.skipped,
        "keys": sorted(payload.keys()),
    }
    meta_path = out_dir / f"task_{task.task_id}_conversion.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path


def discover_npy_files(input_dir: Path) -> list[Path]:
    root = input_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")
    paths = sorted(root.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No .npy trajectories under {root}")
    return paths


def group_paths_by_task(paths: list[Path], task_id: int | None) -> dict[int, list[Path]]:
    if task_id is not None:
        return {int(task_id): list(paths)}

    groups: dict[int, list[Path]] = {}
    for path in paths:
        parsed_task, _ = parse_traj_filename(path)
        if parsed_task is None:
            raise ValueError(
                f"Could not infer task_id from {path.name}; pass --task-id explicitly"
            )
        groups.setdefault(parsed_task, []).append(path)
    return groups


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder of will-style ``*.npy`` trajectory files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination folder for delta-style ``task_<id>.npz`` files",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Task id when all npy files belong to one task (optional if parseable from names)",
    )
    parser.add_argument(
        "--up-to-first-success",
        action="store_true",
        help="Load failures with epid below the first success epid, then that success",
    )
    parser.add_argument(
        "--query-freq",
        type=int,
        default=10,
        help="Env steps between Pi0 queries (must match downstream DSRL training)",
    )
    parser.add_argument(
        "--noise-action-mode",
        choices=["single_32", "first_32", "chunk_full", "single_7"],
        default="single_32",
        help="How to collapse saved noise chunks into ``noise_actions`` rows",
    )
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=10,
        help="Pi0 action horizon (for chunk_full mode)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    paths = discover_npy_files(args.input_dir)
    groups = group_paths_by_task(paths, args.task_id)

    out_dir = args.output_dir.expanduser().resolve()
    written: list[Path] = []
    for tid in sorted(groups):
        task = convert_task_folder(
            groups[tid],
            task_id=tid,
            query_freq=args.query_freq,
            noise_action_mode=args.noise_action_mode,
            action_horizon=args.action_horizon,
            up_to_first_success=args.up_to_first_success,
        )
        out_path = write_task_npz(task, out_dir)
        written.append(out_path)
        print(f"task_{tid}: wrote {out_path}", flush=True)

    print(f"Done. {len(written)} npz file(s) in {out_dir}")


if __name__ == "__main__":
    main()
