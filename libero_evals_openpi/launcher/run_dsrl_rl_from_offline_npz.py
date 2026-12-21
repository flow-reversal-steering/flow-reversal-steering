#!/usr/bin/env python3
"""DSRL phases 2–4: prefill replay buffers from a delta-style offline ``task_*.npz`` file.

Used for will-style trajectories converted via ``convert_npy_traj_folder_to_npz.py``.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import PIL


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _setup_paths(dsrl_root: Path) -> None:
    repo = _repo_root()
    pkg = _pkg_root()
    openpi_root = os.environ.get("OPENPI_ROOT", "").strip()
    if not openpi_root:
        raise RuntimeError("OPENPI_ROOT must be set")
    openpi_root = Path(openpi_root).resolve()
    for p in (str(repo), str(pkg / "src"), str(openpi_root), str(dsrl_root)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _resize_image(img: np.ndarray, resize_image: int) -> np.ndarray:
    if resize_image <= 0:
        return np.asarray(img)
    return np.array(PIL.Image.fromarray(np.asarray(img)).resize((resize_image, resize_image)))


def _insert_npz_trajectory(
    variant,
    *,
    third_imgs: np.ndarray,
    proprio: np.ndarray,
    actions: np.ndarray,
    is_success: bool,
    online_replay_buffer,
    success_replay_buffer,
) -> int:
    stride = max(1, int(variant.get("query_freq", 10)))
    resize_image = int(variant.get("resize_image", 0))
    episode_len = len(actions)
    n_inserted = 0

    for t in range(episode_len):
        obs_t = t * stride
        if t < episode_len - 1:
            next_obs_t = min(obs_t + stride, len(third_imgs) - 1)
        else:
            next_obs_t = min(obs_t + 1, len(third_imgs) - 1)

        obs_img = _resize_image(third_imgs[obs_t], resize_image)
        next_obs_img = _resize_image(third_imgs[next_obs_t], resize_image)
        obs = {
            "pixels": obs_img[np.newaxis, ..., np.newaxis],
            "state": proprio[obs_t][np.newaxis, ..., np.newaxis],
        }
        next_obs = {
            "pixels": next_obs_img[np.newaxis, ..., np.newaxis],
            "state": proprio[next_obs_t][np.newaxis, ..., np.newaxis],
        }
        action = np.asarray(actions[t], dtype=np.float32)
        is_last = t == episode_len - 1
        if is_success:
            reward = 0.0 if is_last else -1.0
            mask = 0.0 if is_last else 1.0
        else:
            reward = -1.0
            mask = 1.0

        insert_dict = dict(
            observations=obs,
            next_observations=next_obs,
            actions=action,
            next_actions=(
                np.asarray(actions[t + 1], dtype=np.float32)
                if t < episode_len - 1
                else action
            ),
            rewards=reward,
            masks=mask,
            discount=float(variant.get("discount", 0.999)) ** stride,
        )
        online_replay_buffer.insert(insert_dict)
        if is_success:
            success_replay_buffer.insert(insert_dict)
        n_inserted += 1

    online_replay_buffer.increment_traj_counter()
    if is_success:
        success_replay_buffer.increment_traj_counter()
    return n_inserted


def _inject_offline_npz(npz_path: Path) -> list[dict]:
    data = np.load(npz_path, allow_pickle=True)
    trajectories: list[dict] = []
    n_traj = len(data["success"])
    for idx in range(n_traj):
        actions = data["noise_actions"][idx] if "noise_actions" in data else data["actions"][idx]
        trajectories.append(
            {
                "third_imgs": np.asarray(data["third_imgs"][idx]),
                "proprioception": np.asarray(data["proprioception"][idx]),
                "actions": np.asarray(actions),
                "is_success": bool(data["success"][idx]),
            }
        )
    print(
        f"[offline npz inject] {npz_path.name}: {n_traj} trajectory/ies, "
        f"{int(np.sum(data['success']))} success(es)",
        flush=True,
    )
    return trajectories


def _patch_steering_stage(trajectories: list[dict]):
    import examples.vlm_steering.training.train_utils_with_vlm_steering as tu

    def _load_steering_stage(
        variant,
        agent,
        env,
        agent_dp,
        online_replay_buffer,
        success_replay_buffer,
        target_successes: int,
        *,
        wait: int = 0,
        max_trajs=None,
        wandb_logger=None,
        render: bool = False,
    ):
        del agent, env, agent_dp, wait, max_trajs, wandb_logger, render, target_successes
        omit_fail = bool(int(variant.get("phase1_omit_failures_from_rl_buffer", 0)))
        n_succ = 0
        n_trans = 0
        for traj in trajectories:
            if not traj["is_success"] and omit_fail:
                continue
            n_trans += _insert_npz_trajectory(
                variant,
                third_imgs=traj["third_imgs"],
                proprio=traj["proprioception"],
                actions=traj["actions"],
                is_success=traj["is_success"],
                online_replay_buffer=online_replay_buffer,
                success_replay_buffer=success_replay_buffer,
            )
            if traj["is_success"]:
                n_succ += 1
        print(
            f"[offline npz inject] loaded {len(trajectories)} trajectories "
            f"({n_succ} successes, {n_trans} transitions) into replay buffers",
            flush=True,
        )
        return n_succ, len(trajectories), n_trans

    tu.run_steering_stage = _load_steering_stage


def main() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline_data_npz", type=Path, required=True)
    parser.add_argument("--dsrl_root", type=Path, required=True)
    args, remaining = parser.parse_known_args()

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(h)

    npz_path = args.offline_data_npz.resolve()
    if not npz_path.is_file():
        raise FileNotFoundError(f"Offline npz not found: {npz_path}")

    os.environ["OFFLINE_DATA_NPZ"] = str(npz_path)
    _setup_paths(args.dsrl_root.resolve())
    trajectories = _inject_offline_npz(npz_path)
    _patch_steering_stage(trajectories)

    launch_script_path = (
        args.dsrl_root / "examples/vlm_steering/training/launch_train_with_vlm_steering.py"
    )
    sys.argv = [str(launch_script_path), *remaining]
    with open(launch_script_path, encoding="utf-8") as f:
        code = compile(f.read(), str(launch_script_path), "exec")
    globals_dict = {"__name__": "__main__", "__file__": str(launch_script_path)}
    exec(code, globals_dict)


if __name__ == "__main__":
    main()
