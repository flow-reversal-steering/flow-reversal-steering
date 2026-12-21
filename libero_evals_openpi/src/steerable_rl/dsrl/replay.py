"""DSRL replay-buffer trajectory format (matches ``dsrl_pi0`` ``_rollout``)."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import PIL


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    if quat[3] > 1.0:
        quat = quat.copy()
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat = quat.copy()
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_qpos(obs: dict) -> np.ndarray:
    return np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    )


def obs_to_dsrl_dict(
    obs: dict,
    *,
    resize_image: int,
    add_states: bool = True,
) -> dict[str, np.ndarray]:
    """SAC encoder observation (flipped agentview, optional proprio state)."""
    curr_image = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    if resize_image > 0:
        curr_image = np.array(
            PIL.Image.fromarray(curr_image).resize((resize_image, resize_image))
        )
    out: dict[str, np.ndarray] = {
        "pixels": curr_image[np.newaxis, ..., np.newaxis],
    }
    if add_states:
        qpos = obs_to_qpos(obs)
        out["state"] = qpos[np.newaxis, ..., np.newaxis]
    return out


def noise_to_sac_action(noises: np.ndarray) -> np.ndarray:
    """First noise slice stored in the replay buffer as the SAC action (shape ``(1, 32)``)."""
    arr = np.asarray(noises, dtype=np.float32)
    if arr.ndim == 3:
        return np.asarray(arr[0, :1, :], dtype=np.float32)
    if arr.ndim == 2:
        return np.asarray(arr[:1, :], dtype=np.float32)
    raise ValueError(f"Expected noises with ndim 2 or 3, got shape {arr.shape}")


def assert_actions_match_actions_post_tx_full(
    traj: dict[str, Any],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """``traj['actions']`` must match first post-transform noise slice per replan."""
    post_tx_full = traj.get("actions_post_tx_full")
    if not post_tx_full:
        return
    actions = traj.get("actions")
    if actions is None:
        raise AssertionError("traj has actions_post_tx_full but missing actions")
    if len(actions) != len(post_tx_full):
        raise AssertionError(
            f"actions and actions_post_tx_full length mismatch: "
            f"{len(actions)} vs {len(post_tx_full)}"
        )
    for i, (act, post_tx) in enumerate(zip(actions, post_tx_full)):
        expected = noise_to_sac_action(post_tx)
        got = np.asarray(act, dtype=np.float32)
        if got.shape != expected.shape or not np.allclose(got, expected, rtol=rtol, atol=atol):
            raise AssertionError(f"replan {i}: actions != actions_post_tx_full[:, 0, :]")


def _noise_horizon_chunks(traj: dict[str, Any]) -> list[np.ndarray]:
    """Per-replan noise chunks ``(H, 32)`` from ``noises_full`` or ``actions_post_tx_full``."""
    chunks = traj.get("noises_full") or traj.get("actions_post_tx_full")
    if not chunks:
        raise ValueError(
            "repeat7 requires traj['noises_full'] or traj['actions_post_tx_full'] "
            "(full post-transform noise per replan)"
        )
    out: list[np.ndarray] = []
    for i, chunk in enumerate(chunks):
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"replan {i}: expected (H, 32) noise chunk, got {arr.shape}")
        out.append(arr)
    return out


def _repeat7_action_from_chunk(chunk: np.ndarray, *, replan_index: int) -> np.ndarray:
    """``(1, 7)`` from first horizon row; assert equals mean over H (average transform)."""
    first7 = chunk[0, :7].astype(np.float32)
    avg7 = np.mean(chunk[:, :7], axis=0).astype(np.float32)
    if not np.allclose(first7, avg7, rtol=1e-5, atol=1e-6):
        max_diff = float(np.max(np.abs(first7 - avg7)))
        raise AssertionError(
            f"replan {replan_index}: t=0 [:7] != mean(H) (max |diff|={max_diff}); "
            "expected transform=average pickles"
        )
    return first7.reshape(1, 7)


def transform_trajectories_for_coldstart_load(
    trajectories: list[dict[str, Any]],
    payload: dict[str, Any],
    mode: str,
) -> list[dict[str, Any]]:
    """``repeat7``: SAC buffer (1,7) from first row of each noise chunk; assert t=0 == mean(H)."""
    del payload  # reserved for future payload-level checks
    if mode in ("as_saved", "first"):
        return trajectories
    if mode != "repeat7":
        raise ValueError(f"unsupported coldstart_load_mode {mode!r}")

    out_trajs = []
    for traj in trajectories:
        actions = [
            _repeat7_action_from_chunk(chunk, replan_index=i)
            for i, chunk in enumerate(_noise_horizon_chunks(traj))
        ]
        t2 = copy.copy(traj)
        t2["actions"] = actions
        out_trajs.append(t2)
    return out_trajs


def finalize_trajectory(
    *,
    obs_list: list[dict],
    action_list: list[np.ndarray],
    is_success: bool,
    env_steps: int,
    env_max_reward: float = 1.0,
) -> dict[str, Any]:
    """Build a dsrl-compatible traj dict (rewards/masks per query step)."""
    if not obs_list or not action_list:
        raise ValueError("empty trajectory")
    if len(obs_list) != len(action_list) + 1:
        raise ValueError(
            f"obs_list must have one more entry than action_list "
            f"(got {len(obs_list)} vs {len(action_list)})"
        )

    query_steps = len(action_list)
    if is_success:
        rewards = np.concatenate([-np.ones(query_steps - 1), [0.0]])
        masks = np.concatenate([np.ones(query_steps - 1), [0.0]])
    else:
        rewards = -np.ones(query_steps)
        masks = np.ones(query_steps)

    return {
        "observations": obs_list,
        "actions": action_list,
        "rewards": rewards,
        "masks": masks,
        "is_success": bool(is_success),
        "episode_return": float(np.sum(rewards)),
        "env_steps": int(env_steps),
    }


def add_traj_to_buffer(
    variant: dict[str, Any],
    traj: dict[str, Any],
    replay_buffer,
    *,
    skip_env_steps_for_insert: int = 0,
) -> int:
    """Insert trajectory transitions (same semantics as dsrl ``add_online_data_to_buffer``)."""
    query_freq = max(1, int(variant.get("query_freq", 1)))
    discount_horizon = query_freq
    actions = np.array(traj["actions"])
    episode_len = len(actions)
    rewards = np.array(traj["rewards"])
    masks = np.array(traj["masks"])

    n_inserted = 0
    for t in range(episode_len):
        env_step_at_query = t * query_freq
        if skip_env_steps_for_insert > 0 and env_step_at_query < skip_env_steps_for_insert:
            continue
        obs = traj["observations"][t]
        next_obs = traj["observations"][t + 1]
        obs = {k: v[0] for k, v in obs.items()}
        next_obs = {k: v[0] for k, v in next_obs.items()}
        if not variant.get("add_states", 1):
            obs.pop("state", None)
            next_obs.pop("state", None)

        insert_dict = dict(
            observations=obs,
            next_observations=next_obs,
            actions=actions[t],
            next_actions=actions[t + 1] if t < episode_len - 1 else actions[t],
            rewards=rewards[t],
            masks=masks[t],
            discount=float(variant.get("discount", 0.999)) ** discount_horizon,
        )
        replay_buffer.insert(insert_dict)
        n_inserted += 1
    replay_buffer.increment_traj_counter()
    return n_inserted if traj["is_success"] else 0
