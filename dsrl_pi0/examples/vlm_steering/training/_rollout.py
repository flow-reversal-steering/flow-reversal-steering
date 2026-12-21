"""Rollout / buffer / eval helpers used by the 4-phase VLM steering pipeline.

Self-contained copies of:

* ``LIBERO_DUMMY_ACTION``, ``_quat2axisangle``, ``obs_to_img``, ``obs_to_pi_zero_input``,
  ``obs_to_qpos``, ``obs_to_vlm_rgb`` — observation pre/post-processing.
* ``add_online_data_to_buffer`` — insert a trajectory into a replay buffer.
* ``perform_control_eval`` — vanilla DSRL eval rollouts (no VLM).
* ``collect_traj`` — VLM-steered DSRL rollout collector (``vlm_steering_mode`` =
  ``coord_opt`` | ``noise_direct`` | ``noise_inversion``; ``vlm_steering_debug_mode=1``
  bypasses Pi0 and applies the unit direction directly as a Libero env delta).

These were originally in ``examples.train_utils_sim_variable`` and
``examples.train_utils_sim_variable_vlm_steering``. Copying them here means the new
4-phase pipeline (``vlm_steering/training/*``) has **no** runtime dependency on those
modules, so local edits or breakage there cannot cascade into this pipeline.

Anything VLM-specific (HTTP client, prompts, direction parsing, noise synthesis) is
reused from the existing ``vlm_steering`` subpackages.
"""
from __future__ import annotations

import math
import os
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
import PIL
import wandb
from openpi_client import image_tools
from tqdm import tqdm

from examples.vlm_steering._common.image_pipeline import obs_to_vlm_input
from examples.vlm_steering.noise_steering.steering_inversion import (
    infer_pi0_steering_via_inverted_noise,
)
from examples.vlm_steering import (
    coerce_depth_plumb_layers,
    direction_text_to_unit_vector,
    fix_libero_vlm_lateral_direction,
    maybe_invert_steering_direction,
    query_vlm_direction,
    steering_direction_to_pi0_initial_noise,
    steering_vector_xyz_unit,
)
# ``coord_opt`` steering implementation. The legacy ``examples.vlm_noise_coordinate_optimize``
# module is a thin re-export shim around this same path; we import directly from inside
# vlm_steering to avoid any reference outside the package.
from examples.vlm_steering.noise_steering.steering_gradient_steps import (
    infer_pi0_coordinate_optimize_noise,
)


__all__ = [
    "LIBERO_DUMMY_ACTION",
    "obs_to_img",
    "obs_to_pi_zero_input",
    "obs_to_qpos",
    "obs_to_vlm_rgb",
    "add_online_data_to_buffer",
    "perform_control_eval",
    "collect_traj",
]


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# Match eval_steer_then_base_snapshot_cv2 Pi0 steering score.
_VLM_SEQ_SCORE_NUM_STEPS = 5
_VLM_SEQ_ACTION_REP = "delta"


# ---------------------------------------------------------------------------
def _sac_1x7(variant) -> bool:
    return str(variant.get("coldstart_load_mode", "first")) == "repeat7"


def _refresh_pi0_noise_padding_dims(noise: np.ndarray, variant, *, replan_index: int = 0) -> np.ndarray:
    if not _sac_1x7(variant) or noise.shape[-1] <= 7:
        return noise
    out = np.asarray(noise, dtype=np.float32).copy()
    rng = np.random.default_rng(
        [int(variant.seed), int(variant.get("task_id", 0)), int(replan_index)]
    )
    out[..., 7:] = rng.normal(size=out[..., 7:].shape).astype(np.float32)
    return out


def _buffer_action_from_noise(actions_noise, variant) -> np.ndarray:
    """Shape stored in replay: ``(1, 32)`` or ``(1, 7)``."""
    arr = np.asarray(actions_noise, dtype=np.float32)
    if _sac_1x7(variant):
        flat = arr.reshape(-1)
        return flat[:7].reshape(1, 7).astype(np.float32)
    if arr.ndim == 3:
        return arr[0, :1, :]
    if arr.ndim == 2:
        return arr[:1, :]
    return arr.reshape(1, -1)


def _pi0_noise_from_sac_action(
    actions_noise,
    horizon: int,
    variant,
    *,
    replan_index: int = 0,
) -> jnp.ndarray:
    """Build ``(1, horizon, 32)`` noise for Pi0 ``infer`` from SAC noise sample."""
    if _sac_1x7(variant):
        flat = np.asarray(actions_noise, dtype=np.float32).reshape(-1)[:7]
        row = flat.reshape(1, 7)
        tile = np.repeat(row, horizon, axis=0)
        noise_32 = np.zeros((1, horizon, 32), dtype=np.float32)
        noise_32[0, :, :7] = tile
        noise_32 = _refresh_pi0_noise_padding_dims(noise_32, variant, replan_index=replan_index)
        return jnp.asarray(noise_32)
    arr = np.asarray(actions_noise, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, :1, :]
    elif arr.ndim == 2:
        arr = arr[:1, :]
    tile = np.repeat(arr[-1:, :], horizon - arr.shape[0], axis=0)
    noise = np.concatenate([arr, tile], axis=0)[np.newaxis, ...]
    return jnp.asarray(noise)


# Observation helpers (copied from train_utils_sim_variable).
# ---------------------------------------------------------------------------

def _quat2axisangle(quat):
    """Robosuite quaternion → axis-angle (length 3). See robosuite transform_utils."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_img(obs, variant):
    """Resized RGB image for the DSRL actor / critic encoder."""
    if variant.env == "libero":
        curr_image = obs["agentview_image"][::-1, ::-1]
    elif variant.env == "aloha_cube":
        curr_image = obs["pixels"]["top"]
    else:
        raise NotImplementedError()
    if variant.resize_image > 0:
        curr_image = np.array(
            PIL.Image.fromarray(curr_image).resize((variant.resize_image, variant.resize_image))
        )
    return curr_image


def obs_to_vlm_rgb(obs, variant):
    """RGB uint8 image for VLM queries — Pi0-aligned 224x224 (NOT the SAC encoder size)."""
    return obs_to_vlm_input(obs, variant)


def _live_preview_rgb(obs, variant):
    """Raw 256x256 (or env-native) RGB uint8 image for the interactive live preview.

    Cheaper than ``obs_to_vlm_rgb`` (no resize / JPEG roundtrip) while still much larger
    than the 84x84 SAC encoder image, so the user can see the gripper clearly.
    """
    if "libero" in variant.env:
        return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    if "aloha" in variant.env:
        return np.ascontiguousarray(obs["pixels"]["top"])
    return None


def obs_to_pi_zero_input(obs, variant):
    if variant.env == "libero":
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
        wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))
        obs_pi_zero = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            ),
            "prompt": str(variant.task_description),
        }
    elif variant.env == "aloha_cube":
        img = np.ascontiguousarray(obs["pixels"]["top"])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
        obs_pi_zero = {
            "state": obs["agent_pos"],
            "images": {"cam_high": np.transpose(img, (2, 0, 1))},
        }
    else:
        raise NotImplementedError()
    return obs_pi_zero


def obs_to_qpos(obs, variant):
    if variant.env == "libero":
        qpos = np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        )
    elif variant.env == "aloha_cube":
        qpos = obs["agent_pos"]
    else:
        raise NotImplementedError()
    return qpos


# ---------------------------------------------------------------------------
# Buffer insertion (copied verbatim from train_utils_sim_variable).
# ---------------------------------------------------------------------------

def add_online_data_to_buffer(variant, traj, online_replay_buffer, skip_env_steps_for_insert: int = 0):
    """Insert a trajectory's transitions into ``online_replay_buffer``.

    ``skip_env_steps_for_insert``: if > 0, skip query-chunk ``qt`` whose env step
    ``qt * query_freq < skip_env_steps_for_insert`` (used by VLM debug mode to drop the
    first N steps that came from the literal-VLM action path).
    """
    query_freq = max(1, variant.get("query_freq", 1))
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
        if not variant.add_states:
            obs.pop("state", None)
            next_obs.pop("state", None)

        insert_dict = dict(
            observations=obs,
            next_observations=next_obs,
            actions=actions[t],
            next_actions=actions[t + 1] if t < episode_len - 1 else actions[t],
            rewards=rewards[t],
            masks=masks[t],
            discount=variant.discount ** discount_horizon,
        )
        online_replay_buffer.insert(insert_dict)
        n_inserted += 1
    online_replay_buffer.increment_traj_counter()
    return n_inserted if traj["is_success"] else 0


# ---------------------------------------------------------------------------
# Vanilla DSRL eval (copied from train_utils_sim_variable.perform_control_eval).
# ---------------------------------------------------------------------------

def perform_control_eval(agent, env, i, variant, wandb_logger, agent_dp=None, initial_states=None, wait=0):
    query_frequency = max(1, variant.get("query_freq", 1))
    residual_query_freq = max(1, variant.get("residual_query_freq", 1))
    print("query frequency", query_frequency, "residual_query_freq", residual_query_freq)
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    episode_returns = []
    highest_rewards = []
    success_rates = []
    episode_lens = []

    print(f"eval: {variant.eval_episodes}")
    print(f"init_states: {len(initial_states)} states")

    rng = jax.random.PRNGKey(variant.seed + 456)

    for rollout_id in range(variant.eval_episodes):
        if "libero" in variant.env:
            obs = env.reset()
        elif "aloha" in variant.env:
            obs, _ = env.reset()

        if initial_states is not None:
            env.set_init_state(initial_states[rollout_id])

        image_list = []
        rewards = []

        vis_image_list = []
        last_noise = None
        last_actions_noise = None
        for t in range(wait):
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)

        for t in tqdm(range(max_timesteps - wait)):
            if rollout_id < 2:
                if variant.env == "libero":
                    vis_img = obs["agentview_image"][::-1, ::-1]
                elif variant.env == "aloha_cube":
                    vis_img = obs["pixels"]["top"]
                else:
                    vis_img = None
                if vis_img is not None:
                    vis_img = np.array(PIL.Image.fromarray(vis_img).resize((192, 192)))
                    vis_image_list.append(vis_img)

            curr_image = obs_to_img(obs, variant)

            if t % query_frequency == 0:
                base_query_idx = t // query_frequency
                get_new_noise = (base_query_idx % residual_query_freq == 0)

                qpos = obs_to_qpos(obs, variant)
                if variant.add_states:
                    obs_dict = {
                        "pixels": curr_image[np.newaxis, ..., np.newaxis],
                        "state": qpos[np.newaxis, ..., np.newaxis],
                    }
                else:
                    obs_dict = {
                        "pixels": curr_image[np.newaxis, ..., np.newaxis],
                    }

                assert agent_dp is not None
                obs_pi_zero = obs_to_pi_zero_input(obs, variant)

                horizon = 10 if "pi05" in variant.openpi_config else 50
                if get_new_noise:
                    rng, key = jax.random.split(rng)
                    if i == 0:
                        noise = jax.random.normal(key, (1, horizon, 32))
                        last_noise = noise
                        last_actions_noise = None
                    elif _sac_1x7(variant):
                        if bool(int(variant.get("eval_deterministic", 0))):
                            actions_noise = agent.eval_actions(obs_dict)
                        else:
                            actions_noise = agent.sample_actions(obs_dict)
                        actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                        buffer_action = _buffer_action_from_noise(actions_noise, variant)
                        noise = _pi0_noise_from_sac_action(
                            actions_noise,
                            horizon,
                            variant,
                            replan_index=base_query_idx,
                        )
                        last_noise = noise
                        last_actions_noise = buffer_action
                    else:
                        if bool(int(variant.get("eval_deterministic", 0))):
                            actions_noise = agent.eval_actions(obs_dict)
                        else:
                            actions_noise = agent.sample_actions(obs_dict)
                        actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                        noise = np.repeat(actions_noise[-1:, :], horizon - actions_noise.shape[0], axis=0)
                        noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
                        last_noise = noise
                        last_actions_noise = actions_noise
                else:
                    noise = last_noise

                actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]

            action_t = actions[t % query_frequency]

            if "libero" in variant.env:
                obs, reward, done, _ = env.step(action_t)
            elif "aloha" in variant.env:
                obs, reward, terminated, truncated, _ = env.step(action_t)
                done = terminated or truncated

            rewards.append(reward)
            image_list.append(curr_image)
            if done:
                break

        episode_lens.append(t + 1)
        rewards = np.array(rewards)
        episode_return = np.sum(rewards)
        episode_returns.append(episode_return)
        episode_highest_reward = np.max(rewards)
        highest_rewards.append(episode_highest_reward)
        is_success = (reward == env_max_reward)
        success_rates.append(is_success)

        print(f"Rollout {rollout_id} : {episode_return=}, Success: {is_success}")
        if rollout_id < 2:
            video = np.stack(vis_image_list).transpose(0, 3, 1, 2)
            wandb_logger.log({f"eval_video/{rollout_id}": wandb.Video(video, fps=50)}, step=i)

    success_rate = np.mean(np.array(success_rates))
    avg_return = np.mean(episode_returns)
    avg_episode_len = np.mean(episode_lens)
    summary_str = f"\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n"
    wandb_logger.log({"evaluation/avg_return": avg_return}, step=i)
    wandb_logger.log({"evaluation/success_rate": success_rate}, step=i)
    wandb_logger.log({"evaluation/avg_episode_len": avg_episode_len}, step=i)
    for r in range(env_max_reward + 1):
        more_or_equal_r = (np.array(highest_rewards) >= r).sum()
        more_or_equal_r_rate = more_or_equal_r / variant.eval_episodes
        wandb_logger.log({f"evaluation/Reward >= {r}": more_or_equal_r_rate}, step=i)
        summary_str += f"Reward >= {r}: {more_or_equal_r}/{variant.eval_episodes} = {more_or_equal_r_rate*100}%\n"

    print(summary_str)
    return success_rate


# ---------------------------------------------------------------------------
# VLM debug action mapper (copied from train_utils_sim_variable_vlm_steering).
# ---------------------------------------------------------------------------

def _vlm_direction_to_libero_env_action(
    direction: Optional[np.ndarray],
    action_dim: int,
    scale: float,
) -> np.ndarray:
    """Map VLM unit direction (or None) to a Libero env delta action.

    First 3 dims: scaled position delta. Middle dims: 0. Gripper (last): -1 (open).
    """
    a = np.zeros(action_dim, dtype=np.float32)
    if direction is not None:
        d = np.asarray(direction, dtype=np.float32).reshape(3) * np.float32(scale)
        a[:3] = d
    if action_dim >= 7:
        a[6] = -1.0
    return a


# ---------------------------------------------------------------------------
# VLM-steered rollout collector
# (copied & cleaned from train_utils_sim_variable_vlm_steering.collect_traj).
# ---------------------------------------------------------------------------

def collect_traj(
    variant,
    agent,
    env,
    i,
    agent_dp=None,
    wait=0,
    use_vlm_steering=False,
    save_first_vlm_traj=False,
    live_preview: Optional[Callable[[np.ndarray, list], None]] = None,
):
    """Roll out one trajectory with optional VLM steering.

    ``vlm_steering_mode`` (``variant.vlm_steering_mode``) selects the steering branch:

      * ``coord_opt`` (default) — sequential Pi0 noise-space coordinate optimization
        toward the VLM direction.
      * ``noise_direct`` — write the unit direction into the first 3 noise features,
        scaled by ``vlm_noise_direction_scale``.
      * ``noise_inversion`` — synthetic delta-action chunk along the direction →
        ``Policy.infer_inverted_noise`` → forward ``infer``.

    ``vlm_steering_debug_mode=1`` bypasses Pi0 entirely and applies the unit direction
    as a literal Libero env delta (random noise is still recorded for the buffer).
    Steering is gated by ``t < vlm_steering_max_timesteps``; after that the rollout
    falls back to the standard Gaussian / SAC noise path.

    ``live_preview`` (optional): callable taking ``(frame_rgb_uint8, lines)`` invoked
    once per env step (incl. wait + probe phases). Used to drive an interactive
    cv2 window or rolling-PNG preview during training, mirroring
    ``vlm_steering.scripts.displayed_steering_libero``.
    """
    _live_preview_active = [live_preview is not None]

    def _preview(obs_, lines_):
        if not _live_preview_active[0] or live_preview is None:
            return
        try:
            frame = _live_preview_rgb(obs_, variant)
            if frame is not None:
                live_preview(frame, lines_)
        except Exception as e:  # noqa: BLE001
            print(f"[collect_traj] live_preview failed ({e}); disabling for the rest of this trajectory.")
            _live_preview_active[0] = False
    query_frequency = max(1, variant.get("query_freq", 1))
    residual_query_freq = max(1, variant.get("residual_query_freq", 1))
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward

    agent._rng, rng = jax.random.split(agent._rng)

    if "libero" in variant.env:
        obs = env.reset()
    elif "aloha" in variant.env:
        obs, _ = env.reset()

    image_list = []
    rewards = []
    action_list = []
    obs_list = []
    last_noise = None
    last_actions_noise = None
    first_vlm_images = []
    first_vlm_direction_texts = []
    first_vlm_direction_vectors = []
    first_vlm_actions = []
    vlm_traj_captions = [] if use_vlm_steering else None

    env_steps_before_main_loop = 0
    for _wait_idx in range(wait):
        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
        env_steps_before_main_loop += 1
        _preview(obs, [f"phase1 wait  {_wait_idx + 1}/{wait}", "(dummy hold)"])

    if variant.probe:
        max_chunks = (variant.max_timesteps * variant.probe_fraction) // query_frequency
        n_chunks = np.random.randint(0, max_chunks + 1)
        n_probe_steps = n_chunks * query_frequency

        if n_probe_steps > 0:
            print(f"Probing for {n_probe_steps} steps")
            for p in range(n_probe_steps):
                if p % query_frequency == 0:
                    obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                    actions = agent_dp.infer(obs_pi_zero)["actions"]
                action_t = actions[p % query_frequency]
                if "libero" in variant.env:
                    obs, reward, done, _ = env.step(action_t)
                elif "aloha" in variant.env:
                    obs, reward, terminated, truncated, _ = env.step(action_t)
                    done = terminated or truncated
                env_steps_before_main_loop += 1
                _preview(obs, [f"phase1 probe  {p + 1}/{n_probe_steps}", "(unguided pi0)"])
                if done:
                    obs = env.reset()
                    if "aloha" in variant.env:
                        obs, _ = obs
                    break
            sim_state = env.get_sim_state()
            if "libero" in variant.env:
                _ = env.reset()
            elif "aloha" in variant.env:
                _, _ = env.reset()
            env.set_init_state(sim_state)

    horizon = 10 if "pi05" in variant.openpi_config else 50
    vlm_steering_mode = str(variant.get("vlm_steering_mode", "coord_opt"))
    vlm_steering_noise_direct = vlm_steering_mode == "noise_direct"
    vlm_steering_noise_inversion = vlm_steering_mode == "noise_inversion"
    last_vlm_caption: str = ""
    last_vlm_unit: Optional[np.ndarray] = None
    vlm_noise_direction_scale = float(variant.get("vlm_noise_direction_scale", 0.05))
    vlm_inversion_num_steps = int(variant.get("vlm_inversion_num_steps", 10))
    # Default 1.0 matches ``conf/noise/noise_inversion.yaml`` (action_scale: 1.0) and the
    # ``displayed_steering`` path. Keeping these in sync is critical for inversion strength
    # (synthetic chunk delta = unit_direction * per_step_action_scale).
    vlm_inversion_action_scale = float(variant.get("vlm_inversion_action_scale", 1.0))
    vlm_host = variant.get("vlm_steering_host", "localhost")
    vlm_port = variant.get("vlm_steering_port", 0)
    vlm_model = variant.get("vlm_steering_model", "")
    vlm_steering_max_timesteps = int(variant.get("vlm_steering_max_timesteps", 70))
    vlm_steering_debug_mode = int(variant.get("vlm_steering_debug_mode", 0)) == 1
    last_direct_actions = None

    for t in tqdm(range(max_timesteps - wait)):
        step_vlm_raw = ""
        vlm_text_this_step = None
        vlm_vec_this_step = None
        curr_image = obs_to_img(obs, variant)
        qpos = obs_to_qpos(obs, variant)
        current_eef = qpos[:3]

        if variant.add_states:
            obs_dict = {
                "pixels": curr_image[np.newaxis, ..., np.newaxis],
                "state": qpos[np.newaxis, ..., np.newaxis],
            }
        else:
            obs_dict = {
                "pixels": curr_image[np.newaxis, ..., np.newaxis],
            }

        if t % query_frequency == 0:
            assert agent_dp is not None
            base_query_idx = t // query_frequency
            get_new_noise = (base_query_idx % residual_query_freq == 0)

            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            if get_new_noise:
                rng, key = jax.random.split(rng)

                use_vlm_this_step = (
                    use_vlm_steering
                    and vlm_port > 0
                    and variant.env == "libero"
                    and t < vlm_steering_max_timesteps
                )
                direction = None
                direction_text = None
                if use_vlm_this_step:
                    try:
                        vlm_rgb = obs_to_vlm_rgb(obs, variant)
                        _ps = str(variant.get("vlm_prompt_style", "planar")).lower()
                        _plumb_layers = coerce_depth_plumb_layers(variant.get("depth_plumb_layers"))
                        _pl = len(_plumb_layers) > 0
                        _eef3 = (
                            np.asarray(obs_to_qpos(obs, variant), dtype=np.float32).reshape(-1)[:3]
                            if _pl
                            else None
                        )
                        direction_text = query_vlm_direction(
                            vlm_rgb,
                            host=vlm_host,
                            port=vlm_port,
                            model=vlm_model,
                            task_description=getattr(variant, "task_description", None),
                            max_tokens=int(variant.get("vlm_max_tokens", 256)),
                            prompt_style=_ps,
                            eef_pos_world=_eef3,
                            depth_plumb_sim=env.sim if _pl else None,
                            depth_plumb_obs=obs if _pl else None,
                            depth_plumb_layers=_plumb_layers if _pl else None,
                        )
                        step_vlm_raw = direction_text if direction_text is not None else ""
                        direction = direction_text_to_unit_vector(direction_text)
                        if direction is not None:
                            direction = fix_libero_vlm_lateral_direction(direction)
                            direction = steering_vector_xyz_unit(direction)
                            direction = maybe_invert_steering_direction(
                                direction, int(variant.get("invert_vlm_steering", 0)) == 1
                            )
                        env_step = env_steps_before_main_loop + t
                        vec_str = (
                            np.array2string(np.asarray(direction, dtype=np.float32), precision=4)
                            if direction is not None
                            else "None"
                        )
                        print(
                            f"[VLM gather] env_step={env_step} collect_loop_t={t} "
                            f"query_idx={base_query_idx} raw={direction_text!r} parsed_unit={vec_str}"
                        )
                    except ValueError:
                        raise
                    except Exception as e:
                        print(f"VLM steering query failed: {e}, falling back to normal noise")

                if direction is not None:
                    vlm_text_this_step = direction_text
                    vlm_vec_this_step = np.asarray(direction, dtype=np.float32)
                    last_vlm_caption = (direction_text or "").strip()
                    last_vlm_unit = vlm_vec_this_step.copy()
                elif use_vlm_this_step and direction_text is not None:
                    last_vlm_caption = (direction_text or "").strip()
                    last_vlm_unit = None

                debug_direct = vlm_steering_debug_mode and use_vlm_this_step
                if debug_direct:
                    env_adim = int(variant.get("libero_env_action_dim", 7))
                    dbg_scale = float(variant.get("vlm_debug_action_scale", 0.05))
                    direct_vec = _vlm_direction_to_libero_env_action(direction, env_adim, dbg_scale)
                    actions = np.tile(direct_vec, (horizon, 1)).astype(np.float32)
                    rng, sk = jax.random.split(rng)
                    last_noise = jax.random.normal(sk, (1, horizon, 32))
                    raw_chunk = last_noise[0, : agent.action_chunk_shape[0], :]
                    actions_noise = np.reshape(
                        np.asarray(jax.device_get(raw_chunk)),
                        agent.action_chunk_shape,
                    )
                    last_actions_noise = actions_noise
                    last_direct_actions = actions
                elif direction is not None and vlm_steering_noise_inversion:
                    actions, noise_np = infer_pi0_steering_via_inverted_noise(
                        agent_dp,
                        obs_pi_zero,
                        direction,
                        horizon=horizon,
                        per_step_action_scale=vlm_inversion_action_scale,
                        invert_num_steps=vlm_inversion_num_steps,
                        return_noise=True,
                    )
                    last_noise = jnp.asarray(noise_np)
                    actions_noise = last_noise[0, : agent.action_chunk_shape[0], :]
                    last_actions_noise = actions_noise
                    last_direct_actions = None
                    env_step = env_steps_before_main_loop + t
                    print(
                        f"[VLM gather] noise_inversion env_step={env_step} collect_loop_t={t} "
                        f"query_idx={base_query_idx} invert_steps={vlm_inversion_num_steps}"
                    )
                elif direction is not None and vlm_steering_noise_direct:
                    noise_np = steering_direction_to_pi0_initial_noise(
                        direction,
                        horizon=horizon,
                        noise_dim=32,
                        scale=vlm_noise_direction_scale,
                    )
                    last_noise = jnp.asarray(noise_np)
                    actions = agent_dp.infer(obs_pi_zero, noise=last_noise)["actions"]
                    actions_noise = last_noise[0, : agent.action_chunk_shape[0], :]
                    last_actions_noise = actions_noise
                    last_direct_actions = None
                    env_step = env_steps_before_main_loop + t
                    print(
                        f"[VLM gather] noise_direct env_step={env_step} collect_loop_t={t} "
                        f"query_idx={base_query_idx}"
                    )
                elif direction is not None:
                    current_eef_f = np.asarray(current_eef, dtype=np.float32).reshape(3)
                    coord_k = float(variant.get("vlm_coord_opt_k", 0.1))
                    coord_rng = np.random.default_rng(int(variant.seed) + env_steps_before_main_loop + t)
                    actions, noise = infer_pi0_coordinate_optimize_noise(
                        agent_dp,
                        obs_pi_zero,
                        direction,
                        current_eef_f,
                        horizon=horizon,
                        pre_final_noise_std=coord_k,
                        noise_sample_rng=coord_rng,
                        score_num_steps=_VLM_SEQ_SCORE_NUM_STEPS,
                        action_representation=_VLM_SEQ_ACTION_REP,
                        return_noise=True,
                    )
                    actions_noise = noise[0, : agent.action_chunk_shape[0], :]
                    last_noise = noise
                    last_actions_noise = actions_noise
                    last_direct_actions = None
                    env_step = env_steps_before_main_loop + t
                    print(
                        f"[VLM gather] sequential_noise_opt env_step={env_step} collect_loop_t={t} "
                        f"query_idx={base_query_idx}"
                    )
                else:
                    last_direct_actions = None
                    if i == -1:
                        noise_np = np.asarray(
                            jax.device_get(jax.random.normal(key, (1, horizon, 32))),
                            dtype=np.float32,
                        )
                        if _sac_1x7(variant):
                            noise_np = _refresh_pi0_noise_padding_dims(
                                noise_np, variant, replan_index=base_query_idx
                            )
                            last_actions_noise = noise_np[0, :1, :7].astype(np.float32)
                        else:
                            last_actions_noise = noise_np[0, :1, :]
                        last_noise = jnp.asarray(noise_np)
                        actions = agent_dp.infer(obs_pi_zero, noise=last_noise)["actions"]
                    elif _sac_1x7(variant):
                        actions_noise = agent.sample_actions(obs_dict)
                        actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                        last_actions_noise = _buffer_action_from_noise(actions_noise, variant)
                        last_noise = _pi0_noise_from_sac_action(
                            actions_noise, horizon, variant, replan_index=base_query_idx
                        )
                        actions = agent_dp.infer(obs_pi_zero, noise=last_noise)["actions"]
                    else:
                        actions_noise = agent.sample_actions(obs_dict)
                        actions_noise = np.reshape(actions_noise, agent.action_chunk_shape)
                        noise = np.repeat(actions_noise[-1:, :], horizon - actions_noise.shape[0], axis=0)
                        noise = jax.numpy.concatenate([actions_noise, noise], axis=0)[None]
                        last_noise = noise
                        last_actions_noise = actions_noise
                        actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
            else:
                noise = last_noise
                actions_noise = last_actions_noise
                if (
                    vlm_steering_debug_mode
                    and t < vlm_steering_max_timesteps
                    and last_direct_actions is not None
                ):
                    actions = last_direct_actions
                elif noise is None:
                    rng, key = jax.random.split(rng)
                    noise = jax.random.normal(key, (1, horizon, 32))
                    actions_noise = noise[0, : agent.action_chunk_shape[0], :]
                    actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
                else:
                    actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]

            if _sac_1x7(variant):
                action_list.append(_buffer_action_from_noise(last_actions_noise, variant))
            else:
                action_list.append(actions_noise)
            obs_list.append(obs_dict)

            if np.ndim(actions) == 3 and actions.shape[0] == 1:
                actions = np.asarray(actions[0])

        action_t = actions[t % query_frequency]
        if np.ndim(action_t) > 1:
            action_t = np.asarray(action_t).flatten()
        if save_first_vlm_traj and vlm_text_this_step is not None:
            first_vlm_images.append(curr_image.copy())
            first_vlm_direction_texts.append(vlm_text_this_step)
            first_vlm_direction_vectors.append(vlm_vec_this_step)
            first_vlm_actions.append(np.asarray(action_t, dtype=np.float32))
        if "libero" in variant.env:
            obs, reward, done, _ = env.step(action_t)
        elif "aloha" in variant.env:
            obs, reward, terminated, truncated, _ = env.step(action_t)
            done = terminated or truncated

        if _live_preview_active[0]:
            phase_tag = (
                f"phase1 VLM  step {t + 1}/{max_timesteps - wait}"
                if t < vlm_steering_max_timesteps and use_vlm_steering
                else f"phase1 post  step {t + 1}/{max_timesteps - wait}"
            )
            mode_tag = vlm_steering_mode if use_vlm_steering else "no-vlm"
            unit_str = (
                np.array2string(last_vlm_unit, precision=2, separator=",")
                if last_vlm_unit is not None
                else "None"
            )
            cap_short = (last_vlm_caption.replace("\n", " "))[:80]
            preview_lines = [
                phase_tag,
                f"mode={mode_tag}  reward={float(reward):.2f}",
                f"vlm_unit={unit_str}",
                f"vlm: {cap_short}" if cap_short else "vlm: <pending>",
            ]
            _preview(obs, preview_lines)

        rewards.append(reward)
        image_list.append(curr_image)
        if vlm_traj_captions is not None:
            vlm_traj_captions.append(step_vlm_raw)
        if done:
            break

    curr_image = obs_to_img(obs, variant)
    qpos = obs_to_qpos(obs, variant)
    obs_dict = {
        "pixels": curr_image[np.newaxis, ..., np.newaxis],
        "state": qpos[np.newaxis, ..., np.newaxis],
    }
    obs_list.append(obs_dict)
    image_list.append(curr_image)
    if vlm_traj_captions is not None:
        vlm_traj_captions.append("")

    rewards = np.array(rewards)
    episode_return = np.sum(rewards[rewards != None])  # noqa: E711 (matches original)
    is_success = (reward == env_max_reward)
    print(f"Rollout Done: {episode_return=}, Success: {is_success}")

    if is_success:
        query_steps = len(action_list)
        rewards = np.concatenate([-np.ones(query_steps - 1), [0]])
        masks = np.concatenate([np.ones(query_steps - 1), [0]])
    else:
        query_steps = len(action_list)
        rewards = -np.ones(query_steps)
        masks = np.ones(query_steps)

    if save_first_vlm_traj and first_vlm_images:
        out_dir = getattr(variant, "outputdir", ".")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "first_vlm_trajectory.npz")
        np.savez(
            out_path,
            images=np.array(first_vlm_images, dtype=np.uint8),
            vlm_direction_text=np.array(first_vlm_direction_texts, dtype=object),
            vlm_direction_vector=np.array(first_vlm_direction_vectors, dtype=np.float32),
            actions=np.array(first_vlm_actions, dtype=np.float32),
        )
        print(f"Saved first VLM trajectory debug data to {out_path} ({len(first_vlm_images)} steps)")

    out = {
        "observations": obs_list,
        "actions": action_list,
        "rewards": rewards,
        "masks": masks,
        "is_success": is_success,
        "episode_return": episode_return,
        "images": image_list,
        "env_steps": t + 1,
    }
    if vlm_traj_captions is not None:
        out["vlm_traj_captions"] = vlm_traj_captions
    return out
