"""
Variant of train_utils_sim_variable that uses VLM steering for DSRL when no successes
have been recorded yet. Requires a VLM served by vllm on a configurable port.

Flow when use_vlm_steering is True (and no successes yet):
  1. Query VLM for planar steering JSON; parse to a 3D unit vector.
  2. While ``t < vlm_steering_max_timesteps``: either **sequential** coordinate optimization in Pi0 noise space
     (``vlm_steering_mode=coord_opt``, default; same as eval ``--vlm_best_of_n -1``), or
     **direction → noise** (``vlm_steering_mode=noise_direct``): ``steering_direction_to_pi0_initial_noise`` then ``infer``.
  3. After ``vlm_steering_max_timesteps``, use the same Gaussian/SAC noise path as when VLM is off.

  Optional `vlm_steering_debug_mode=1`: bypass PI0+sequential opt — apply `--vlm_debug_action_scale` * unit direction
  as Libero delta action; skip replay inserts for env steps before `vlm_debug_skip_buffer_env_steps`
  (default: same as `vlm_steering_max_timesteps`).
"""
import io
import logging
import textwrap
from collections import deque
from typing import Optional, Tuple
import os
from tqdm import tqdm
import numpy as np
import wandb
import jax
from openpi_client import image_tools
import math

# Re-use everything from the base module except what we override
from .train_utils_sim_variable import (
    add_online_data_to_buffer,
    perform_control_eval,
    obs_to_img,
    obs_to_vlm_rgb,
    obs_to_pi_zero_input,
    obs_to_qpos,
    LIBERO_DUMMY_ACTION,
    get_beta_at_step,
    SCHEDULE,
)
from .vlm_noise_coordinate_optimize import infer_pi0_coordinate_optimize_noise
from .vlm_steering import (
    query_vlm_direction,
    direction_text_to_unit_vector,
    fix_libero_vlm_lateral_direction,
    maybe_invert_steering_direction,
    steering_direction_to_pi0_initial_noise,
    steering_vector_xyz_unit,
)

# Match eval_steer_then_base_snapshot_cv2 Pi0 steering score.
_VLM_SEQ_SCORE_NUM_STEPS = 5
_VLM_SEQ_ACTION_REP = "delta"

logger = logging.getLogger(__name__)


def _vlm_direction_to_libero_env_action(
    direction: Optional[np.ndarray],
    action_dim: int,
    scale: float,
) -> np.ndarray:
    """Map VLM 3D unit direction (or None) to a Libero env delta action.

    First 3: scaled position delta; middle axes: 0; last dim (gripper): -1 (open), matching dummy style.
    """
    a = np.zeros(action_dim, dtype=np.float32)
    if direction is not None:
        d = np.asarray(direction, dtype=np.float32).reshape(3) * np.float32(scale)
        a[:3] = d
    if action_dim >= 7:
        a[6] = -1.0
    return a


def _draw_vlm_overlay_frame(
    frame: np.ndarray,
    instruction: str,
    *,
    max_width_chars: int = 48,
    font_size: int = 16,
    margin: int = 8,
) -> np.ndarray:
    """Return uint8 (H,W,3) with instruction text at bottom (same style as plot_libero_vlm_rollout_visualize)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8).copy())
    if img.mode != "RGB":
        img = img.convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    text = (instruction or "").strip()
    if not text:
        return np.array(img.convert("RGB"), dtype=np.uint8)

    wrapped = textwrap.fill(text, width=max_width_chars)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font)
    th = bbox[3] - bbox[1]
    pad = margin
    box_h = min(h // 2, th + 2 * pad + 4)
    y0 = h - box_h
    overlay = Image.new("RGBA", (w, box_h), (0, 0, 0, 160))
    img.paste(overlay, (0, y0), overlay)
    draw = ImageDraw.Draw(img, "RGBA")
    tx = pad
    ty = y0 + pad
    draw.multiline_text((tx, ty), wrapped, fill=(255, 255, 255, 255), font=font)
    return np.array(img.convert("RGB"), dtype=np.uint8)


def build_vlm_traj_visual_gif_and_frames(
    image_list: list,
    vlm_captions: list,
    vlm_steering_max_timesteps: int,
    fps_vlm: float = 2.0,
    fps_rest: float = 20.0,
) -> Tuple[Optional[bytes], Optional[np.ndarray]]:
    """Build variable-duration GIF bytes and stacked RGB frames (T,H,W,3) uint8.

    W&B reliably ingests MP4 from numpy (T,C,H,W) like eval_video; GIF bytes are for disk /
    exact 2fps vs 20fps timing. Returns (None, None) if inputs are invalid.
    """
    from PIL import Image

    if not image_list or len(image_list) != len(vlm_captions):
        return None, None
    n = len(image_list)
    durations_ms = []
    pil_frames = []
    composed_rgb = []
    for idx in range(n):
        frame = np.asarray(image_list[idx], dtype=np.uint8)
        cap = str(vlm_captions[idx]) if vlm_captions[idx] is not None else ""
        composed = _draw_vlm_overlay_frame(frame, cap)
        composed_rgb.append(composed)
        pil_frames.append(Image.fromarray(composed))
        if idx < vlm_steering_max_timesteps:
            durations_ms.append(max(1, int(round(1000.0 / max(fps_vlm, 1e-6)))))
        else:
            durations_ms.append(max(1, int(round(1000.0 / max(fps_rest, 1e-6)))))
    buf = io.BytesIO()
    if len(pil_frames) == 1:
        pil_frames[0].save(buf, format="GIF", duration=durations_ms[0], loop=0)
    else:
        pil_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations_ms,
            loop=0,
        )
    stack = np.stack(composed_rgb, axis=0).astype(np.uint8, copy=False)
    return buf.getvalue(), stack


def _vlm_traj_wandb_avg_fps(
    num_frames: int,
    vlm_steering_max_timesteps: int,
    fps_vlm: float = 2.0,
    fps_rest: float = 20.0,
) -> float:
    """Constant MP4 fps so total playback length matches variable-duration GIF."""
    T = num_frames
    if T <= 0:
        return fps_rest
    n_vlm = min(vlm_steering_max_timesteps, T)
    duration_s = n_vlm / max(fps_vlm, 1e-6) + max(0, T - n_vlm) / max(fps_rest, 1e-6)
    if duration_s <= 0:
        return fps_rest
    return float(np.clip(T / duration_s, 1.0, 60.0))


def collect_traj(variant, agent, env, i, agent_dp=None, wait=0, use_vlm_steering=False, save_first_vlm_traj=False):
    query_frequency = max(1, variant.get("query_freq", 1))
    residual_query_freq = max(1, variant.get("residual_query_freq", 1))
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward

    agent._rng, rng = jax.random.split(agent._rng)

    if 'libero' in variant.env:
        obs = env.reset()
    elif 'aloha' in variant.env:
        obs, _ = env.reset()

    image_list = []
    rewards = []
    action_list = []
    obs_list = []
    last_noise = None
    last_actions_noise = None
    # For first VLM trajectory debug save: (image, vlm_text, vlm_vector, action) per VLM query step
    first_vlm_images = []
    first_vlm_direction_texts = []
    first_vlm_direction_vectors = []
    first_vlm_actions = []
    # Per env-step captions for W&B GIF (raw VLM string on query steps when steering is active; else "").
    vlm_traj_captions = [] if use_vlm_steering else None

    env_steps_before_main_loop = 0
    for _ in range(wait):
        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
        env_steps_before_main_loop += 1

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
                if 'libero' in variant.env:
                    obs, reward, done, _ = env.step(action_t)
                elif 'aloha' in variant.env:
                    obs, reward, terminated, truncated, _ = env.step(action_t)
                    done = terminated or truncated
                env_steps_before_main_loop += 1
                if done:
                    obs = env.reset()
                    if 'aloha' in variant.env:
                        obs, _ = obs
                    break
            sim_state = env.get_sim_state()
            if 'libero' in variant.env:
                _ = env.reset()
            elif 'aloha' in variant.env:
                _, _ = env.reset()
            env.set_init_state(sim_state)

    horizon = 10 if "pi05" in variant.openpi_config else 50
    vlm_host = variant.get("vlm_steering_host", "localhost")
    vlm_port = variant.get("vlm_steering_port", 0)
    vlm_model = variant.get("vlm_steering_model", "")
    # VLM sequential steering only for the first N env steps of each rollout (collect_loop index t after wait/probe).
    vlm_steering_max_timesteps = int(variant.get("vlm_steering_max_timesteps", 70))
    vlm_steering_debug_mode = int(variant.get("vlm_steering_debug_mode", 0)) == 1
    # Reused across residual-query chunks while t < vlm_steering_max_timesteps in debug mode.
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
                'pixels': curr_image[np.newaxis, ..., np.newaxis],
                'state': qpos[np.newaxis, ..., np.newaxis],
            }
        else:
            obs_dict = {
                'pixels': curr_image[np.newaxis, ..., np.newaxis],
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
                        # Pi0-aligned 224×224, not obs_to_img / SAC resize_image (e.g. 84).
                        vlm_rgb = obs_to_vlm_rgb(obs, variant)
                        direction_text = query_vlm_direction(
                            vlm_rgb,
                            host=vlm_host,
                            port=vlm_port,
                            model=vlm_model,
                            task_description=getattr(variant, "task_description", None),
                            max_tokens=int(variant.get("vlm_max_tokens", 256)),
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

                debug_direct = vlm_steering_debug_mode and use_vlm_this_step
                if debug_direct:
                    # Literal VLM command → env (no PI0 / sequential opt). Random SAC noise kept for buffer sanity.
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
                        coord_opt_k=coord_k,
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
                    # Fallback: same as base train_utils_sim_variable
                    last_direct_actions = None
                    if i == -1:
                        noise = jax.random.normal(key, (1, *agent.action_chunk_shape))
                        noise_repeat = jax.numpy.repeat(noise[:, -1:, :], horizon - noise.shape[1], axis=1)
                        noise = jax.numpy.concatenate([noise, noise_repeat], axis=1)
                        actions_noise = noise[0, : agent.action_chunk_shape[0], :]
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
                    # Should not happen if get_new_noise was True at least once
                    rng, key = jax.random.split(rng)
                    noise = jax.random.normal(key, (1, horizon, 32))
                    actions_noise = noise[0, : agent.action_chunk_shape[0], :]
                    actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]
                else:
                    actions = agent_dp.infer(obs_pi_zero, noise=noise)["actions"]

            action_list.append(actions_noise)
            obs_list.append(obs_dict)

            if np.ndim(actions) == 3 and actions.shape[0] == 1:
                actions = np.asarray(actions[0])  # (horizon, action_dim)

        action_t = actions[t % query_frequency]
        if np.ndim(action_t) > 1:
            action_t = np.asarray(action_t).flatten()
        if save_first_vlm_traj and vlm_text_this_step is not None:
            first_vlm_images.append(curr_image.copy())
            first_vlm_direction_texts.append(vlm_text_this_step)
            first_vlm_direction_vectors.append(vlm_vec_this_step)
            first_vlm_actions.append(np.asarray(action_t, dtype=np.float32))
        if 'libero' in variant.env:
            obs, reward, done, _ = env.step(action_t)
        elif 'aloha' in variant.env:
            obs, reward, terminated, truncated, _ = env.step(action_t)
            done = terminated or truncated

        rewards.append(reward)
        image_list.append(curr_image)
        # One caption per frame: same index as curr_image (pre-step obs). Non-empty only when we
        # actually called the VLM this step (t % query_freq == 0, get_new_noise, t < vlm_max, etc.).
        if vlm_traj_captions is not None:
            vlm_traj_captions.append(step_vlm_raw)
        if done:
            break

    curr_image = obs_to_img(obs, variant)
    qpos = obs_to_qpos(obs, variant)
    obs_dict = {
        'pixels': curr_image[np.newaxis, ..., np.newaxis],
        'state': qpos[np.newaxis, ..., np.newaxis],
    }
    obs_list.append(obs_dict)
    image_list.append(curr_image)
    if vlm_traj_captions is not None:
        vlm_traj_captions.append("")

    rewards = np.array(rewards)
    episode_return = np.sum(rewards[rewards != None])
    is_success = (reward == env_max_reward)
    print(f'Rollout Done: {episode_return=}, Success: {is_success}')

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
        'observations': obs_list,
        'actions': action_list,
        'rewards': rewards,
        'masks': masks,
        'is_success': is_success,
        'episode_return': episode_return,
        'images': image_list,
        'env_steps': t + 1,
    }
    if vlm_traj_captions is not None:
        out['vlm_traj_captions'] = vlm_traj_captions
    return out


def trajwise_alternating_training_loop(variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger,
                                     perform_control_evals=True, shard_fn=None, agent_dp=None, init_states=None, wait=0, start_step=0):
    replay_buffer_iterator = replay_buffer.get_iterator(variant.batch_size)
    if shard_fn is not None:
        replay_buffer_iterator = map(shard_fn, replay_buffer_iterator)

    kl_buffer = deque(maxlen=1000)
    total_env_steps = 0
    i = start_step
    num_successes_so_far = getattr(variant, "initial_num_successes", 0)
    vlm_port = variant.get("vlm_steering_port", 0)
    use_vlm_steering = (vlm_port > 0 and num_successes_so_far < 5)
    first_vlm_traj_saved = False

    wandb_logger.log({'num_online_samples': 0}, step=i)
    wandb_logger.log({'num_online_trajs': 0}, step=i)
    wandb_logger.log({'env_steps': 0}, step=i)
    if vlm_port > 0:
        wandb_logger.log({'vlm_steering_active': int(use_vlm_steering)}, step=i)

    with tqdm(total=variant.max_steps, initial=start_step) as pbar:
        while i <= variant.max_steps:
            save_first_vlm = use_vlm_steering and not first_vlm_traj_saved
            traj = collect_traj(variant, agent, env, i, agent_dp, wait=wait, use_vlm_steering=use_vlm_steering, save_first_vlm_traj=save_first_vlm)
            if save_first_vlm:
                first_vlm_traj_saved = True
            num_successes_so_far += int(traj['is_success'])
            if use_vlm_steering and num_successes_so_far >= 5:
                use_vlm_steering = False
                print("First success recorded; disabling VLM steering for future trajectories.")

            traj_id = online_replay_buffer._traj_counter
            skip_buf = 0
            if int(variant.get("vlm_steering_debug_mode", 0)) == 1:
                sb = int(variant.get("vlm_debug_skip_buffer_env_steps", -1))
                if sb < 0:
                    sb = int(variant.get("vlm_steering_max_timesteps", 70))
                skip_buf = sb
            add_online_data_to_buffer(
                variant, traj, online_replay_buffer, skip_env_steps_for_insert=skip_buf
            )
            total_env_steps += traj['env_steps']
            print('online buffer timesteps length:', len(online_replay_buffer))
            print('online buffer num traj:', traj_id + 1)
            print('total env steps:', total_env_steps)

            vlm_traj_interval = int(variant.get("vlm_traj_wandb_interval", 20))
            if (
                use_vlm_steering
                and vlm_traj_interval > 0
                and online_replay_buffer._traj_counter % vlm_traj_interval == 0
            ):
                caps = traj.get("vlm_traj_captions")
                imgs = traj.get("images")
                if caps is not None and imgs is not None:
                    vlm_max_t = int(variant.get("vlm_steering_max_timesteps", 70))
                    gif_bytes, frames_rgb = build_vlm_traj_visual_gif_and_frames(
                        imgs,
                        caps,
                        vlm_max_t,
                        fps_vlm=2.0,
                        fps_rest=20.0,
                    )
                    if gif_bytes and frames_rgb is not None and frames_rgb.size > 0:
                        out_dir = getattr(variant, "outputdir", ".") or "."
                        os.makedirs(out_dir, exist_ok=True)
                        gif_path = os.path.join(out_dir, "debug_vlm_traj_last.gif")
                        with open(gif_path, "wb") as f:
                            f.write(gif_bytes)
                        nt = online_replay_buffer._traj_counter
                        T = int(frames_rgb.shape[0])
                        avg_fps = _vlm_traj_wandb_avg_fps(T, vlm_max_t, 2.0, 20.0)
                        # Same pattern as eval_video in train_utils_sim_variable (numpy TCWH + fps).
                        vid = np.ascontiguousarray(frames_rgb.transpose(0, 3, 1, 2))
                        # Use training step i (same x-axis as eval_video, training/*, etc.), not total_env_steps.
                        wandb_step = int(i)
                        if wandb_logger.wandb_logging:
                            wandb_logger.log(
                                {"debug/vlm_traj": wandb.Video(vid, fps=avg_fps)},
                                step=wandb_step,
                            )
                            logger.log(
                                logging.INFO,
                                "wandb debug/vlm_traj: %d frames, avg_fps=%.2f, online_traj=%d, "
                                "wandb_step=%d (training i), total_env_steps=%d, gif=%s",
                                T,
                                avg_fps,
                                nt,
                                wandb_step,
                                int(total_env_steps),
                                gif_path,
                            )
                        else:
                            logger.log(
                                logging.INFO,
                                "skipped wandb debug/vlm_traj (wandb off: nonempty --prefix); "
                                "saved timed GIF to %s (online_traj=%d, training i=%d, total_env_steps=%d)",
                                gif_path,
                                nt,
                                int(i),
                                int(total_env_steps),
                            )

            if variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = len(traj["rewards"]) * variant.multi_grad_step

            if len(online_replay_buffer) > variant.start_online_updates:
                for _ in range(num_gradsteps):
                    if i == 0:
                        print('performing evaluation for initial checkpoint')
                        if perform_control_evals:
                            print(f"init states: {len(init_states)} states")
                            perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)
                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                    batch = next(replay_buffer_iterator)
                    update_info = agent.update(batch)
                    kl_value = jax.device_get(update_info["kl"])
                    kl_buffer.append(float(kl_value))

                    pbar.update()
                    i += 1

                    if variant.drop_every > 0 and i > 0 and i % variant.drop_every == 1000:
                        current_beta = agent.beta
                        closest_idx = -1
                        min_diff = 1e9
                        for idx, b in enumerate(SCHEDULE):
                            diff = abs(b - current_beta)
                            if diff < min_diff:
                                min_diff = diff
                                closest_idx = idx
                        if min_diff < 1e-4:
                            if closest_idx + 1 < len(SCHEDULE):
                                new_beta = SCHEDULE[closest_idx + 1]
                                agent.beta = new_beta
                                print(f"Step {i}: Dropping beta from {current_beta} to {new_beta}")

                    if i % variant.log_interval == 0 or (i % 20 == 1 and i < variant.log_interval):
                        update_info = {k: jax.device_get(v) for k, v in update_info.items()}
                        for k, v in update_info.items():
                            if v.ndim == 0:
                                wandb_logger.log({f'training/{k}': v}, step=i)
                            elif v.ndim <= 2:
                                wandb_logger.log_histogram(f'training/{k}', v, i)
                        if len(kl_buffer) > 10:
                            kl95 = float(np.percentile(kl_buffer, 95))
                            wandb_logger.log({'training/kl95': kl95}, step=i)
                            kl_buffer.clear()
                        wandb_logger.log({
                            'replay_buffer_size': len(online_replay_buffer),
                            'episode_return (exploration)': traj['episode_return'],
                            'is_success (exploration)': int(traj['is_success']),
                            'training/beta': agent.beta,
                        }, i)

                    if i % variant.eval_interval == 0:
                        wandb_logger.log({'num_online_samples': len(online_replay_buffer)}, step=i)
                        wandb_logger.log({'num_online_trajs': traj_id + 1}, step=i)
                        wandb_logger.log({'env_steps': total_env_steps}, step=i)
                        wandb_logger.log({'vlm_steering_active': int(use_vlm_steering)}, step=i)
                        success_rate = 0.0
                        if perform_control_evals:
                            print(f"init states: {init_states}")
                            success_rate = perform_control_eval(agent, eval_env, i, variant, wandb_logger, agent_dp, initial_states=init_states, wait=wait)

                        if hasattr(agent, 'perform_eval'):
                            agent.perform_eval(variant, i, wandb_logger, replay_buffer, replay_buffer_iterator, eval_env)

                        if variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                            save_dir = os.path.abspath(variant.outputdir)
                            agent.save_checkpoint(save_dir, i, variant.checkpoint_interval)
                            cp_dir = os.path.join(save_dir, f"checkpoint_{i}")
                            if os.path.exists(cp_dir):
                                with open(os.path.join(cp_dir, f"success_rate_{success_rate:.2f}.txt"), "w") as f:
                                    f.write(str(success_rate))

                        if success_rate >= 1.0:
                            print(f"Goal reached: success rate is {success_rate}. Stopping training at step {i}.")
                            return

                        if i < 250000:
                            variant.eval_interval = 50000
                            variant.checkpoint_interval = 50000
                        else:
                            variant.eval_interval = 20000
                            variant.checkpoint_interval = 20000
