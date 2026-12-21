"""Expert-policy + FRS steering eval (dual GPU)."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import tqdm
from libero.libero import benchmark
from PIL import Image

from steerable_rl.eval.base_runner import _resolve_max_steps, _split_task_ids
from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy
from steerable_rl.eval.config import ExperimentConfig
from steerable_rl.eval.run_paths import build_run_session_id, output_root as _output_root
from steerable_rl.image.policy_preprocess import preprocess_policy_images
from steerable_rl.serve.dual_policy import load_dual_policies, validate_dual_gpu_layout
from steerable_rl.steer import frs
from steerable_rl.steer.expert_config import ExpertSteeringConfig
from steerable_rl.steer.expert_pipeline import ExpertSteeringPipeline
from steerable_rl.utils.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    quat2axisangle,
)

logger = logging.getLogger(__name__)


def _effective_chunk_steps(cfg: ExperimentConfig, steer: ExpertSteeringConfig) -> int:
    if steer.chunk_steps is not None:
        return steer.chunk_steps
    return cfg.chunk_steps


def run_expert_eval(
    cfg: ExperimentConfig,
    base_policy: ResolvedPolicy,
    expert_policy: ResolvedPolicy,
    steer: ExpertSteeringConfig,
    pkg_root: Path,
) -> None:
    if cfg.parallel_processes > 0:
        raise NotImplementedError("parallel_processes > 1 is not implemented for expert eval yet")

    expert_resolved = expert_policy
    if expert_resolved is None:
        raise ValueError("expert_policy is required for type=expert")

    validate_dual_gpu_layout(steer.base_device, steer.expert_device)
    chunk_steps = _effective_chunk_steps(cfg, steer)

    if cfg.headless:
        os.environ.setdefault("MUJOCO_GL", "egl")
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            os.environ.setdefault("EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
            os.environ.setdefault(
                "MUJOCO_EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
            )

    run_session_id = build_run_session_id(cfg)
    output_root = _output_root(cfg, pkg_root)
    rollout_dir = output_root / "rollouts" / run_session_id
    log_dir = output_root / "logs" / run_session_id
    rollout_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    policies = load_dual_policies(
        base_policy,
        expert_resolved,
        base_device=steer.base_device,
        expert_device=steer.expert_device,
    )
    action_horizon = frs.policy_action_horizon(policies.base)
    pipeline = ExpertSteeringPipeline(steer, policies)

    print(
        "Expert steering run:\n"
        f"  rollouts -> {rollout_dir.resolve()}\n"
        f"  base={base_policy.name} expert={expert_resolved.name}\n"
        f"  base_device={steer.base_device} expert_device={steer.expert_device}\n"
        f"  manipulate_cosine_threshold={steer.manipulate_cosine_threshold}\n"
        f"  action_horizon={action_horizon} chunk_steps={chunk_steps}",
        flush=True,
    )

    benchmark_dict = benchmark.get_benchmark_dict()
    total_episodes = 0
    total_successes = 0

    for benchmark_name, task_spec in cfg.task_conf.items():
        if benchmark_name not in benchmark_dict:
            raise KeyError(f"Unknown benchmark {benchmark_name!r}")
        task_suite = benchmark_dict[benchmark_name]()
        split_task_ids = _split_task_ids(cfg, task_suite.n_tasks, task_spec)
        max_steps = _resolve_max_steps(cfg, benchmark_name)

        expt_foldername = f"{cfg.prefix}-{benchmark_name}-{base_policy.model_family}"
        expt_rollout_dir = rollout_dir / expt_foldername
        expt_vid_dir = expt_rollout_dir / "videos"
        expt_traj_dir = expt_rollout_dir / "traj"
        for d in (expt_rollout_dir, expt_vid_dir, expt_traj_dir):
            d.mkdir(parents=True, exist_ok=True)

        expt_log_dir = log_dir / expt_foldername
        expt_log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(expt_log_dir / f"{cfg.split}-{cfg.prefix}-expert-{cfg.seed}.txt", "w")

        for task_id in split_task_ids:
            task = task_suite.get_task(task_id)
            task_description = task.language
            initial_states = task_suite.get_task_init_states(task_id)
            task_episodes = 0
            task_successes = 0

            for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
                episode_rng = np.random.default_rng(seed=[task_id, episode_idx])
                episode_key = (
                    f"{task_description}-{task_id}-epid_{episode_idx}-seed_{cfg.seed}".replace(
                        " ", "_"
                    )
                )
                json_log_filepath = expt_rollout_dir / f"{episode_key}.json"
                if json_log_filepath.exists():
                    continue

                env, _ = get_libero_env(task, resolution=256)
                env.seed(cfg.seed + episode_idx)
                env.reset()
                if cfg.use_init_states:
                    obs = env.set_init_state(initial_states[episode_idx])

                for _ in range(cfg.num_steps_wait):
                    obs, _, _, _ = env.step(get_libero_dummy_action(base_policy.model_family))

                chunk_idx = 0
                vis_img_list: list[np.ndarray] = []
                expert_generations: dict[int, dict] = {}
                states_list: list[np.ndarray] = []
                actions_list: list[np.ndarray] = []
                noises_list: list[np.ndarray] = []
                expert_chunks_list: list[np.ndarray] = []
                action_chunk: np.ndarray | None = None
                done = False

                for t in range(max_steps):
                    img = np.ascontiguousarray(obs["agentview_image"][::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                    if base_policy.flip_horizontally:
                        img = img[:, ::-1]
                        wrist_img = wrist_img[:, ::-1]
                    vis_img = np.concatenate([img, wrist_img], axis=1)

                    curr_state = np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    )

                    if chunk_idx == 0:
                        base_img, base_wrist, _ = preprocess_policy_images(
                            obs["agentview_image"],
                            obs["robot0_eye_in_hand_image"],
                            cfg.resize_size,
                            base_policy.flip_horizontally,
                        )
                        policy_obs = {
                            "observation/image": base_img,
                            "observation/wrist_image": base_wrist,
                            "observation/state": curr_state,
                            "prompt": str(task_description),
                        }

                        expert_img, expert_wrist, _ = preprocess_policy_images(
                            obs["agentview_image"],
                            obs["robot0_eye_in_hand_image"],
                            cfg.resize_size,
                            expert_resolved.flip_horizontally,
                        )
                        expert_obs = {
                            "observation/image": expert_img,
                            "observation/wrist_image": expert_wrist,
                            "observation/state": curr_state,
                            "prompt": str(task_description),
                        }

                        plan = pipeline.plan_replan(
                            policy_obs=policy_obs,
                            expert_obs=expert_obs,
                            rng=episode_rng,
                        )
                        action_chunk = plan.action_chunk
                        expert_generations[t] = plan.expert_output
                        if steer.save_steering_traj:
                            noises_list.append(np.asarray(plan.noises).squeeze())
                            expert_chunks_list.append(plan.expert_chunk)

                    assert action_chunk is not None
                    action = action_chunk[chunk_idx]
                    chunk_idx += 1
                    if chunk_idx >= chunk_steps:
                        chunk_idx = 0

                    vis_img_list.append(vis_img)
                    states_list.append(curr_state)
                    actions_list.append(np.asarray(action))

                    obs, _, done, _ = env.step(np.asarray(action).tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break

                task_episodes += 1
                total_episodes += 1

                vid_path = expt_vid_dir / f"{task_id}-{bool(done)}-{episode_key}.mp4"
                pil_images = [Image.fromarray(im) for im in vis_img_list]
                if pil_images:
                    w, h = pil_images[0].size
                    writer = cv2.VideoWriter(
                        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)
                    )
                    for pil_img in pil_images:
                        frame = np.array(pil_img)
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    writer.release()

                payload: dict = {
                    "success": bool(done),
                    "expert_generations": expert_generations,
                    "steering": {
                        "manipulate_cosine_threshold": steer.manipulate_cosine_threshold,
                        "base_device": steer.base_device,
                        "expert_device": steer.expert_device,
                    },
                }
                if steer.save_steering_traj and noises_list:
                    payload["noises"] = np.array(noises_list)
                    payload["expert_chunks"] = np.array(expert_chunks_list)
                with open(json_log_filepath, "w") as f:
                    json.dump(payload, f, indent=2, default=str)

                log_file.write(
                    f"task={task_id} ep={episode_idx} success={done} "
                    f"rate={total_successes}/{total_episodes}\n"
                )
                log_file.flush()

        log_file.close()

    print(
        f"Expert eval done: {total_successes}/{total_episodes} "
        f"({100.0 * total_successes / max(total_episodes, 1):.1f}%)",
        flush=True,
    )
