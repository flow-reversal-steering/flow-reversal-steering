"""VLM + flow-reversal steering eval runner (modular upstream experiments)."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import tqdm
from libero.libero import benchmark
from PIL import Image

from steerable_rl.eval.base_runner import (
    _resolve_max_steps,
    _split_task_ids,
)
from steerable_rl.eval.run_paths import build_run_session_id, output_root as _output_root
from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy
from steerable_rl.eval.config import ExperimentConfig
from steerable_rl.image.debug_view import (
    DebugViewSink,
    make_vlm_steering_triptych,
    overlay_vlm_command_arrow,
)
from steerable_rl.image.policy_preprocess import preprocess_policy_images
from steerable_rl.serve.policy import load_policy
from steerable_rl.steer import frs
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.pipeline import SteeringPipeline
from steerable_rl.utils.image_tools import preprocess_imgs as preprocess_vlm_imgs
from steerable_rl.utils.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    quat2axisangle,
)
import steerable_rl.utils.vlm_utils as vlm_utils

logger = logging.getLogger(__name__)


def _effective_chunk_steps(cfg: ExperimentConfig, steer: VlmSteeringConfig) -> int:
    """Steps of each decoded chunk to execute in the env (default 10 for VLM steering)."""
    if steer.chunk_steps is not None:
        return steer.chunk_steps
    return cfg.chunk_steps


def run_vlm_eval(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    steer: VlmSteeringConfig,
    pkg_root: Path,
) -> None:
    """Run cross-split VLM steering experiments from ``UPSTREAM_README.md``."""
    if cfg.parallel_processes > 0:
        raise ValueError(
            "parallel_processes > 0 is only valid on the parent launcher process; it spawns workers with "
            "parallel_processes=0 and partitioned task_conf.*.task_ids. "
            "If you are a subprocess worker, parallel_processes should be 0 (set automatically)."
        )

    if steer.execute_steering_actions:
        logger.warning(
            "execute_steering_actions=True: expert chunks run in env; FRS noise reversal is skipped."
        )

    # Always prefer EGL for MuJoCo; OpenCV HighGUI uses DISPLAY/Xserv separately.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        os.environ.setdefault("EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"])
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"])
    if not cfg.headless:
        display = os.environ.get("DISPLAY", "")
        if not display:
            print(
                "[Warning] headless=false but DISPLAY is unset. "
                "For Xserv interactive view: export DISPLAY=:0",
                flush=True,
            )
        else:
            print(f"[VLM] interactive OpenCV view enabled (DISPLAY={display})", flush=True)

    chunk_steps = _effective_chunk_steps(cfg, steer)

    run_session_id = build_run_session_id(cfg)
    output_root = _output_root(cfg, pkg_root)
    rollout_dir = output_root / "rollouts" / run_session_id
    log_dir = output_root / "logs" / run_session_id
    rollout_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    model = load_policy(policy.model_family, policy.pretrained_checkpoint)
    action_horizon = frs.policy_action_horizon(model)

    print(
        "VLM steering run:\n"
        f"  rollouts -> {rollout_dir.resolve()}\n"
        f"  logs     -> {log_dir.resolve()}\n"
        f"  prompt_settings={steer.prompt_settings}\n"
        f"  steering_method={steer.steering_method} "
        f"execute_steering_actions={steer.execute_steering_actions}\n"
        f"  policy action_horizon={action_horizon} (FRS decode length)\n"
        f"  chunk_steps={chunk_steps} (env steps executed per replan)",
        flush=True,
    )

    harness_name = os.environ.get("FRS_HARNESS", "").strip() or None
    harness = None
    if harness_name:
        from steerable_rl.steer.harnesses.factory import make_harness

        harness = make_harness(harness_name, cfg=steer)
    pipeline = SteeringPipeline(steer, model, harness=harness)

    dump_prompts = bool(steer.dump_prompts)
    debug_dir: Path | None = None
    prompt_dump_dir: Path | None = None
    if cfg.debug or dump_prompts:
        debug_dir = output_root / "debug_vlm" / run_session_id
        debug_dir.mkdir(parents=True, exist_ok=True)
        if dump_prompts:
            prompt_dump_dir = debug_dir / "prompts"
            prompt_dump_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[VLM] backend={steer.backend} model={steer.resolved_model_id()} "
            f"dump_prompts={dump_prompts}",
            flush=True,
        )

    debug_sink = DebugViewSink(window_name="libero_vlm_steering_debug")
    if not cfg.headless and not debug_sink.setup():
        print("[Warning] Continuing without live OpenCV/Xserv window.", flush=True)

    total_episodes = 0
    total_successes = 0

    for benchmark_name, task_spec in cfg.task_conf.items():
        if benchmark_name not in benchmark_dict:
            raise KeyError(
                f"Benchmark {benchmark_name!r} not registered. "
                f"Available: {sorted(benchmark_dict.keys())}"
            )
        task_suite = benchmark_dict[benchmark_name]()
        split_task_ids = _split_task_ids(cfg, task_suite.n_tasks, task_spec)
        max_steps = _resolve_max_steps(cfg, benchmark_name)

        expt_foldername = f"{cfg.prefix}-{benchmark_name}-{policy.model_family}"
        expt_rollout_dir = rollout_dir / expt_foldername
        expt_vid_dir = expt_rollout_dir / "videos"
        expt_traj_dir = expt_rollout_dir / "traj"
        for d in (expt_rollout_dir, expt_vid_dir, expt_traj_dir):
            d.mkdir(parents=True, exist_ok=True)

        expt_log_dir = log_dir / expt_foldername
        expt_log_dir.mkdir(parents=True, exist_ok=True)
        split = cfg.split
        run_id = (
            f"{split}-{cfg.prefix}EVAL-{benchmark_name}-{policy.model_family}-"
            f"{run_session_id}-{cfg.seed}"
        )
        if cfg.parallel_worker_index is not None:
            run_id += f"-w{cfg.parallel_worker_index}"
        if cfg.run_id_note:
            run_id += f"--{cfg.run_id_note}"
        log_file = open(expt_log_dir / f"{run_id}.txt", "w")
        print(f"Task suite: {benchmark_name}, tasks: {split_task_ids}")

        for task_id in split_task_ids:
            task = task_suite.get_task(task_id)
            task_description = task.language
            initial_states = task_suite.get_task_init_states(task_id)
            task_episodes = 0
            task_successes = 0

            for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
                episode_rng = np.random.default_rng(seed=[task_id, episode_idx])
                task_description_key = f"{task_description}-{task_id}".replace(" ", "_")
                episode_key = f"{task_description_key}-epid_{episode_idx}-seed_{cfg.seed}"
                json_log_filepath = expt_rollout_dir / f"{episode_key}.json"

                if json_log_filepath.exists():
                    log_file.write(f"Skipping existing {json_log_filepath}\n")
                    log_file.flush()
                    continue

                env, task_description = get_libero_env(task, resolution=256)
                env.seed(cfg.seed + episode_idx)
                env.reset()
                if cfg.use_init_states:
                    obs = env.set_init_state(initial_states[episode_idx])

                camera_transform_matrix = vlm_utils.get_camera_transform_matrix(
                    env, res=256, camera_name="agentview"
                )

                chunk_idx = 0
                chunk_steps_dict: dict[int, int] = {}
                vlm_generations: dict = {}
                start_time = time.time()

                for _ in range(cfg.num_steps_wait):
                    obs, _, _, _ = env.step(get_libero_dummy_action(policy.model_family))

                vis_img_list: list[np.ndarray] = []
                policy_img_list: list[np.ndarray] = []
                policy_wrist_img_list: list[np.ndarray] = []
                states_list: list[np.ndarray] = []
                actions_list: list[np.ndarray] = []
                noises_list: list[np.ndarray] = []
                expert_actions_list: list[np.ndarray] = []
                t_list: list[int] = []
                full_states_list: list[np.ndarray] = []
                full_actions_list: list[list[float]] = []

                done = False
                last_student_img: np.ndarray | None = None
                last_student_wrist_img: np.ndarray | None = None
                last_vlm_rgb: np.ndarray | None = None
                last_vlm_output: dict | None = None
                last_vlm_prompt: str | None = None
                last_gripper_pixel: tuple[float, float] | None = None
                action_chunk: np.ndarray | None = None

                for t in range(max_steps):
                    img, wrist_img, vis_img = preprocess_vlm_imgs(
                        obs["agentview_image"],
                        obs["robot0_eye_in_hand_image"],
                        256,
                        False,
                    )
                    curr_state = np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    )

                    if chunk_idx == 0:
                        student_img, student_wrist_img, _ = preprocess_policy_images(
                            obs["agentview_image"],
                            obs["robot0_eye_in_hand_image"],
                            cfg.resize_size,
                            policy.flip_horizontally,
                        )
                        policy_obs = {
                            "observation/image": student_img,
                            "observation/wrist_image": student_wrist_img,
                            "observation/state": curr_state,
                            "prompt": str(task_description),
                        }

                        plan = pipeline.plan_replan(
                            policy_obs=policy_obs,
                            task_description=task_description,
                            vlm_rgb=img,
                            eef_pos=obs["robot0_eef_pos"],
                            camera_transform_matrix=camera_transform_matrix,
                            env=env,
                            rng=episode_rng,
                        )
                        action_chunk = plan.action_chunk
                        vlm_generations[t] = plan.vlm_output
                        last_student_img = student_img
                        last_student_wrist_img = student_wrist_img
                        last_vlm_rgb = np.array(plan.expert_image.convert("RGB"))
                        last_vlm_output = plan.vlm_output
                        last_vlm_prompt = plan.prompt
                        last_gripper_pixel = plan.gripper_pixel

                        if debug_dir is not None and (cfg.debug or dump_prompts):
                            debug_path = debug_dir / f"{episode_key}_t{t}.png"
                            plan.expert_image.save(debug_path)
                            arrow_rgb = overlay_vlm_command_arrow(
                                np.array(plan.expert_image.convert("RGB")),
                                plan.vlm_output,
                                origin_uv=plan.gripper_pixel,
                            )
                            Image.fromarray(arrow_rgb).save(
                                debug_dir / f"{episode_key}_t{t}_cmd.png"
                            )
                            if cfg.debug and t == 0 and not dump_prompts:
                                print("VLM prompt:", plan.prompt)
                                print("VLM output:", plan.vlm_output)
                        if dump_prompts:
                            print(
                                f"\n===== VLM prompt t={t} "
                                f"(backend={steer.backend} model={steer.resolved_model_id()}) =====\n"
                                f"{plan.prompt}\n"
                                f"===== VLM output t={t} =====\n"
                                f"{json.dumps(plan.vlm_output, indent=2)}\n",
                                flush=True,
                            )
                            if prompt_dump_dir is not None:
                                dump_stem = prompt_dump_dir / f"{episode_key}_t{t}"
                                dump_stem.with_suffix(".txt").write_text(
                                    f"backend={steer.backend}\n"
                                    f"model={steer.resolved_model_id()}\n"
                                    f"task={task_description}\n"
                                    f"t={t}\n\n"
                                    f"--- prompt ---\n{plan.prompt}\n\n"
                                    f"--- output ---\n"
                                    f"{json.dumps(plan.vlm_output, indent=2)}\n",
                                    encoding="utf-8",
                                )
                                dump_stem.with_suffix(".json").write_text(
                                    json.dumps(
                                        {
                                            "backend": steer.backend,
                                            "model": steer.resolved_model_id(),
                                            "task": task_description,
                                            "t": t,
                                            "prompt": plan.prompt,
                                            "output": plan.vlm_output,
                                        },
                                        indent=2,
                                    ),
                                    encoding="utf-8",
                                )

                        assert chunk_steps <= action_chunk.shape[0], (
                            f"chunk_steps {chunk_steps} > decoded chunk len "
                            f"{action_chunk.shape[0]} (policy action_horizon)"
                        )
                        chunk_steps_dict[t] = chunk_steps

                        t_list.append(t)
                        policy_img_list.append(student_img)
                        policy_wrist_img_list.append(student_wrist_img)
                        states_list.append(curr_state)
                        actions_list.append(action_chunk)
                        if steer.save_steering_traj:
                            noises_list.append(np.asarray(plan.noises).squeeze())
                            expert_actions_list.append(
                                np.asarray(plan.unnormalized_expert_action).squeeze()
                            )

                    action = action_chunk[chunk_idx]
                    if (
                        not cfg.headless
                        and last_student_img is not None
                        and last_student_wrist_img is not None
                        and last_vlm_rgb is not None
                        and last_vlm_output is not None
                    ):
                        step_lines = [
                            f"t={t}  chunk_step={chunk_idx}/{max(chunk_steps - 1, 0)}",
                            f"executing action={np.round(np.asarray(action), 3).tolist()}",
                            f"backend={steer.backend} model={steer.resolved_model_id()}",
                        ]
                        if last_vlm_prompt:
                            prompt_one_line = " ".join(last_vlm_prompt.split())
                            if len(prompt_one_line) > 160:
                                prompt_one_line = prompt_one_line[:157] + "..."
                            step_lines.append(f"prompt: {prompt_one_line}")
                        # Pause briefly on replan frames so Xserv viewers can read the footer.
                        wait_ms = 250 if dump_prompts and chunk_idx == 0 else 1
                        debug_sink.show(
                            make_vlm_steering_triptych(
                                last_student_img,
                                last_student_wrist_img,
                                last_vlm_rgb,
                                last_vlm_output,
                                task_name=task_description,
                                step_lines=step_lines,
                                gripper_pixel=last_gripper_pixel,
                            ),
                            wait_ms=wait_ms,
                        )

                    chunk_idx += 1
                    if chunk_idx >= chunk_steps:
                        chunk_idx = 0

                    vis_img_list.append(vis_img)
                    full_states_list.append(curr_state)
                    full_actions_list.append(np.asarray(action).tolist())

                    obs, _, done, _ = env.step(np.asarray(action).tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break

                task_episodes += 1
                total_episodes += 1

                vis_img_list.append(vis_img)
                vid_path = expt_vid_dir / f"{task_id}-{bool(done)}-{episode_key}.mp4"
                pil_images = [Image.fromarray(im) for im in vis_img_list]
                if pil_images:
                    w, h = pil_images[0].size
                    writer = cv2.VideoWriter(
                        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)
                    )
                    for pil_img in pil_images:
                        frame = np.array(pil_img)
                        if frame.dtype != np.uint8:
                            frame = np.clip(frame, 0, 255).astype(np.uint8)
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    writer.release()

                if steer.save_steering_traj and t_list:
                    traj_path = expt_traj_dir / f"{task_id}-{bool(done)}-{episode_key}.npy"
                    np.save(
                        traj_path,
                        {
                            "states": np.array(states_list),
                            "actions": np.array(actions_list),
                            "images": np.array(policy_img_list),
                            "wrist_images": np.array(policy_wrist_img_list),
                            "noises": np.array(noises_list),
                            "expert_actions": np.array(expert_actions_list),
                            "t": np.array(t_list),
                            "success": bool(done),
                            "full_states": np.array(full_states_list),
                            "full_actions": np.array(full_actions_list),
                        },
                    )
                    with open(
                        expt_traj_dir / f"{task_id}-{bool(done)}-{episode_key}.json", "w"
                    ) as f:
                        json.dump(vlm_generations, f)

                elapsed = round((time.time() - start_time) / (t + 1e-8), 3)
                report = (
                    f"Episode success={done} steps={t} ({elapsed}s/step) "
                    f"total={total_successes}/{total_episodes}"
                )
                print(report)
                log_file.write(report + "\n")
                log_file.flush()

                with open(json_log_filepath, "w") as f:
                    json.dump(
                        {
                            "task_language": task_description,
                            "success": bool(done),
                            "seed": cfg.seed,
                            "final_step": t,
                            "task_id": task_id,
                            "vid_path": str(vid_path),
                            "chunk_steps_dict": chunk_steps_dict,
                            "vlm_generation_metadata": {
                                "backend": steer.backend,
                                "model_preset": steer.model_preset,
                                "model": steer.resolved_model_id(),
                                "gemini_model": steer.gemini_model,
                                "openai_base_url": steer.openai_base_url,
                                "openai_model": steer.openai_model,
                                "image_annotations": steer.image_annotations,
                                "thinking_level": steer.thinking_level,
                                "prompt_settings": steer.prompt_settings,
                                "steering_action_strategy": steer.steering_action_strategy,
                                "execute_steering_actions": steer.execute_steering_actions,
                                "cardinal_magnitude": steer.cardinal_magnitude,
                                "dump_prompts": steer.dump_prompts,
                                "policy_action_horizon": action_horizon,
                                "chunk_steps": chunk_steps,
                            },
                        },
                        f,
                    )

            if task_episodes > 0:
                rate = task_successes / task_episodes
                print(f"Task {task_id} success rate: {rate:.1%}")
                log_file.write(f"Task {task_id} success rate: {rate:.1%}\n")

        log_file.close()

    debug_sink.close()

    if total_episodes > 0:
        print(
            f"Overall success rate: {total_successes}/{total_episodes} "
            f"({100 * total_successes / total_episodes:.1f}%)"
        )
