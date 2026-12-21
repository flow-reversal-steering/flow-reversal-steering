"""Base LIBERO policy evaluation runner."""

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

from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy
from steerable_rl.eval.config import ExperimentConfig, TaskSuiteConf
from steerable_rl.eval.run_paths import build_run_session_id, output_root as _output_root
from steerable_rl.image.debug_view import DebugViewSink, make_triptych
from steerable_rl.image.policy_preprocess import preprocess_policy_images
from steerable_rl.serve.policy import load_policy
from steerable_rl.utils.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    quat2axisangle,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_STEPS: dict[str, int] = {
    "libero_90": 400,
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90_fix_rotate": 400,
    "libero_90_base_rotate": 400,
}


def _resolve_max_steps(cfg: ExperimentConfig, benchmark_name: str) -> int:
    if cfg.max_steps is not None:
        return cfg.max_steps
    if benchmark_name not in DEFAULT_MAX_STEPS:
        raise NotImplementedError(f"No default max_steps for benchmark {benchmark_name!r}")
    return DEFAULT_MAX_STEPS[benchmark_name]


def _split_task_ids(
    cfg: ExperimentConfig,
    num_tasks: int,
    task_spec: TaskSuiteConf,
) -> list[int]:
    """Resolve which task IDs to run for this process.

    When ``parallel_worker_index`` is set, ``task_conf`` lists explicit IDs for that subprocess
    (already partitioned by the parent); do not apply split/stride slicing again.
    """
    if task_spec.task_ids is not None:
        ids = list(task_spec.task_ids)
    else:
        ids = list(range(num_tasks))

    if cfg.parallel_worker_index is not None:
        return ids

    split = (
        cfg.split
        if cfg.parallel_processes == 0
        else cfg.split * cfg.parallel_processes + cfg.parallel_id
    )
    stride = cfg.total_splits * (cfg.parallel_processes if cfg.parallel_processes != 0 else 1)
    return ids[split : len(ids) : stride]


def _actions_from_infer_response(actions: np.ndarray) -> np.ndarray:
    arr = np.asarray(actions)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def run_base_eval(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    pkg_root: Path,
    *,
    websocket_host: str | None = None,
    websocket_port: int | None = None,
) -> None:
    if cfg.headless:
        os.environ.setdefault("MUJOCO_GL", "egl")
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            os.environ.setdefault("EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"])
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", os.environ["CUDA_VISIBLE_DEVICES"])

    split = (
        cfg.split
        if cfg.parallel_processes == 0
        else cfg.split * cfg.parallel_processes + cfg.parallel_id
    )

    if (websocket_host is None) ^ (websocket_port is None):
        raise ValueError("websocket_host and websocket_port must both be set or both be None.")

    if cfg.parallel_processes > 0:
        raise ValueError(
            "parallel_processes > 0 is only valid on the parent launcher process; it spawns workers with "
            "parallel_processes=0 and partitioned task_conf.*.task_ids. "
            "If you are a subprocess worker, parallel_processes should be 0 (set automatically)."
        )

    run_session_id = build_run_session_id(cfg)
    output_root = _output_root(cfg, pkg_root)
    rollout_dir = output_root / "rollouts" / run_session_id
    log_dir = output_root / "logs" / run_session_id
    rollout_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Launcher run outputs for this invocation (unique per process start; rerun will not overwrite prior): "
        "rollouts=%s logs=%s session_id=%s",
        rollout_dir.resolve(),
        log_dir.resolve(),
        run_session_id,
    )
    print(
        "Run workspace: "
        f"session_id={run_session_id}\n"
        f"  rollouts -> {rollout_dir.resolve()}\n"
        f"  logs     -> {log_dir.resolve()}",
        flush=True,
    )

    benchmark_dict = benchmark.get_benchmark_dict()
    debug_sink = DebugViewSink()
    if not cfg.headless:
        if not debug_sink.setup():
            print("[Warning] Could not open debug window; continuing headless.")

    use_ws = websocket_host is not None and websocket_port is not None
    if use_ws:
        from openpi_client import websocket_client_policy as _ws_policy

        ws_client = _ws_policy.WebsocketClientPolicy(host=websocket_host, port=websocket_port)
        model = None
        print(
            f"Websocket policy client -> ws://{websocket_host}:{websocket_port} "
            f"(same observation shape / keys as examples/libero/main.py); "
            f"server config={policy.model_family} dir={policy.pretrained_checkpoint}",
            flush=True,
        )
    else:
        ws_client = None
        model = load_policy(policy.model_family, policy.pretrained_checkpoint)
        print(f"Loaded policy {policy.model_family} from {policy.pretrained_checkpoint}")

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
        run_id = f"{split}-{cfg.prefix}EVAL-{benchmark_name}-{policy.model_family}-{run_session_id}-{cfg.seed}"
        if cfg.parallel_worker_index is not None:
            run_id += f"-w{cfg.parallel_worker_index}"
        if cfg.run_id_note:
            run_id += f"--{cfg.run_id_note}"
        log_file = open(expt_log_dir / f"{run_id}.txt", "w")
        print(f"Task suite: {benchmark_name}, tasks: {split_task_ids}")

        expected_total = cfg.num_trials_per_task * len(split_task_ids)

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
                # Reseed per episode to match cloud examples/libero/main_parallel*.py.
                # LIBERO comment in libero_utils.get_libero_env warns that the env seed
                # affects object physics even when using a fixed initial state, so this
                # also runs when ``use_init_states`` is True (cloud behaviour).
                env.seed(cfg.seed + episode_idx)
                env.reset()
                if cfg.use_init_states:
                    obs = env.set_init_state(initial_states[episode_idx])

                chunk_idx = 0
                chunk_steps = cfg.chunk_steps
                action_chunk = np.zeros((cfg.chunk_steps, 7))
                start_time = time.time()
                img_lists: list[np.ndarray] = []
                states_list: list[np.ndarray] = []
                actions_list: list[list[float]] = []
                chunk_steps_dict: dict[int, int] = {}
                vlm_generations: dict = {}
                student_img: np.ndarray | None = None
                student_wrist_img: np.ndarray | None = None

                for _ in range(cfg.num_steps_wait):
                    obs, _, _, _ = env.step(get_libero_dummy_action(policy.model_family))

                for t in range(max_steps):
                    img, wrist_img, vis_img = preprocess_policy_images(
                        obs["agentview_image"],
                        obs["robot0_eye_in_hand_image"],
                        cfg.resize_size,
                        flip_horizontally=policy.flip_horizontally,
                    )
                    observation = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                        "prompt": str(task_description),
                    }

                    if chunk_idx == 0:
                        student_img, student_wrist_img, _ = preprocess_policy_images(
                            obs["agentview_image"],
                            obs["robot0_eye_in_hand_image"],
                            cfg.resize_size,
                            flip_horizontally=policy.flip_horizontally,
                        )
                        state_vec = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        )

                        # Unbatched obs: dcc2 Policy.infer runs input_transform then adds batch.
                        policy_obs = {
                            "observation/image": student_img,
                            "observation/wrist_image": student_wrist_img,
                            "observation/state": state_vec,
                            "prompt": str(task_description),
                        }

                        if use_ws:
                            action_chunk = _actions_from_infer_response(
                                ws_client.infer(policy_obs)["actions"]
                            )
                        else:
                            assert model is not None
                            action_chunk = _actions_from_infer_response(
                                model.infer(policy_obs)["actions"]
                            )

                        if isinstance(cfg.delay_steps, int):
                            delay_steps = cfg.delay_steps
                        elif isinstance(cfg.delay_steps, list):
                            delay_steps = int(episode_rng.choice(cfg.delay_steps))
                        else:
                            delay_steps = 0
                        action_chunk = action_chunk[delay_steps:]
                        chunk_steps = cfg.chunk_steps
                        assert chunk_steps <= len(action_chunk), (
                            f"chunk_steps {chunk_steps} > action chunk len {len(action_chunk)}"
                        )
                        chunk_steps_dict[t] = chunk_steps
                        chunk_idx = 0
                        img_lists.append(vis_img)
                    elif cfg.save_all_images:
                        img_lists.append(vis_img)

                    if not cfg.headless and student_img is not None and student_wrist_img is not None:
                        triptych = make_triptych(
                            student_img,
                            student_wrist_img,
                            img,
                            task_name=task_description,
                        )
                        debug_sink.show(triptych)

                    action = action_chunk[chunk_idx]
                    chunk_idx += 1
                    if chunk_idx >= chunk_steps:
                        chunk_idx = 0

                    states_list.append(observation["observation/state"])
                    actions_list.append(action.tolist())
                    obs, _, done, _ = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break

                task_episodes += 1
                total_episodes += 1
                img_lists.append(vis_img)

                vid_path = expt_vid_dir / f"{task_id}-{bool(done)}-{episode_key}.mp4"
                pil_images = [Image.fromarray(im) for im in img_lists]
                if pil_images:
                    width, height = pil_images[0].size
                    writer = cv2.VideoWriter(
                        str(vid_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        30,
                        (width, height),
                    )
                    for pil_img in pil_images:
                        frame = np.array(pil_img)
                        if frame.dtype != np.uint8:
                            frame = np.clip(frame, 0, 255).astype(np.uint8)
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    writer.release()

                traj_path = expt_traj_dir / f"{task_id}-{bool(done)}-{episode_key}.npy"
                np.save(
                    traj_path,
                    {"states": np.array(states_list), "actions": np.array(actions_list)},
                )
                with open(
                    expt_traj_dir / f"{task_id}-{bool(done)}-{episode_key}.json", "w"
                ) as f:
                    json.dump(vlm_generations, f)

                elapsed = round((time.time() - start_time) / (t + 1e-8), 3)
                report = f"Episode {total_episodes}/{expected_total}: success={done}, steps={t}, {elapsed}s/step"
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
                            "traj_path": str(traj_path),
                            "chunk_steps_dict": chunk_steps_dict,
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
