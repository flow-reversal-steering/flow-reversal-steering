"""Phase 1: collect VLM+FRS steering rollouts for DSRL cold-start."""

from __future__ import annotations

import logging
import pickle
import shutil
from pathlib import Path

import numpy as np
import tqdm
from libero.libero import benchmark

from steerable_rl.dsrl.config import DsrlTrainingConfig
from steerable_rl.dsrl.replay import (
    finalize_trajectory,
    noise_to_sac_action,
    obs_to_dsrl_dict,
)
from steerable_rl.eval.base_runner import _resolve_max_steps
from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy
from steerable_rl.eval.config import ExperimentConfig
from steerable_rl.image.policy_preprocess import preprocess_policy_images
from steerable_rl.serve.policy import load_policy
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.pipeline import SteeringPipeline
from steerable_rl.utils.image_tools import preprocess_imgs as preprocess_vlm_imgs
from steerable_rl.utils.libero_utils import get_libero_dummy_action, get_libero_env, quat2axisangle
import steerable_rl.utils.vlm_utils as vlm_utils

logger = logging.getLogger(__name__)

# Matches libero_90_vlm_lift.yaml dsrl.exp_dir (cold-start copy after FRS).
DEFAULT_VLM_LIFT_EXP_DIR = "logs_dsrl_libero90_vlm_lift"


def resolve_frs_coldstart_buffer_path(
    benchmark_name: str,
    task_id: int,
    *,
    repo_root: Path | str,
    output_dir: str = "outputs",
    vlm_lift_exp_dir: str = DEFAULT_VLM_LIFT_EXP_DIR,
) -> Path | None:
    """Return an existing FRS cold-start pickle from libero_90_vlm_lift save locations.

    Search order (same layout as run_frs_steering_coldstart):
    1. {repo_root}/{output_dir}/dsrl_frs_coldstart/{benchmark}_t{task_id}/coldstart_trajectories.pkl
    2. {pkg_root}/{output_dir}/dsrl_frs_coldstart/{benchmark}_t{task_id}/coldstart_trajectories.pkl
    3. {repo_root}/{vlm_lift_exp_dir}/frs_coldstart/{benchmark}_t{task_id}/coldstart_trajectories.pkl
    """
    root = Path(repo_root)
    pkg_root = root / "libero_evals_openpi"
    stem = f"{benchmark_name}_t{task_id}"
    filename = "coldstart_trajectories.pkl"
    candidates = [
        root / output_dir / "dsrl_frs_coldstart" / stem / filename,
        pkg_root / output_dir / "dsrl_frs_coldstart" / stem / filename,
        root / vlm_lift_exp_dir / "frs_coldstart" / stem / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def _release_frs_gpu_resources() -> None:
    """Run GC + JAX cache clear after caller drops Pi0 / env references."""
    import gc

    gc.collect()
    try:
        import jax

        jax.clear_caches()
    except Exception:
        pass
    print("[FRS cold-start] Released Pi0 and JAX caches before DSRL RL phase.", flush=True)


def coldstart_collection_done(
    n_trials: int,
    n_success: int,
    *,
    min_trials: int,
    max_trials: int,
) -> bool:
    """Stop after ``min_trials`` if any success; else continue until first success (max ``max_trials``)."""
    if n_trials >= max_trials:
        return True
    if n_trials < min_trials:
        return False
    return n_success >= 1


def _effective_chunk_steps(cfg: ExperimentConfig, steer: VlmSteeringConfig, dsrl: DsrlTrainingConfig) -> int:
    if steer.chunk_steps is not None:
        return steer.chunk_steps
    if dsrl.query_freq > 0:
        return dsrl.query_freq
    return cfg.chunk_steps


def collect_frs_trajectory(
    *,
    env,
    task_description: str,
    pipeline: SteeringPipeline,
    policy,
    cfg: ExperimentConfig,
    steer: VlmSteeringConfig,
    dsrl: DsrlTrainingConfig,
    chunk_steps: int,
    max_steps: int,
    camera_transform_matrix: np.ndarray,
    episode_rng: np.random.Generator,
    num_steps_wait: int,
) -> dict:
    """One LIBERO episode with FRS replanning every ``chunk_steps`` env steps."""
    query_freq = max(1, dsrl.query_freq)
    if chunk_steps != query_freq:
        logger.warning(
            "chunk_steps=%s != dsrl.query_freq=%s; using query_freq for buffer alignment",
            chunk_steps,
            query_freq,
        )
        chunk_steps = query_freq

    obs_list: list[dict] = []
    action_list: list[np.ndarray] = []
    robot_chunks: list[np.ndarray] = []
    robot_chunk: list[np.ndarray] = []

    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(get_libero_dummy_action(policy.model_family))

    chunk_idx = 0
    action_chunk: np.ndarray | None = None
    reward = 0.0
    done = False

    for t in range(max_steps):
        if chunk_idx == 0:
            student_img, student_wrist_img, _ = preprocess_policy_images(
                obs["agentview_image"],
                obs["robot0_eye_in_hand_image"],
                cfg.resize_size,
                policy.flip_horizontally,
            )
            curr_state = np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            )
            policy_obs = {
                "observation/image": student_img,
                "observation/wrist_image": student_wrist_img,
                "observation/state": curr_state,
                "prompt": str(task_description),
            }
            vlm_rgb, _, _ = preprocess_vlm_imgs(
                obs["agentview_image"],
                obs["robot0_eye_in_hand_image"],
                256,
                False,
            )
            plan = pipeline.plan_replan(
                policy_obs=policy_obs,
                task_description=task_description,
                vlm_rgb=vlm_rgb,
                eef_pos=obs["robot0_eef_pos"],
                camera_transform_matrix=camera_transform_matrix,
                env=env,
                rng=episode_rng,
            )
            action_chunk = plan.action_chunk
            obs_list.append(
                obs_to_dsrl_dict(
                    obs,
                    resize_image=dsrl.resize_image,
                    add_states=True,
                )
            )
            action_list.append(noise_to_sac_action(plan.noises))
            if robot_chunk:
                robot_chunks.append(np.asarray(robot_chunk, dtype=np.float32))
            robot_chunk = []

        assert action_chunk is not None
        action_t = action_chunk[chunk_idx]
        robot_chunk.append(np.asarray(action_t, dtype=np.float32).reshape(-1)[:7])
        chunk_idx += 1
        if chunk_idx >= chunk_steps:
            chunk_idx = 0

        obs, reward, done, _ = env.step(np.asarray(action_t).tolist())
        if done:
            break

    obs_list.append(
        obs_to_dsrl_dict(
            obs,
            resize_image=dsrl.resize_image,
            add_states=True,
        )
    )
    is_success = float(reward) >= 1.0 - 1e-6
    if robot_chunk:
        robot_chunks.append(np.asarray(robot_chunk, dtype=np.float32))
    traj = finalize_trajectory(
        obs_list=obs_list,
        action_list=action_list,
        is_success=is_success,
        env_steps=t + 1,
    )
    traj["robot_action_chunks"] = robot_chunks
    return traj


def run_frs_steering_coldstart(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    steer: VlmSteeringConfig,
    dsrl: DsrlTrainingConfig,
    pkg_root: Path,
) -> tuple[list[dict], Path]:
    """Collect FRS-steered trials (min 10, max 20); return trajectories and pickle path."""
    if not cfg.task_conf or len(cfg.task_conf) != 1:
        raise ValueError("dsrl_vlm requires exactly one benchmark in task_conf")
    benchmark_name = next(iter(cfg.task_conf))
    spec = cfg.task_conf[benchmark_name]
    if spec.task_ids is None or len(spec.task_ids) != 1:
        raise ValueError("dsrl_vlm requires exactly one task_id")
    task_id = int(spec.task_ids[0])

    benchmark_dict = benchmark.get_benchmark_dict()
    if benchmark_name not in benchmark_dict:
        raise KeyError(f"Unknown benchmark {benchmark_name!r}")
    task_suite = benchmark_dict[benchmark_name]()
    task = task_suite.get_task(task_id)
    task_description = task.language
    initial_states = task_suite.get_task_init_states(task_id)
    max_steps = _resolve_max_steps(cfg, benchmark_name)
    chunk_steps = _effective_chunk_steps(cfg, steer, dsrl)

    model = load_policy(policy.model_family, policy.pretrained_checkpoint)
    pipeline = SteeringPipeline(steer, model)

    # Deterministic path so cold-start buffers are easy to find and reuse for RL-only reruns.
    out_dir = Path(cfg.output_dir) / "dsrl_frs_coldstart" / f"{benchmark_name}_t{task_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer_path = out_dir / "coldstart_trajectories.pkl"

    env, _ = get_libero_env(task, resolution=256)
    env.seed(cfg.seed)
    camera_transform_matrix = vlm_utils.get_camera_transform_matrix(env, res=256, camera_name="agentview")

    trajectories: list[dict] = []
    n_success = 0
    n_traj = 0
    min_trials = dsrl.steering_min_trials
    max_trials = dsrl.steering_max_trials
    pbar = tqdm.tqdm(total=max_trials, desc="FRS cold-start trials")

    print(
        "FRS steering cold-start (libero_evals_openpi):\n"
        f"  task              -> {benchmark_name} id={task_id}\n"
        f"  policy            -> {policy.model_family}\n"
        f"  prompt_settings   -> {steer.prompt_settings}\n"
        f"  query_freq        -> {dsrl.query_freq}\n"
        f"  trials            -> min {min_trials}, max {max_trials} "
        f"(stop after {min_trials} if any success, else until first success)\n"
        f"  buffer pickle     -> {buffer_path.resolve()}",
        flush=True,
    )

    while not coldstart_collection_done(
        n_traj, n_success, min_trials=min_trials, max_trials=max_trials
    ):

        episode_idx = n_traj
        episode_rng = np.random.default_rng(seed=[cfg.seed, task_id, episode_idx])
        if cfg.use_init_states:
            env.reset()
            env.set_init_state(initial_states[episode_idx % len(initial_states)])
        else:
            env.reset()

        traj = collect_frs_trajectory(
            env=env,
            task_description=task_description,
            pipeline=pipeline,
            policy=policy,
            cfg=cfg,
            steer=steer,
            dsrl=dsrl,
            chunk_steps=chunk_steps,
            max_steps=max_steps,
            camera_transform_matrix=camera_transform_matrix,
            episode_rng=episode_rng,
            num_steps_wait=cfg.num_steps_wait,
        )
        trajectories.append(traj)
        n_traj += 1
        if traj["is_success"]:
            n_success += 1
        pbar.update(1)
        print(
            f"[FRS cold-start] trial {n_traj}/{max_trials}: success={traj['is_success']} "
            f"env_steps={traj['env_steps']} (successes so far: {n_success})"
        )

    pbar.close()
    if n_success == 0:
        logger.warning(
            "FRS cold-start finished with 0 successes in %s trials; RL buffer may be weak.",
            n_traj,
        )
    with open(buffer_path, "wb") as f:
        pickle.dump(
            {
                "trajectories": trajectories,
                "benchmark_name": benchmark_name,
                "task_id": task_id,
                "n_success": n_success,
                "n_traj": n_traj,
            },
            f,
        )
    print(f"Saved {len(trajectories)} trajectories to {buffer_path}")
    if dsrl.exp_dir:
        reuse_dir = Path(dsrl.exp_dir) / "frs_coldstart" / f"{benchmark_name}_t{task_id}"
        reuse_dir.mkdir(parents=True, exist_ok=True)
        reuse_path = reuse_dir / "coldstart_trajectories.pkl"
        shutil.copy2(buffer_path, reuse_path)
        print(f"Copied cold-start buffer for reuse -> {reuse_path.resolve()}")
    try:
        env.close()
    except Exception:
        pass
    del model, pipeline, env
    _release_frs_gpu_resources()
    return trajectories, buffer_path
