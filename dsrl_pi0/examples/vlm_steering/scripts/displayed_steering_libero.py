#!/usr/bin/env python3
"""
Displayed (non-interactive) LIBERO harness for VLM steering + post-policy rollout.

This module is now a library: call :func:`run` with a Hydra-composed ``DictConfig`` (typically via
``vlm_steering/run.py`` or :func:`vlm_steering._common.compose_vlm_steering_cfg`). Defaults live
under ``vlm_steering/conf/`` (group YAMLs for ``script``, ``client``, ``prompt``, ``noise``, ...).

Legacy: ``examples/displayed_vlm_steering_libero.py``.
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import numpy as np
from omegaconf import DictConfig

_here = pathlib.Path(__file__).resolve()
_DSR_PI0 = _here.parents[3]
_REPO_ROOT = _DSR_PI0.parent
for _p in (_REPO_ROOT, _DSR_PI0):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from examples.vlm_steering.libero_obs import obs_to_pi_zero_input, obs_to_qpos
from examples.vlm_steering.core import steering_direction_to_pi0_initial_noise
from examples.vlm_steering.noise_steering import (
    infer_pi0_coordinate_optimize_noise,
    infer_pi0_steering_via_inverted_noise,
)
from examples.vlm_steering._common import (
    args_from_cfg,
    obs_to_vlm_input,
    print_final_merged_run_config_yaml,
    rgb_after_vlm_jpeg_pipeline,
)
from examples.vlm_steering.vlm_client import (
    VLM_RESPONSE_TYPE_PLANAR_DIRECTION_PACKAGED,
    VLM_RESPONSE_TYPE_TWO_AXIS_PACKAGED,
    libero_steering_parse_base_kwargs,
    make_vlm_response_envelope,
    parse_vlm_steering_envelope,
    sample_libero_base_action,
)
from examples.vlm_steering.vlm_client.gemini_direction_query import query_direction_steering_gemini
from examples.vlm_steering.vlm_client.openai_direction_query import (
    query_direction_steering_openai,
    query_two_axis_steering_openai,
)
from examples.vlm_steering.vlm_client.reply_parse import extract_reasoning_and_direction_dict
from examples.vlm_steering.libero_env_wrapper import LiberoEnvWrapper

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _unguided_policy_action_chunk(
    checkpoint_policy: object,
    obs: Any,
    variant: Any,
    action_dim: int,
) -> np.ndarray:
    """Full Pi0 action chunk from plain ``infer`` (no VLM noise), truncated to ``action_dim``."""
    obs_pi = obs_to_pi_zero_input(obs, variant)
    out = checkpoint_policy.infer(obs_pi)
    executed = np.asarray(out["actions"])
    if executed.ndim == 3:
        executed = executed[0]
    if executed.ndim != 2 or executed.shape[1] < action_dim:
        raise ValueError(f"Unexpected checkpoint action shape: {executed.shape}")
    return np.asarray(executed[:, :action_dim], dtype=np.float32).copy()


def _vlm_base_env_action_no_vlm_guidance(
    checkpoint_policy: object | None,
    obs: Any,
    variant: Any,
    action_dim: int,
) -> np.ndarray:
    """When the VLM gives no steering direction, use unguided Pi0 if loaded; else a zero hold (open-grip) action."""
    if checkpoint_policy is not None:
        return _unguided_policy_action_chunk(checkpoint_policy, obs, variant, action_dim)[0]
    return sample_libero_base_action(action_dim, None, position_scale=0.0)


def _take_chunk_prefix(actions: np.ndarray, action_dim: int, num_steps: int) -> list[np.ndarray]:
    """Convert policy output to a queue of up to ``num_steps`` env actions."""
    arr = np.asarray(actions)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < action_dim:
        raise ValueError(f"Unexpected checkpoint action shape: {arr.shape}")
    n = max(1, min(int(num_steps), int(arr.shape[0])))
    return [np.asarray(arr[i, :action_dim], dtype=np.float32).copy() for i in range(n)]


def _vlm_base_env_action_chunk_no_vlm_guidance(
    checkpoint_policy: object | None,
    obs: Any,
    variant: Any,
    action_dim: int,
    chunk_len: int,
) -> list[np.ndarray]:
    """VLM-phase queue when no valid steering: unguided Pi0 chunk prefix if available, else repeated zero-hold."""
    if checkpoint_policy is not None:
        unguided_actions = _unguided_policy_action_chunk(checkpoint_policy, obs, variant, action_dim)
        return _take_chunk_prefix(unguided_actions, action_dim, chunk_len)
    base = sample_libero_base_action(action_dim, None, position_scale=0.0)
    return [np.asarray(base, dtype=np.float32).copy() for _ in range(max(1, int(chunk_len)))]


def _packaged_response_type_for_steering_prompt(steering_prompt: str) -> str:
    sp = str(steering_prompt).lower()
    if sp == "two_axis":
        return VLM_RESPONSE_TYPE_TWO_AXIS_PACKAGED
    # verb_coords* prompts use the same raw-text → ``direction_text_to_unit_vector`` path as planar.
    return VLM_RESPONSE_TYPE_PLANAR_DIRECTION_PACKAGED


def _pi0_action_horizon(checkpoint_config: str) -> int:
    return 10 if "pi05" in str(checkpoint_config).lower() else 50


def _vlm_action_chunk_for_noise_mode(
    *,
    args: SimpleNamespace,
    parsed: Any,
    direction: Any,
    checkpoint_policy: Any | None,
    obs: Any,
    variant: Any,
    rng: np.random.Generator,
    run_idx: int,
    global_step: int,
    chunk_len: int | None = None,
) -> list[np.ndarray]:
    """Queue of env actions for the VLM phase, after optional Pi0 noise steering.

    ``chunk_len`` defaults to ``args.checkpoint_query_freq`` (displayed harness); manual steering
    passes ``script.steps_per_accept`` so the env queue matches one accept window.
    """
    noise_mode = str(args.vlm_noise_steering).lower()
    cl_src = int(args.checkpoint_query_freq) if chunk_len is None else int(chunk_len)
    chunk_len = max(1, cl_src)
    if noise_mode == "direct":
        if parsed.use_base_only:
            base = _vlm_base_env_action_no_vlm_guidance(checkpoint_policy, obs, variant, int(args.action_dim))
        else:
            base = np.asarray(parsed.final_action, dtype=np.float32).copy()
        return [base.copy() for _ in range(chunk_len)]
    if checkpoint_policy is None:
        raise RuntimeError("Pi0 checkpoint policy required for vlm_noise_steering=%r" % noise_mode)
    if parsed.use_base_only or direction is None:
        return _vlm_base_env_action_chunk_no_vlm_guidance(
            checkpoint_policy,
            obs,
            variant,
            int(args.action_dim),
            chunk_len,
        )
    obs_pi = obs_to_pi_zero_input(obs, variant)
    horizon = _pi0_action_horizon(args.checkpoint_config)
    coord_rng = np.random.default_rng(int(args.seed) + run_idx * 1_000_003 + global_step)
    dvec = np.asarray(direction, dtype=np.float32).reshape(3)
    if noise_mode == "noise_direct":
        noise_np = steering_direction_to_pi0_initial_noise(
            dvec,
            horizon=horizon,
            noise_dim=int(args.noise_dim),
            scale=float(args.vlm_noise_direction_scale),
        )
        out = checkpoint_policy.infer(obs_pi, noise=noise_np)
        actions = np.asarray(out["actions"])
    elif noise_mode == "coord_opt":
        eef = np.asarray(obs_to_qpos(obs, variant)[:3], dtype=np.float32)
        actions = infer_pi0_coordinate_optimize_noise(
            checkpoint_policy,
            obs_pi,
            dvec,
            eef,
            horizon=horizon,
            fd_delta=float(args.vlm_coord_opt_fd_delta),
            max_iters=int(args.vlm_coord_opt_max_iters),
            pre_final_noise_std=float(args.vlm_coord_opt_k),
            noise_sample_rng=coord_rng,
            score_num_steps=int(args.vlm_coord_opt_score_num_steps),
            action_representation=str(args.action_representation),
            return_noise=False,
        )
        actions = np.asarray(actions)
    elif noise_mode == "noise_inversion":
        actions = infer_pi0_steering_via_inverted_noise(
            checkpoint_policy,
            obs_pi,
            dvec,
            horizon=horizon,
            per_step_action_scale=float(args.vlm_inversion_action_scale),
            invert_num_steps=int(args.vlm_inversion_num_steps),
        )
        actions = np.asarray(actions)
    else:
        raise ValueError(f"Unknown vlm_noise_steering: {noise_mode!r}")
    return _take_chunk_prefix(actions, int(args.action_dim), chunk_len)


def _scalar_reward(reward: Any) -> float:
    return float(np.asarray(reward, dtype=np.float64).reshape(-1)[0])


def _default_display_results_path(results_dir: pathlib.Path, vlm_steps: int, steering_style: str, mode: str) -> pathlib.Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_style = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(steering_style + mode))
    return results_dir / f"display_{int(vlm_steps)}_{safe_style}_{ts}.json"


def _write_display_results_json(
    path: pathlib.Path,
    *,
    args: SimpleNamespace,
    task_name: str,
    task_language: str,
    trajectory_records: list[dict[str, Any]],
) -> None:
    n = len(trajectory_records)
    n_ok = sum(1 for t in trajectory_records if t.get("success"))
    report: dict[str, Any] = {
        "schema": "displayed_steering_libero_results_v4",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": args.benchmark,
        "task_id": int(args.task_id),
        "task_name": task_name,
        "task_language": task_language,
        "vlm_steps": int(args.vlm_steps),
        "steering_style": str(args.steering_prompt),
        "vlm_noise_steering": str(args.vlm_noise_steering),
        "vlm_backend": str(args.vlm_backend),
        "num_runs": int(args.num_runs),
        "min_episodes": int(getattr(args, "min_episodes", 1) or 1),
        "max_steps": int(args.max_steps),
        "post_policy": str(args.post_policy),
        "vlm_only": bool(args.vlm_only),
        "num_success": int(n_ok),
        "success_rate": float(n_ok / n) if n else 0.0,
        "success_percent": float(100.0 * n_ok / n) if n else 0.0,
        "rollouts_executed": int(n),
        "early_stopped_on_success": bool(
            n > 0
            and n < int(args.num_runs)
            and bool(trajectory_records[-1].get("success"))
        ),
        "trajectories": trajectory_records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[results] wrote {path.resolve()} ({n_ok}/{n} success = {report['success_percent']:.1f}%)")


def _rgb_hwc_to_bgr_preview_overlay(
    rgb_uint8: np.ndarray,
    lines: list[str],
    *,
    cv2_mod: object,
) -> np.ndarray:
    """BGR uint8 for ``cv2.imshow`` with short status lines (policy phase visibility)."""
    bgr = np.ascontiguousarray(np.asarray(rgb_uint8, dtype=np.uint8)[:, :, ::-1])
    y = 20
    for line in lines:
        cv2_mod.putText(
            bgr,
            line[:120],
            (6, y),
            cv2_mod.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2_mod.LINE_AA,
        )
        cv2_mod.putText(
            bgr,
            line[:120],
            (6, y),
            cv2_mod.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2_mod.LINE_AA,
        )
        y += 18
    return bgr


def _rgb_preview_overlay(rgb_uint8: np.ndarray, lines: list[str]) -> np.ndarray:
    """RGB uint8 H×W×3 with the same status overlay as the OpenCV preview (no display required)."""
    try:
        import cv2  # type: ignore

        bgr = _rgb_hwc_to_bgr_preview_overlay(rgb_uint8, lines, cv2_mod=cv2)
        return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
    except Exception:
        return np.ascontiguousarray(np.asarray(rgb_uint8, dtype=np.uint8).copy())


def _save_headless_env_gif(
    frames_rgb: list[np.ndarray],
    duration_ms: list[int],
    dest: pathlib.Path,
) -> None:
    """One GIF frame per env step; ``duration_ms[i]`` is the display time for ``frames_rgb[i]`` (Pillow units, ms)."""
    if not frames_rgb or len(duration_ms) != len(frames_rgb):
        return
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    durs = [max(20, int(x)) for x in duration_ms]
    ims = [
        Image.fromarray(np.ascontiguousarray(np.asarray(fr, dtype=np.uint8)))
        for fr in frames_rgb
    ]
    ims[0].save(
        dest,
        save_all=True,
        append_images=ims[1:],
        duration=durs,
        loop=0,
    )
    slow_n = sum(1 for d in durs if d >= 500)
    print(
        f"[headless] wrote env-step GIF ({len(frames_rgb)} frames, {slow_n} long/steering): {dest.resolve()}"
    )


def _setup_preview_sink(
    *,
    preview_png_override: pathlib.Path | None,
) -> tuple[object | None, bool, pathlib.Path]:
    """Prefer OpenCV X11 window; fallback to writing PNG frames."""
    default_preview = pathlib.Path(tempfile.gettempdir()) / "openpi_displayed_vlm_preview.png"
    preview_path = preview_png_override if preview_png_override is not None else default_preview
    if preview_png_override is not None:
        return None, False, preview_path

    try:
        import cv2  # type: ignore

        return cv2, True, preview_path
    except Exception:
        return None, False, preview_path


def _parse_fixed_action_csv(csv: str, action_dim: int) -> np.ndarray:
    vals = [x.strip() for x in csv.split(",") if x.strip()]
    if len(vals) != action_dim:
        raise ValueError(
            f"--fixed_action_csv must have exactly {action_dim} values; got {len(vals)}."
        )
    out = np.asarray([float(x) for x in vals], dtype=np.float32)
    return out


def _save_eef_vlm_plots(
    trajectories: list[np.ndarray],
    arrow_origins_per_run: list[np.ndarray],
    arrow_dirs_per_run: list[np.ndarray],
    out_path: pathlib.Path,
    *,
    arrow_scale: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if out_path.suffix.lower() not in (".png", ".pdf", ".svg"):
        out_dir = out_path
        out_dir.mkdir(parents=True, exist_ok=True)
        path_3d = out_dir / "eef_vlm_3d.png"
        path_axes = out_dir / "eef_vlm_axes.png"
    else:
        parent = out_path.parent
        stem = out_path.stem
        path_3d = parent / f"{stem}_3d.png"
        path_axes = parent / f"{stem}_axes.png"

    cmap = plt.cm.tab10
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for i, traj in enumerate(trajectories):
        c = cmap(i % 10)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=c, alpha=0.42, lw=0.85)
    if arrow_origins_per_run and arrow_dirs_per_run and len(arrow_origins_per_run) == len(arrow_dirs_per_run):
        O = np.concatenate(arrow_origins_per_run, axis=0)
        D = np.concatenate(arrow_dirs_per_run, axis=0)
        ax.quiver(
            O[:, 0],
            O[:, 1],
            O[:, 2],
            D[:, 0] * arrow_scale,
            D[:, 1] * arrow_scale,
            D[:, 2] * arrow_scale,
            color="0.78",
            alpha=0.68,
            arrow_length_ratio=0.22,
            linewidth=0.7,
        )
    ax.set_xlabel("EEF X")
    ax.set_ylabel("EEF Y")
    ax.set_zlabel("EEF Z")
    ax.set_title("EEF XYZ — colored trajectories · light gray = VLM steering at decision steps")
    fig.savefig(path_3d, dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axis_names = ["X", "Y", "Z"]
    for i, traj in enumerate(trajectories):
        c = cmap(i % 10)
        T = traj.shape[0]
        t = np.arange(T)
        for dim, axx in enumerate(axes):
            axx.plot(t, traj[:, dim], color=c, alpha=0.35, lw=0.65)
    for dim, (axx, name) in enumerate(zip(axes, axis_names)):
        axx.set_ylabel(name)
        axx.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Env step")
    axes[0].set_title("Per-axis EEF position (all runs)")
    fig.savefig(path_axes, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved EEF plots:\n  {path_3d}\n  {path_axes}")


def _post_policy_action(
    *,
    policy: str,
    action_dim: int,
    rng: np.random.Generator,
    random_scale: float,
    fixed_action: np.ndarray | None,
    last_vlm_action: np.ndarray | None,
    checkpoint_policy: object | None,
    checkpoint_action_queue: list[np.ndarray] | None,
    post_policy_steps_per_infer: int,
    obs: dict | None,
    variant: SimpleNamespace,
) -> np.ndarray:
    if policy == "dummy":
        return np.asarray(LIBERO_DUMMY_ACTION[:action_dim], dtype=np.float32)
    if policy == "zero":
        a = np.zeros(action_dim, dtype=np.float32)
        if action_dim >= 7:
            a[6] = -1.0
        return a
    if policy == "random":
        a = np.zeros(action_dim, dtype=np.float32)
        a[:3] = rng.uniform(low=-random_scale, high=random_scale, size=3).astype(np.float32)
        if action_dim >= 7:
            a[6] = -1.0
        return a
    if policy == "fixed":
        if fixed_action is None:
            raise ValueError("fixed policy requires --fixed_action_csv.")
        return fixed_action.astype(np.float32, copy=True)
    if policy == "repeat_last_vlm":
        if last_vlm_action is None:
            a = np.zeros(action_dim, dtype=np.float32)
            if action_dim >= 7:
                a[6] = -1.0
            return a
        return last_vlm_action.astype(np.float32, copy=True)
    if policy == "checkpoint":
        if checkpoint_policy is None or checkpoint_action_queue is None or obs is None:
            raise ValueError("checkpoint policy requested but not initialized.")
        if not checkpoint_action_queue:
            t_preproc0 = time.perf_counter()
            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            t_preproc1 = time.perf_counter()
            t_infer0 = time.perf_counter()
            out = checkpoint_policy.infer(obs_pi_zero)
            executed = out["actions"]
            t_infer1 = time.perf_counter()
            executed = np.asarray(executed)
            if executed.ndim == 3:
                executed = executed[0]
            if executed.ndim != 2 or executed.shape[1] < action_dim:
                raise ValueError(f"Unexpected checkpoint action shape: {executed.shape}")
            h = int(executed.shape[0])
            spi = int(post_policy_steps_per_infer)
            if spi <= 0:
                n = h
            else:
                n = max(1, min(spi, h))
            checkpoint_action_queue.extend(
                np.asarray(executed[i, :action_dim], dtype=np.float32).copy()
                for i in range(n)
            )
            # Wall clock vs internal policy timer: divergence ~= Python / JIT dispatch / host-to-device copy.
            internal_ms = 0.0
            try:
                internal_ms = float(out.get("policy_timing", {}).get("infer_ms", 0.0))
            except Exception:
                pass
            print(
                f"[pi0 infer] preproc={1000 * (t_preproc1 - t_preproc0):7.2f}ms  "
                f"infer_wall={1000 * (t_infer1 - t_infer0):7.2f}ms  "
                f"infer_internal={internal_ms:7.2f}ms  "
                f"chunk={executed.shape}  dequeue_n={n}"
            )
        return checkpoint_action_queue.pop(0)
    raise ValueError(f"Unknown post policy: {policy!r}")


def run(cfg: DictConfig) -> None:
    """Run the displayed VLM-steering harness from a Hydra-composed ``DictConfig``.

    Configuration groups consumed (defaults under ``vlm_steering/conf/``):
      * ``environment/``  — benchmark name + task id + env action dim
      * ``script/displayed`` — episode shape, post-policy choice, results paths,
        ``backend=render|headless`` (headless skips preview and saves a GIF: one frame per env step,
        longer pause on annotated steering frames; first two runs only),
      * ``client/``       — VLM HTTP backend (openai_compatible / gemini)
      * ``prompt/``       — steering prompt (planar / two_axis) + steer_scale + invert flag
      * ``noise/``        — VLM-noise mode (direct / noise_direct / coord_opt / noise_inversion)
      * ``policy/``       — Pi0 checkpoint config name (only used for post_policy=checkpoint or non-direct noise)
      * ``script.regularize`` — ``-1`` (default): VLM on every VLM-phase refill. If ``> 0``, refills with
        ``global_step % regularize == 0`` use Pi0 base chunks instead of calling the VLM.
      * ``script.min_episodes`` / rollout cap (``script.max_episodes`` or legacy ``script.num_runs``) —
        run at least ``min_episodes`` full rollouts; after that, stop on first success or at the cap.
    """
    args = args_from_cfg(cfg)

    if args.vlm_only and args.max_steps < args.vlm_steps:
        print(f"Note: bumping max_steps from {args.max_steps} to {args.vlm_steps} for vlm_only.")
        args.max_steps = args.vlm_steps

    print_final_merged_run_config_yaml(args, program="displayed_steering_libero")

    if args.max_steps <= 0:
        raise SystemExit("--max_steps must be > 0.")
    if args.vlm_steps < 0:
        raise SystemExit("--vlm_steps must be >= 0.")
    _roll_cap = int(getattr(args, "num_runs", 0) or 0)
    _min_ep = int(getattr(args, "min_episodes", 1) or 1)
    if _roll_cap <= 0:
        raise SystemExit("Rollout cap must be > 0 (set script.max_episodes or script.num_runs).")
    if _min_ep < 1:
        raise SystemExit("script.min_episodes must be >= 1.")
    if _min_ep > _roll_cap:
        raise SystemExit(
            f"script.min_episodes ({_min_ep}) must be <= rollout cap ({_roll_cap}; script.max_episodes / num_runs)."
        )
    if args.checkpoint_query_freq <= 0:
        raise SystemExit("--checkpoint_query_freq must be > 0.")
    _reg = int(getattr(args, "regularize", -1) or -1)
    if _reg == 0:
        raise SystemExit("script.regularize must be -1 (disabled) or > 0, not 0.")
    if args.post_policy_steps_per_infer < 0:
        raise SystemExit("--post-policy-steps-per-infer must be >= 0 (0 = use full Pi0 horizon per infer).")
    display_backend = str(getattr(args, "display_backend", "render")).lower()
    if display_backend not in ("render", "headless"):
        raise SystemExit(f"script.backend must be 'render' or 'headless', got {display_backend!r}.")
    headless_mode = display_backend == "headless"
    if str(args.vlm_noise_steering) != "direct":
        if args.post_policy != "checkpoint":
            raise SystemExit(
                "--vlm-noise-steering other than 'direct' requires --post_policy checkpoint and a loaded Pi0 policy."
            )
        if not str(args.checkpoint_dir).strip():
            raise SystemExit("--vlm-noise-steering needs --checkpoint_dir (Pi0 checkpoint).")

    import os as _os

    print(
        f"[env] CUDA_VISIBLE_DEVICES={_os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!s}  "
        f"MUJOCO_GL={_os.environ.get('MUJOCO_GL', '<unset>')}  "
        f"MUJOCO_EGL_DEVICE_ID={_os.environ.get('MUJOCO_EGL_DEVICE_ID', '<unset>')}  "
        f"XLA_PYTHON_CLIENT_PREALLOCATE={_os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE', '<unset>')}  "
        f"XLA_PYTHON_CLIENT_MEM_FRACTION={_os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', '<unset>')}"
    )

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.benchmark not in benchmark_dict:
        raise SystemExit(f"Unknown benchmark {args.benchmark!r}. Available: {list(benchmark_dict.keys())}")
    task_suite = benchmark_dict[args.benchmark]()
    task = task_suite.get_task(args.task_id)
    task_language = getattr(task, "language", "") or ""

    task_bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw_env = OffScreenRenderEnv(
        bddl_file_name=task_bddl,
        camera_heights=args.camera_resolution,
        camera_widths=args.camera_resolution,
    )
    raw_env.seed(args.seed)
    env = LiberoEnvWrapper(raw_env)

    variant = SimpleNamespace(env="libero", task_description=task_language)
    rng = np.random.default_rng(args.seed)
    checkpoint_policy = None
    checkpoint_action_queue: list[np.ndarray] | None = None

    fixed_action = None
    if args.post_policy == "fixed":
        fixed_action = _parse_fixed_action_csv(args.fixed_action_csv, args.action_dim)
    strip_ckpt = str(args.checkpoint_dir).strip()
    want_vlm_unguided_pi0 = (
        int(args.vlm_steps) > 0
        and bool(strip_ckpt)
        and str(args.vlm_noise_steering).lower() == "direct"
    )
    load_pi0 = (
        args.post_policy == "checkpoint"
        or str(args.vlm_noise_steering).lower() != "direct"
        or want_vlm_unguided_pi0
    )
    if load_pi0 and strip_ckpt:
        phost = str(getattr(args, "policy_host", "localhost"))
        pport = int(getattr(args, "policy_port", 8000))
        checkpoint_policy = WebsocketClientPolicy(phost, pport)
        if args.post_policy == "checkpoint":
            checkpoint_action_queue = []
        else:
            checkpoint_action_queue = None
        if args.post_policy == "checkpoint":
            reason = "post_policy=checkpoint"
        elif str(args.vlm_noise_steering).lower() != "direct":
            reason = "non-direct vlm_noise_steering"
        else:
            reason = "direct VLM + checkpoint_dir (unguided steps use Pi0 infer)"
        print(f"Connected Pi0 policy client to ws://{phost}:{pport} ({reason}).")
    elif args.post_policy == "checkpoint":
        raise SystemExit("--post_policy checkpoint requires --checkpoint_dir.")

    if _reg > 0 and checkpoint_policy is None:
        print(
            "Warning: script.regularize > 0 but no Pi0 checkpoint is loaded; "
            "regularize steps use static hold actions (set script.checkpoint_dir for Pi0 base chunks)."
        )

    png_override = pathlib.Path(args.preview_png) if str(args.preview_png).strip() else None
    if headless_mode:
        preview_path_headless = pathlib.Path(tempfile.gettempdir()) / "openpi_displayed_vlm_preview_headless.png"
        cv2_mod, use_gui_window, preview_path = None, False, preview_path_headless
        print(
            "backend=headless: no live preview or rolling PNG; after rollouts, one GIF in "
            "``script.results_dir`` (runs 1–2 only): one frame per env step, long pause on "
            "annotated VLM steering frames."
        )
    else:
        cv2_mod, use_gui_window, preview_path = _setup_preview_sink(preview_png_override=png_override)
        if not use_gui_window:
            print(
                f"No interactive OpenCV display; writing VLM preview each frame to:\n  {preview_path.resolve()}\n"
                "If X11 is available, install/use cv2 HighGUI deps and rerun."
            )

    headless_gif_frames: list[np.ndarray] = []
    headless_gif_duration_ms: list[int] = []
    _headless_steering_pause_ms = 1000
    _headless_step_pause_ms = 80

    print(f"Task: {task.name}\nLanguage: {task_language!r}")
    if args.vlm_only:
        print(
            f"Run plan: at least {int(args.min_episodes)} rollout(s), at most {int(args.num_runs)}; "
            f"after min, stop on first success. VLM-only — {args.vlm_steps} steps per run (no post policy).\n"
        )
    else:
        print(
            f"Run plan: at least {int(args.min_episodes)} rollout(s), at most {int(args.num_runs)}; "
            f"after min, stop on first success. Each run: first {args.vlm_steps} VLM steps, "
            f"then post policy '{args.post_policy}' until {args.max_steps} total steps.\n"
        )

    all_trajs: list[np.ndarray] = []
    arrow_origins_all: list[np.ndarray] = []
    arrow_dirs_all: list[np.ndarray] = []
    trajectory_records: list[dict[str, Any]] = []

    try:
        for run_idx in range(int(args.num_runs)):
            run_name = f"openpi_vlm_preview_run{run_idx + 1}"
            if use_gui_window and cv2_mod is not None:
                cv2_mod.namedWindow(run_name, cv2_mod.WINDOW_NORMAL)

            print(f"===== Run {run_idx + 1}/{int(args.num_runs)} (min_episodes={int(args.min_episodes)}) =====")
            obs = env.reset()
            if isinstance(obs, (tuple, list)):
                obs = obs[0]
            for _ in range(max(0, args.wait_steps)):
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

            global_step = 0
            last_vlm_action: np.ndarray | None = None
            vlm_action_queue: list[np.ndarray] = []
            if checkpoint_action_queue is not None:
                checkpoint_action_queue.clear()

            qpos0 = obs_to_qpos(obs, variant)
            eef_path: list[np.ndarray] = [np.asarray(qpos0[:3], dtype=np.float32).copy()]
            run_arrow_o: list[np.ndarray] = []
            run_arrow_d: list[np.ndarray] = []
            steering_commands: list[dict[str, Any]] = []
            last_reward = 0.0
            episode_done = False

            while global_step < args.max_steps:
                step_idx_start = int(global_step)
                headless_steered_this_step = False
                headless_steering_vis_u8: np.ndarray | None = None
                t_iter0 = time.perf_counter()
                t_prev0 = time.perf_counter()
                # Shared VLM image pipeline (``vlm_steering/_common/image_pipeline.py``). The display
                # is the VLM input after the client-side JPEG roundtrip — no orientation difference.
                vlm_input = obs_to_vlm_input(obs, variant)
                vlm_display = rgb_after_vlm_jpeg_pipeline(vlm_input)
                t_prev1 = time.perf_counter()

                phase_tag = "VLM" if global_step < args.vlm_steps else f"POLICY:{args.post_policy}"
                overlay_lines = [f"{phase_tag}  step {global_step}/{args.max_steps}"]
                if (
                    args.post_policy == "checkpoint"
                    and checkpoint_action_queue is not None
                    and global_step >= args.vlm_steps
                ):
                    overlay_lines.append(f"Pi0 queue: {len(checkpoint_action_queue)}")

                if use_gui_window and cv2_mod is not None:
                    cv2_mod.imshow(
                        run_name,
                        _rgb_hwc_to_bgr_preview_overlay(vlm_display, overlay_lines, cv2_mod=cv2_mod),
                    )
                    cv2_mod.waitKey(1)
                elif not headless_mode:
                    from PIL import Image

                    Image.fromarray(vlm_display).save(preview_path)

                if global_step < args.vlm_steps:
                    _reg_n = int(getattr(args, "regularize", -1) or -1)
                    use_regularize_base = _reg_n > 0 and (global_step % _reg_n) == 0
                    if (global_step % args.checkpoint_query_freq == 0) or (not vlm_action_queue):
                        if use_regularize_base:
                            print(
                                f"[run {run_idx + 1} step {global_step}] "
                                f"phase=vlm regularize (global_step % {_reg_n} == 0): Pi0 base chunk, no VLM call."
                            )
                            vlm_action_queue = _vlm_base_env_action_chunk_no_vlm_guidance(
                                checkpoint_policy,
                                obs,
                                variant,
                                int(args.action_dim),
                                int(args.checkpoint_query_freq),
                            )
                            _applied_stack = np.stack(
                                [np.asarray(a, dtype=np.float32) for a in vlm_action_queue], axis=0
                            )
                            steering_commands.append(
                                {
                                    "step": int(global_step),
                                    "regularize_base": True,
                                    "regularize_n": int(_reg_n),
                                    "applied_env_action": _applied_stack.tolist(),
                                }
                            )
                            vis = np.asarray(vlm_display, dtype=np.uint8)
                        else:
                            print(f"[run {run_idx + 1} step {global_step}] phase=vlm query ({args.vlm_backend})...")
                            try:
                                sp = str(args.steering_prompt).lower()
                                use_two_axis = sp == "two_axis"
                                if str(args.vlm_backend or "openai").lower() == "gemini":
                                    _qpos_vlm = obs_to_qpos(obs, variant)
                                    _eef3 = np.asarray(_qpos_vlm, dtype=np.float32).reshape(-1)[:3]
                                    _plumb = len(getattr(args, "depth_plumb_layers", []) or []) > 0
                                    raw, vis = query_direction_steering_gemini(
                                        vlm_input,
                                        model=args.gemini_model,
                                        timeout=args.gemini_timeout,
                                        task_description=task_language,
                                        thinking_budget=args.gemini_thinking_budget,
                                        max_output_tokens=args.gemini_max_output_tokens,
                                        temperature=args.gemini_temperature,
                                        top_p=args.gemini_top_p,
                                        top_k=args.gemini_top_k,
                                        prompt_name=sp,
                                        eef_pos_world=_eef3 if _plumb else None,
                                        depth_plumb_sim=env.sim if _plumb else None,
                                        depth_plumb_obs=obs if _plumb else None,
                                        depth_plumb_layers=(
                                            getattr(args, "depth_plumb_layers", None) if _plumb else None
                                        ),
                                        return_vis=True,
                                    )
                                    reasoning, _ = extract_reasoning_and_direction_dict(raw)
                                else:
                                    if use_two_axis:
                                        raw, vis, reasoning = query_two_axis_steering_openai(
                                            vlm_input,
                                            host=args.vlm_host,
                                            port=args.vlm_port,
                                            model=args.vlm_model,
                                            timeout=args.vlm_timeout,
                                            task_description=task_language,
                                            max_tokens=args.vlm_max_tokens,
                                            temperature=args.vlm_temperature,
                                            top_p=args.vlm_top_p,
                                            top_k=args.vlm_top_k,
                                            min_p=args.vlm_min_p,
                                            return_vis=True,
                                            return_reasoning=True,
                                        )
                                    else:
                                        _qpos_vlm = obs_to_qpos(obs, variant)
                                        _eef3 = np.asarray(_qpos_vlm, dtype=np.float32).reshape(-1)[:3]
                                        _plumb = len(getattr(args, "depth_plumb_layers", []) or []) > 0
                                        raw, vis, reasoning = query_direction_steering_openai(
                                            vlm_input,
                                            host=args.vlm_host,
                                            port=args.vlm_port,
                                            model=args.vlm_model,
                                            timeout=args.vlm_timeout,
                                            task_description=task_language,
                                            max_tokens=args.vlm_max_tokens,
                                            temperature=args.vlm_temperature,
                                            top_p=args.vlm_top_p,
                                            top_k=args.vlm_top_k,
                                            min_p=args.vlm_min_p,
                                            return_vis=True,
                                            return_reasoning=True,
                                            prompt_name=str(args.steering_prompt).lower(),
                                            eef_pos_world=_eef3 if _plumb else None,
                                            depth_plumb_sim=env.sim if _plumb else None,
                                            depth_plumb_obs=obs if _plumb else None,
                                            depth_plumb_layers=(
                                                getattr(args, "depth_plumb_layers", None) if _plumb else None
                                            ),
                                        )
                                if (reasoning or "").strip():
                                    print(f"Reasoning:\n{reasoning.strip()}")
                                print(f"Raw reply:\n{raw}")
                                response_type = _packaged_response_type_for_steering_prompt(args.steering_prompt)
                                envelope = make_vlm_response_envelope(response_type, raw)
                                _parse_base_kw = libero_steering_parse_base_kwargs(
                                    steering_prompt_name=str(args.steering_prompt),
                                    vlm_eef_state_base=bool(getattr(args, "vlm_eef_state_base", False)),
                                    qpos_vec=np.asarray(obs_to_qpos(obs, variant), dtype=np.float32),
                                    action_dim=int(args.action_dim),
                                )
                                parsed = parse_vlm_steering_envelope(
                                    envelope,
                                    action_dim=args.action_dim,
                                    steer_scale=float(args.steer_scale),
                                    invert_steering=bool(args.invert_vlm_steering),
                                    **_parse_base_kw,
                                )
                                print(
                                    "Parsed masked action (-1 = ignore dim): "
                                    f"{np.array2string(parsed.masked_action, precision=4, separator=', ')}"
                                )
                                print(
                                    "Merged final action: "
                                    f"{np.array2string(parsed.final_action, precision=4, separator=', ')}"
                                )
                                direction = parsed.unit_direction
                                ud = None if direction is None else np.asarray(direction, dtype=np.float32).reshape(3).tolist()
                                cmd_entry: dict[str, Any] = {
                                    "step": int(global_step),
                                    "response_type": response_type,
                                    "raw_reply": raw,
                                    "masked_action": np.asarray(parsed.masked_action, dtype=np.float32).tolist(),
                                    "merged_action": np.asarray(parsed.final_action, dtype=np.float32).tolist(),
                                    "unit_direction": ud,
                                    "use_base_only": bool(parsed.use_base_only),
                                    "vlm_noise_steering": str(args.vlm_noise_steering),
                                }
                                try:
                                    vlm_action_queue = _vlm_action_chunk_for_noise_mode(
                                        args=args,
                                        parsed=parsed,
                                        direction=direction,
                                        checkpoint_policy=checkpoint_policy,
                                        obs=obs,
                                        variant=variant,
                                        rng=rng,
                                        run_idx=run_idx,
                                        global_step=global_step,
                                    )
                                except Exception as pi0_err:
                                    print(
                                        f"[run {run_idx + 1} step {global_step}] "
                                        f"vlm_noise_steering={args.vlm_noise_steering!r} failed ({pi0_err}); "
                                        "fallback to direct parsed action or random base."
                                    )
                                    cmd_entry["noise_steering_fallback"] = str(pi0_err)
                                    if parsed.use_base_only:
                                        vlm_action_queue = _vlm_base_env_action_chunk_no_vlm_guidance(
                                            checkpoint_policy,
                                            obs,
                                            variant,
                                            int(args.action_dim),
                                            int(args.checkpoint_query_freq),
                                        )
                                    else:
                                        fallback = np.asarray(parsed.final_action, dtype=np.float32).copy()
                                        vlm_action_queue = [
                                            fallback.copy()
                                            for _ in range(max(1, int(args.checkpoint_query_freq)))
                                        ]
                                # Full VLM-phase prefix stepped after this query: shape (N, action_dim), N = len(queue).
                                _applied_stack = np.stack(
                                    [np.asarray(a, dtype=np.float32) for a in vlm_action_queue], axis=0
                                )
                                cmd_entry["applied_env_action"] = _applied_stack.tolist()
                                steering_commands.append(cmd_entry)
                                qpos_vlm = obs_to_qpos(obs, variant)
                                eef_vlm = np.asarray(qpos_vlm[:3], dtype=np.float32)
                                if direction is not None:
                                    run_arrow_o.append(eef_vlm.copy())
                                    run_arrow_d.append(np.asarray(direction, dtype=np.float32).reshape(3).copy())
                            except Exception as e:
                                print(f"[run {run_idx + 1} step {global_step}] VLM failed ({e}); using zero-open fallback.")
                                print(
                                    "Parsed masked action (-1 = ignore dim): "
                                    f"{np.array2string(np.full(args.action_dim, -1.0, dtype=np.float32), precision=4, separator=', ')}"
                                )
                                steering_commands.append(
                                    {
                                        "step": int(global_step),
                                        "error": str(e),
                                        "response_type": _packaged_response_type_for_steering_prompt(
                                            args.steering_prompt
                                        ),
                                    }
                                )
                                direction = None
                                vis = vlm_display
                                vlm_action_queue = _vlm_base_env_action_chunk_no_vlm_guidance(
                                    checkpoint_policy,
                                    obs,
                                    variant,
                                    int(args.action_dim),
                                    int(args.checkpoint_query_freq),
                                )

                        if headless_mode and run_idx < 2:
                            headless_steered_this_step = not use_regularize_base
                            headless_steering_vis_u8 = vis
                        if use_gui_window and cv2_mod is not None:
                            vlm_ol = [
                                (
                                    f"VLM(base-regularize)  step {global_step}/{args.max_steps}"
                                    if use_regularize_base
                                    else f"VLM reply  step {global_step}/{args.max_steps}"
                                )
                            ]
                            cv2_mod.imshow(
                                run_name,
                                _rgb_hwc_to_bgr_preview_overlay(vis, vlm_ol, cv2_mod=cv2_mod),
                            )
                            cv2_mod.waitKey(1)
                        elif not headless_mode:
                            from PIL import Image

                            Image.fromarray(vis).save(preview_path)

                        print(
                            f"[run {run_idx + 1} step {global_step}] "
                            f"next VLM re-query in {args.checkpoint_query_freq} steps"
                        )
                    action = np.asarray(vlm_action_queue.pop(0), dtype=np.float32).copy()
                    last_vlm_action = action.copy()
                else:
                    action = _post_policy_action(
                        policy=args.post_policy,
                        action_dim=args.action_dim,
                        rng=rng,
                        random_scale=args.random_scale,
                        fixed_action=fixed_action,
                        last_vlm_action=last_vlm_action,
                        checkpoint_policy=checkpoint_policy,
                        checkpoint_action_queue=checkpoint_action_queue,
                        post_policy_steps_per_infer=args.post_policy_steps_per_infer,
                        obs=obs,
                        variant=variant,
                    )
                    print(
                        f"[run {run_idx + 1} step {global_step}] phase=post_policy policy={args.post_policy} "
                        f"first3={np.array2string(action[:3], precision=4)}"
                    )

                t_step0 = time.perf_counter()
                obs, reward, done, _ = env.step(action.tolist())
                t_step1 = time.perf_counter()
                last_reward = _scalar_reward(reward)
                global_step += 1
                qpos_n = obs_to_qpos(obs, variant)
                eef_path.append(np.asarray(qpos_n[:3], dtype=np.float32).copy())

                t_post0 = time.perf_counter()
                disp_post_rgb: np.ndarray | None = None
                ol_post: list[str] = []
                if global_step >= args.vlm_steps:
                    vlm_input_post = obs_to_vlm_input(obs, variant)
                    disp_post_rgb = rgb_after_vlm_jpeg_pipeline(vlm_input_post)
                    ol_post = [
                        f"POLICY:{args.post_policy} (after step)  step {global_step}/{args.max_steps}"
                    ]
                    if args.post_policy == "checkpoint" and checkpoint_action_queue is not None:
                        ol_post.append(f"Pi0 queue: {len(checkpoint_action_queue)}")
                    if use_gui_window and cv2_mod is not None:
                        cv2_mod.imshow(
                            run_name,
                            _rgb_hwc_to_bgr_preview_overlay(disp_post_rgb, ol_post, cv2_mod=cv2_mod),
                        )
                        cv2_mod.waitKey(1)
                t_post1 = time.perf_counter()

                if headless_mode and run_idx < 2:
                    if headless_steered_this_step and headless_steering_vis_u8 is not None:
                        headless_gif_frames.append(
                            np.ascontiguousarray(
                                np.asarray(headless_steering_vis_u8, dtype=np.uint8).copy()
                            )
                        )
                        headless_gif_duration_ms.append(_headless_steering_pause_ms)
                    elif step_idx_start < args.vlm_steps:
                        headless_gif_frames.append(_rgb_preview_overlay(vlm_display, overlay_lines))
                        headless_gif_duration_ms.append(_headless_step_pause_ms)
                    elif disp_post_rgb is not None:
                        headless_gif_frames.append(_rgb_preview_overlay(disp_post_rgb, ol_post))
                        headless_gif_duration_ms.append(_headless_step_pause_ms)

                if global_step > args.vlm_steps:
                    print(
                        f"[step {global_step:4d}] total={1000 * (t_post1 - t_iter0):7.2f}ms  "
                        f"preview_pre={1000 * (t_prev1 - t_prev0):6.2f}ms  "
                        f"env_step={1000 * (t_step1 - t_step0):6.2f}ms  "
                        f"preview_post={1000 * (t_post1 - t_post0):6.2f}ms  "
                        f"queue_left={len(checkpoint_action_queue) if checkpoint_action_queue is not None else -1}"
                    )

                if args.vlm_only and global_step >= args.vlm_steps:
                    print(f"Run {run_idx + 1}: --vlm-only stopping at step={global_step}.")
                    break

                if done:
                    episode_done = True
                    print(f"Run {run_idx + 1}: episode done (reward={reward}) at step={global_step}.")
                    if checkpoint_action_queue is not None:
                        checkpoint_action_queue.clear()
                    break

            if episode_done:
                termination = "environment_done"
            elif args.vlm_only and global_step >= args.vlm_steps:
                termination = "vlm_only_cap"
            else:
                termination = "max_steps"
            success = bool(episode_done and last_reward > 0.0)
            trajectory_records.append(
                {
                    "run_index": int(run_idx),
                    "success": success,
                    "final_reward": float(last_reward),
                    "total_steps": int(global_step),
                    "termination": termination,
                    "steering_commands": steering_commands,
                }
            )

            all_trajs.append(np.stack(eef_path, axis=0))
            if run_arrow_o:
                arrow_origins_all.append(np.stack(run_arrow_o, axis=0))
                arrow_dirs_all.append(np.stack(run_arrow_d, axis=0))

            if use_gui_window and cv2_mod is not None:
                cv2_mod.waitKey(1000)
                try:
                    cv2_mod.destroyWindow(run_name)
                except Exception:
                    pass
            elif not headless_mode:
                time.sleep(1.0)

            if success and (run_idx + 1) >= int(args.min_episodes):
                print(
                    f"Early exit: success after {run_idx + 1} rollout(s) "
                    f"(min_episodes={int(args.min_episodes)}); not running remaining attempts."
                )
                break

        if headless_mode and headless_gif_frames:
            rdir_gif = pathlib.Path(str(args.results_dir).strip() or ".").expanduser()
            ts_gif = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            gif_path = rdir_gif / f"displayed_headless_runs01_task{args.task_id}_{ts_gif}.gif"
            _save_headless_env_gif(headless_gif_frames, headless_gif_duration_ms, gif_path)

        if str(args.eef_plot_out).strip() and all_trajs:
            _save_eef_vlm_plots(
                all_trajs,
                arrow_origins_all,
                arrow_dirs_all,
                pathlib.Path(args.eef_plot_out.strip()),
                arrow_scale=float(args.eef_plot_arrow_scale),
            )

        if not args.no_results_json and trajectory_records:
            rdir = pathlib.Path(str(args.results_dir).strip() or ".").expanduser()
            rj = str(args.results_json).strip()
            out_path = pathlib.Path(rj) if rj else _default_display_results_path(
                rdir, args.vlm_steps, str(args.steering_prompt), str(args.vlm_noise_steering)
            )
            _write_display_results_json(
                out_path,
                args=args,
                task_name=str(task.name),
                task_language=str(task_language),
                trajectory_records=trajectory_records,
            )
    finally:
        if use_gui_window and cv2_mod is not None:
            try:
                cv2_mod.destroyAllWindows()
            except Exception:
                pass
        env.close()


def main() -> None:
    """Stand-alone entrypoint — composes ``conf/`` (OmegaConf, no Hydra runtime) and calls run().

    Prefer ``python -m examples.vlm_steering.run script=displayed ...`` for the unified CLI.
    """
    from examples.vlm_steering._common import compose_vlm_steering_cfg

    overrides = ["script=displayed"] + [a for a in sys.argv[1:] if a.strip()]
    run(compose_vlm_steering_cfg(overrides))


if __name__ == "__main__":
    main()
