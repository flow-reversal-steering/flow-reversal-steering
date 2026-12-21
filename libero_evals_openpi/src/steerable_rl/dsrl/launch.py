"""DSRL training: FRS steering cold-start in-process, RL phases via ``dsrl_pi0``."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from steerable_rl.dsrl.config import DsrlTrainingConfig
from steerable_rl.dsrl.frs_collect import run_frs_steering_coldstart
from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy, require_openpi_root
from steerable_rl.eval.config import ExperimentConfig
from steerable_rl.steer.config import VlmSteeringConfig

logger = logging.getLogger(__name__)

_LAUNCH_SCRIPT = Path("examples") / "vlm_steering" / "training" / "launch_train_with_vlm_steering.py"
_VANILLA_LAUNCH_SCRIPT = Path("examples") / "launch_train_sim_variable.py"
_RESIDUAL_LAUNCH_SCRIPT = Path("examples") / "launch_train_residual_libero.py"
_STANDARD_BC_LAUNCH_SCRIPT = Path("examples") / "launch_train_standard_bc.py"


def _subprocess_env(*, openpi_root: Path, dsrl_root: Path, pkg_root: Path, repo_root: Path) -> dict[str, str]:
    """Child env for RL: inherits parent (incl. CUDA_VISIBLE_DEVICES) + paths."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    prev_pp = env.get("PYTHONPATH", "")
    pp_parts = [
        str(openpi_root / "src"),
        str(openpi_root / "third_party" / "libero"),
        str(openpi_root),
        str(dsrl_root),
        str(pkg_root / "src"),
        str(repo_root),
    ]
    if prev_pp:
        pp_parts.append(prev_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    cuda = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    env.setdefault("EGL_DEVICE_ID", cuda)
    env.setdefault("MUJOCO_EGL_DEVICE_ID", cuda)
    env.setdefault("WANDB_MODE", "offline")
    return env
_RL_WRAPPER = Path("libero_evals_openpi") / "launcher" / "run_dsrl_rl_from_frs_buffer.py"


def dsrl_python(dsrl_root: Path) -> str:
    """Prefer the dsrl_pi0 virtualenv interpreter when it exists."""
    candidate = dsrl_root / ".venv" / "bin" / "python"
    if candidate.is_file():
        return str(candidate)
    return sys.executable


def find_dsrl_pi0_root(start: Path | None = None) -> Path:
    """Locate ``dsrl_pi0`` with the VLM-steering RL training entrypoint."""
    candidates: list[Path] = []
    env_root = os.environ.get("DSRL_PI0_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())
    openpi_root = os.environ.get("OPENPI_ROOT", "").strip()
    if openpi_root:
        candidates.append(Path(openpi_root).expanduser() / "dsrl_pi0")
    here = start or Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "dsrl_pi0")

    for root in candidates:
        root = root.resolve()
        if (root / _LAUNCH_SCRIPT).is_file() or (root / _VANILLA_LAUNCH_SCRIPT).is_file():
            return root
    raise FileNotFoundError(
        "Could not find dsrl_pi0 for RL training (expected OPENPI_ROOT/dsrl_pi0 or "
        "repo-root/dsrl_pi0 with examples/vlm_steering/training/ or "
        "examples/launch_train_sim_variable.py). "
        "Install dsrl_pi0 (cd dsrl_pi0 && uv sync) or set DSRL_PI0_ROOT."
    )


def _task_list(cfg: ExperimentConfig) -> list[tuple[str, int]]:
    """Return ``(benchmark, task_id)`` pairs. Requires one benchmark and a non-empty task_ids list."""
    if len(cfg.task_conf) != 1:
        raise ValueError(
            f"dsrl_vlm / dsrl_vanilla require exactly one benchmark in task_conf, got {list(cfg.task_conf)}"
        )
    benchmark_name = next(iter(cfg.task_conf))
    spec = cfg.task_conf[benchmark_name]
    if spec.task_ids is None or len(spec.task_ids) < 1:
        raise ValueError(
            "dsrl requires a non-empty task_ids list in task_conf "
            f"(got {spec.task_ids!r} for {benchmark_name!r})"
        )
    return [(benchmark_name, int(tid)) for tid in spec.task_ids]


def _cfg_for_task(cfg: ExperimentConfig, benchmark_name: str, task_id: int) -> ExperimentConfig:
    """Shallow copy of ``cfg`` with task_conf restricted to a single task_id."""
    from dataclasses import replace

    from steerable_rl.eval.config import TaskSuiteConf

    return replace(
        cfg,
        task_conf={benchmark_name: TaskSuiteConf(task_ids=[task_id])},
        prefix=f"{cfg.prefix}_t{task_id}" if cfg.prefix else f"dsrl_{benchmark_name}_t{task_id}",
    )


def build_dsrl_rl_argv(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    dsrl: DsrlTrainingConfig,
    *,
    benchmark_name: str,
    task_id: int,
) -> list[str]:
    """CLI args for dsrl_pi0 RL launcher (Phase 1 skipped via FRS buffer inject)."""
    prefix = cfg.prefix or f"dsrl_frs_{benchmark_name}_t{task_id}"
    return [
        "--task_id",
        str(task_id),
        "--benchmark_name",
        benchmark_name,
        "--seed",
        str(cfg.seed),
        "--prefix",
        prefix,
        "--openpi_config",
        policy.model_family,
        "--checkpoint_dir",
        policy.pretrained_checkpoint,
        "--batch_size",
        str(dsrl.batch_size),
        "--max_steps",
        str(dsrl.max_steps),
        "--exp_dir",
        dsrl.exp_dir,
        "--wandb_project",
        dsrl.wandb_project,
        "--launch_group_id",
        dsrl.launch_group_id,
        "--resize_image",
        str(dsrl.resize_image),
        "--query_freq",
        str(dsrl.query_freq),
        "--delay",
        str(dsrl.delay),
        "--start_online_updates",
        str(dsrl.start_online_updates),
        "--multi_grad_step",
        str(dsrl.multi_grad_step),
        "--log_interval",
        str(dsrl.log_interval),
        "--eval_interval",
        str(dsrl.eval_interval),
        "--checkpoint_interval",
        str(dsrl.checkpoint_interval),
        "--eval_episodes",
        str(dsrl.eval_episodes),
        "--steering_target_successes",
        "1",
        "--steering_max_trajs",
        "0",
        "--phase1_omit_failures_from_rl_buffer",
        "1" if dsrl.phase1_omit_failures_from_rl_buffer else "0",
        "--render_phase1",
        "0",
        "--dsbc_steps",
        str(dsrl.dsbc_steps),
        "--critic_warmup_steps",
        str(dsrl.critic_warmup_steps),
        "--bc_mode",
        dsrl.bc_mode,
        "--bc_weight",
        str(dsrl.bc_weight),
        "--bc_weight_decay_halve_on_exploration_success",
        "1" if dsrl.bc_weight_decay_halve_on_exploration_success else "0",
        "--phase12_eval_interval",
        str(dsrl.phase12_eval_interval),
        "--use_eval_interval_schedule",
        "1" if dsrl.use_eval_interval_schedule else "0",
        "--exploration_outcome_window",
        str(dsrl.exploration_outcome_window),
        "--beta",
        str(dsrl.beta),
        "--tanh_distribution",
        str(dsrl.tanh_distribution),
        "--std_init_scale",
        str(dsrl.std_init_scale),
        "--use_entropy",
        str(dsrl.use_entropy),
        "--hidden_dims",
        *[str(d) for d in dsrl.hidden_dims],
        *(["--suffix", str(cfg.run_id_note)] if cfg.run_id_note else []),
    ]


def build_dsrl_vanilla_argv(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    dsrl: DsrlTrainingConfig,
    *,
    benchmark_name: str,
    task_id: int,
) -> list[str]:
    """CLI args for vanilla online DSRL (``launch_train_sim_variable``)."""
    prefix = cfg.prefix or f"dsrl_vanilla_{benchmark_name}_t{task_id}"
    return [
        "--task_id",
        str(task_id),
        "--benchmark_name",
        benchmark_name,
        "--seed",
        str(cfg.seed),
        "--prefix",
        prefix,
        "--openpi_config",
        policy.model_family,
        "--checkpoint_dir",
        policy.pretrained_checkpoint,
        "--batch_size",
        str(dsrl.batch_size),
        "--max_steps",
        str(dsrl.max_steps),
        "--exp_dir",
        dsrl.exp_dir,
        "--wandb_project",
        dsrl.wandb_project,
        "--launch_group_id",
        dsrl.launch_group_id,
        "--resize_image",
        str(dsrl.resize_image),
        "--query_freq",
        str(dsrl.query_freq),
        "--delay",
        str(dsrl.delay),
        "--start_online_updates",
        str(dsrl.start_online_updates),
        "--multi_grad_step",
        str(dsrl.multi_grad_step),
        "--log_interval",
        str(dsrl.log_interval),
        "--eval_interval",
        str(dsrl.eval_interval),
        "--checkpoint_interval",
        str(dsrl.checkpoint_interval),
        "--eval_episodes",
        str(dsrl.eval_episodes),
        "--use_eval_interval_schedule",
        "1" if dsrl.use_eval_interval_schedule else "0",
        "--exploration_outcome_window",
        str(dsrl.exploration_outcome_window),
        "--beta",
        str(dsrl.beta),
        "--tanh_distribution",
        str(dsrl.tanh_distribution),
        "--std_init_scale",
        str(dsrl.std_init_scale),
        "--use_entropy",
        str(dsrl.use_entropy),
        "--add_states",
        "1",
        "--probe",
        "0",
        "--vlm_steering_port",
        "0",
        *(
            [
                "--robometer_server_url",
                dsrl.robometer_server_url,
                "--robometer_reward_mode",
                dsrl.robometer_reward_mode,
            ]
            if dsrl.robometer_server_url
            else []
        ),
        *(["--suffix", str(cfg.run_id_note)] if cfg.run_id_note else []),
    ]


def run_dsrl_vanilla_training(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    dsrl: DsrlTrainingConfig,
    pkg_root: Path,
) -> None:
    """Vanilla online DSRL via ``dsrl_pi0.examples.launch_train_sim_variable``."""
    openpi_root = require_openpi_root()
    repo_root = pkg_root.parent
    dsrl_root = find_dsrl_pi0_root(repo_root)
    if not (dsrl_root / _VANILLA_LAUNCH_SCRIPT).is_file():
        raise FileNotFoundError(f"Missing vanilla DSRL entrypoint: {dsrl_root / _VANILLA_LAUNCH_SCRIPT}")

    tasks = _task_list(cfg)
    env = _subprocess_env(
        openpi_root=openpi_root,
        dsrl_root=dsrl_root,
        pkg_root=pkg_root,
        repo_root=repo_root,
    )
    env["CLIP"] = str(dsrl.clip)

    for i, (benchmark_name, task_id) in enumerate(tasks):
        task_cfg = _cfg_for_task(cfg, benchmark_name, task_id)
        vanilla_argv = build_dsrl_vanilla_argv(
            task_cfg, policy, dsrl, benchmark_name=benchmark_name, task_id=task_id
        )
        cmd = [dsrl_python(dsrl_root), "-u", "-m", "examples.launch_train_sim_variable", *vanilla_argv]

        print(
            f"Vanilla DSRL [{i + 1}/{len(tasks)}]:\n"
            f"  openpi root   -> {openpi_root}\n"
            f"  dsrl_pi0 root -> {dsrl_root}\n"
            f"  task          -> {benchmark_name} id={task_id}\n"
            f"  max_steps     -> {dsrl.max_steps}\n"
            f"  eval_interval -> {dsrl.eval_interval}\n"
            f"  exp_dir       -> {dsrl.exp_dir}",
            flush=True,
        )
        logger.info("Vanilla DSRL command: %s", " ".join(cmd))

        result = subprocess.run(cmd, cwd=str(dsrl_root), env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Vanilla DSRL training exited with code {result.returncode} "
                f"(task {benchmark_name} id={task_id})"
            )


def run_dsrl_vlm_training(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    dsrl: DsrlTrainingConfig,
    steer: VlmSteeringConfig,
    pkg_root: Path,
) -> None:
    """Phase 1: FRS+VLM in libero_evals_openpi. Phases 2–4: DSRL RL (dsrl_pi0).

    Runs each ``task_id`` in ``task_conf`` sequentially (one GPU / IRIS A6000 or L40S).
    """
    if steer.backend == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is required when vlm.backend=gemini for FRS cold-start."
        )

    openpi_root = require_openpi_root()
    repo_root = pkg_root.parent
    dsrl_root = find_dsrl_pi0_root(repo_root)
    tasks = _task_list(cfg)

    rl_wrapper = repo_root / _RL_WRAPPER
    if not rl_wrapper.is_file():
        raise FileNotFoundError(f"RL wrapper not found: {rl_wrapper}")

    cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
    print(
        f"DSRL+VLM: {len(tasks)} task(s) on CUDA_VISIBLE_DEVICES={cuda}",
        flush=True,
    )

    for i, (benchmark_name, task_id) in enumerate(tasks):
        task_cfg = _cfg_for_task(cfg, benchmark_name, task_id)
        print(
            f"\n=== [{i + 1}/{len(tasks)}] FRS cold-start + DSRL: "
            f"{benchmark_name} task_id={task_id} ===",
            flush=True,
        )
        _, buffer_path = run_frs_steering_coldstart(task_cfg, policy, steer, dsrl, pkg_root)
        print(
            "FRS cold-start finished; starting DSRL RL in a fresh subprocess "
            "(phase-1 Pi0 should already be released from GPU).",
            flush=True,
        )

        env = _subprocess_env(
            openpi_root=openpi_root,
            dsrl_root=dsrl_root,
            pkg_root=pkg_root,
            repo_root=repo_root,
        )
        env["CLIP"] = str(dsrl.clip)
        env["FRS_COLDSTART_BUFFER"] = str(buffer_path.resolve())

        rl_argv = build_dsrl_rl_argv(
            task_cfg, policy, dsrl, benchmark_name=benchmark_name, task_id=task_id
        )
        cmd = [
            dsrl_python(dsrl_root),
            "-u",
            str(rl_wrapper),
            "--coldstart_buffer",
            str(buffer_path.resolve()),
            "--dsrl_root",
            str(dsrl_root),
            *rl_argv,
        ]

        reuse_hint = ""
        if dsrl.exp_dir:
            reuse_hint = (
                f"\n  FRS buffer (copy) -> "
                f"{Path(dsrl.exp_dir) / 'frs_coldstart' / f'{benchmark_name}_t{task_id}' / 'coldstart_trajectories.pkl'}"
            )
        print(
            "DSRL after FRS cold-start:\n"
            f"  openpi root       -> {openpi_root}\n"
            f"  dsrl_pi0 root     -> {dsrl_root}\n"
            f"  task              -> {benchmark_name} id={task_id}\n"
            f"  FRS buffer        -> {buffer_path}\n"
            f"{reuse_hint}\n"
            f"  RL max_steps      -> {dsrl.max_steps}\n"
            f"  RL subprocess GPU -> {env.get('CUDA_VISIBLE_DEVICES', '(unset)')}",
            flush=True,
        )
        logger.info("RL command: %s", " ".join(cmd))

        result = subprocess.run(cmd, cwd=str(dsrl_root), env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"DSRL RL training exited with code {result.returncode} "
                f"(task {benchmark_name} id={task_id})"
            )


def run_dsrl_residual_training(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    dsrl: DsrlTrainingConfig,
    pkg_root: Path,
) -> None:
    """Paper residual RL via ``examples.launch_train_residual_libero``."""
    openpi_root = require_openpi_root()
    repo_root = pkg_root.parent
    dsrl_root = find_dsrl_pi0_root(repo_root)
    if not (dsrl_root / _RESIDUAL_LAUNCH_SCRIPT).is_file():
        raise FileNotFoundError(f"Missing residual entrypoint: {dsrl_root / _RESIDUAL_LAUNCH_SCRIPT}")
    tasks = _task_list(cfg)
    env = _subprocess_env(
        openpi_root=openpi_root,
        dsrl_root=dsrl_root,
        pkg_root=pkg_root,
        repo_root=repo_root,
    )
    env["CLIP"] = str(dsrl.clip)
    for i, (benchmark_name, task_id) in enumerate(tasks):
        prefix = cfg.prefix or f"residual_{benchmark_name}_t{task_id}"
        argv = [
            "--task_id", str(task_id),
            "--benchmark_name", benchmark_name,
            "--seed", str(cfg.seed),
            "--prefix", f"{prefix}_t{task_id}",
            "--openpi_config", policy.model_family,
            "--checkpoint_dir", policy.pretrained_checkpoint,
            "--batch_size", str(dsrl.batch_size),
            "--max_steps", str(dsrl.max_steps),
            "--exp_dir", dsrl.exp_dir,
            "--wandb_project", dsrl.wandb_project,
            "--resize_image", str(dsrl.resize_image),
            "--query_freq", str(dsrl.query_freq),
            "--delay", str(dsrl.delay),
            "--start_online_updates", str(dsrl.start_online_updates),
            "--multi_grad_step", str(dsrl.multi_grad_step),
            "--eval_interval", str(dsrl.eval_interval),
            "--eval_episodes", str(dsrl.eval_episodes),
            "--beta", str(dsrl.beta),
            "--tanh_distribution", str(dsrl.tanh_distribution),
            "--std_init_scale", str(dsrl.std_init_scale),
            "--use_entropy", str(dsrl.use_entropy),
            "--action_magnitude", str(dsrl.action_magnitude),
            "--hidden_dims", *[str(d) for d in dsrl.hidden_dims],
        ]
        cmd = [dsrl_python(dsrl_root), "-u", "-m", "examples.launch_train_residual_libero", *argv]
        print(
            f"Residual RL [{i + 1}/{len(tasks)}]: {benchmark_name} id={task_id} "
            f"max_steps={dsrl.max_steps} action_magnitude={dsrl.action_magnitude}",
            flush=True,
        )
        result = subprocess.run(cmd, cwd=str(dsrl_root), env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Residual RL exited with code {result.returncode} "
                f"(task {benchmark_name} id={task_id})"
            )


def run_standard_bc_training(
    cfg: ExperimentConfig,
    policy: ResolvedPolicy,
    dsrl: DsrlTrainingConfig,
    steer: VlmSteeringConfig,
    pkg_root: Path,
) -> None:
    """Collect FRS successes, then train standard BC on the executed action chunks."""
    if steer.backend == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is required to collect FRS successes for standard BC.")
    openpi_root = require_openpi_root()
    repo_root = pkg_root.parent
    dsrl_root = find_dsrl_pi0_root(repo_root)
    if not (dsrl_root / _STANDARD_BC_LAUNCH_SCRIPT).is_file():
        raise FileNotFoundError(f"Missing standard BC entrypoint: {dsrl_root / _STANDARD_BC_LAUNCH_SCRIPT}")
    tasks = _task_list(cfg)
    env = _subprocess_env(
        openpi_root=openpi_root,
        dsrl_root=dsrl_root,
        pkg_root=pkg_root,
        repo_root=repo_root,
    )
    env["CLIP"] = "1"
    for i, (benchmark_name, task_id) in enumerate(tasks):
        task_cfg = _cfg_for_task(cfg, benchmark_name, task_id)
        print(
            f"\n=== [{i + 1}/{len(tasks)}] standard BC collect: {benchmark_name} task_id={task_id} ===",
            flush=True,
        )
        _, buffer_path = run_frs_steering_coldstart(task_cfg, policy, steer, dsrl, pkg_root)
        argv = [
            "--offline_buffer", str(buffer_path.resolve()),
            "--task_id", str(task_id),
            "--benchmark_name", benchmark_name,
            "--seed", str(cfg.seed),
            "--query_freq", str(dsrl.query_freq),
            "--resize_image", str(dsrl.resize_image),
            "--delay", str(dsrl.delay),
            "--batch_size", str(dsrl.batch_size),
            "--bc_max_steps", str(dsrl.bc_max_steps),
            "--eval_episodes", str(dsrl.eval_episodes),
            "--exp_dir", dsrl.exp_dir,
            "--hidden_dims", *[str(d) for d in dsrl.hidden_dims],
        ]
        cmd = [dsrl_python(dsrl_root), "-u", "-m", "examples.launch_train_standard_bc", *argv]
        print(f"Standard BC train/eval: {benchmark_name} id={task_id}", flush=True)
        result = subprocess.run(cmd, cwd=str(dsrl_root), env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Standard BC exited with code {result.returncode} "
                f"(task {benchmark_name} id={task_id})"
            )