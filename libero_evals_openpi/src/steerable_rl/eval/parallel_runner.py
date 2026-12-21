"""Spawn multiple launcher subprocesses to evaluate disjoint task subsets in parallel."""

from __future__ import annotations

import dataclasses
import logging
import os
import subprocess
import sys
from pathlib import Path

import yaml
from libero.libero import benchmark

from steerable_rl.eval.base_runner import _split_task_ids
from steerable_rl.eval.config import ExperimentConfig
from steerable_rl.eval.run_paths import RUN_SESSION_ENV, build_run_session_id

logger = logging.getLogger(__name__)


def _yaml_scalar(value) -> str:
    return yaml.dump(value, default_flow_style=True).strip()


def _filtered_cli_override_pairs(pairs: list[str]) -> list[str]:
    """Strip keys the parent uses for partitioning so workers get a clean merged config."""
    skip_exact = frozenset({"parallel_processes", "parallel_worker_index", "parallel_id"})
    out: list[str] = []
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid override {pair!r}; expected key=value")
        key, _ = pair.split("=", 1)
        if key in skip_exact:
            continue
        if key.startswith("task_conf.") and key.endswith(".task_ids"):
            continue
        out.append(pair)
    return out


def _partition_round_robin(ids: list[int], n: int) -> list[list[int]]:
    if n <= 0:
        raise ValueError("parallel_processes must be positive")
    buckets: list[list[int]] = [[] for _ in range(n)]
    for i, t in enumerate(ids):
        buckets[i % n].append(t)
    return buckets


def _effective_single_process_cfg(cfg: ExperimentConfig) -> ExperimentConfig:
    return dataclasses.replace(cfg, parallel_processes=0, parallel_id=0)


def run_eval_parallel_workers(
    cfg: ExperimentConfig,
    pkg_root: Path,
    *,
    cli_override_pairs: list[str] | None = None,
) -> None:
    """Shard ``task_conf.*.task_ids`` across ``parallel_processes`` launcher subprocesses.

    Supports ``type: base`` and ``type: vlm_eval``. Workers share one
    ``LIBERO_EVAL_RUN_SESSION_ID`` so rollouts/logs land in the same session folder.
    """
    if cfg.conf_path is None:
        raise ValueError(
            "parallel_processes > 1 requires conf_path (run via libero_evals_openpi/launcher/run_eval.py)."
        )
    if cfg.parallel_processes <= 1:
        raise ValueError("run_eval_parallel_workers requires parallel_processes > 1")
    if cfg.type not in ("base", "vlm_eval"):
        raise ValueError(
            f"parallel_processes > 1 is only implemented for type=base|vlm_eval; got {cfg.type!r}"
        )

    n_workers = cfg.parallel_processes
    benchmark_dict = benchmark.get_benchmark_dict()
    base = _effective_single_process_cfg(cfg)

    per_bench: dict[str, list[list[int]]] = {}
    for bench, spec in cfg.task_conf.items():
        if bench not in benchmark_dict:
            raise KeyError(f"Unknown benchmark {bench!r}. Available: {sorted(benchmark_dict)}")
        n_tasks = benchmark_dict[bench]().n_tasks
        ids = _split_task_ids(base, n_tasks, spec)
        per_bench[bench] = _partition_round_robin(ids, n_workers)

    active_workers = [
        w
        for w in range(n_workers)
        if any(len(per_bench[b][w]) > 0 for b in cfg.task_conf)
    ]
    if not active_workers:
        raise ValueError("No tasks after split/partition — nothing to run.")

    repo_root = pkg_root.parent.resolve()
    run_eval_py = (pkg_root / "launcher" / "run_eval.py").resolve()
    if not run_eval_py.is_file():
        raise FileNotFoundError(run_eval_py)

    session_id = build_run_session_id(cfg)
    if not cfg.headless:
        logger.warning(
            "parallel_processes=%s with headless=false: each worker may open its own debug window.",
            cfg.parallel_processes,
        )

    parent_pairs = cli_override_pairs or []
    base_pairs = _filtered_cli_override_pairs(parent_pairs)

    partition_preview = {
        w: {b: per_bench[b][w] for b in cfg.task_conf}
        for w in active_workers
    }
    logger.info(
        "Parallel eval type=%s session_id=%s spawning %s workers partition=%s",
        cfg.type,
        session_id,
        len(active_workers),
        partition_preview,
    )
    print(
        f"\nParallel eval: type={cfg.type} session_id={session_id}\n"
        f"  workers: {len(active_workers)} indices {active_workers}\n"
        f"  task partition: {partition_preview}\n"
        f"  output: rollouts/logs under .../outputs/rollouts/{session_id}/ "
        f"and .../logs/{session_id}/\n"
        f"  tip: with N workers on one GPU, try "
        f"XLA_PYTHON_CLIENT_MEM_FRACTION≈{0.85 / max(n_workers, 1):.2f} "
        f"and XLA_PYTHON_CLIENT_PREALLOCATE=false\n",
        flush=True,
    )

    processes: list[tuple[int, subprocess.Popen]] = []
    env_base = os.environ.copy()
    for w in active_workers:
        child_pairs = list(base_pairs)
        child_pairs.append(f"parallel_processes={_yaml_scalar(0)}")
        child_pairs.append(f"parallel_id={_yaml_scalar(0)}")
        child_pairs.append(f"parallel_worker_index={_yaml_scalar(w)}")
        for bench in cfg.task_conf:
            task_ids = per_bench[bench][w]
            child_pairs.append(
                f"task_conf.{bench}.task_ids={_yaml_scalar(task_ids)}",
            )

        cmd: list[str] = [
            sys.executable,
            str(run_eval_py),
            "--conf",
            str(cfg.conf_path.resolve()),
            "--override",
            *child_pairs,
        ]
        env = dict(env_base)
        env[RUN_SESSION_ENV] = session_id
        counts = {b: len(per_bench[b][w]) for b in cfg.task_conf}
        logger.info("spawn worker_index=%s task_counts=%s", w, counts)
        print(f"  spawn worker {w}: tasks={counts}", flush=True)
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=str(repo_root),
        )
        processes.append((w, proc))

    exit_by_worker: dict[int, int | None] = {}
    failures: dict[int, int | None] = {}
    for w, proc in processes:
        code = proc.wait()
        exit_by_worker[w] = code
        if code != 0:
            failures[w] = code

    if failures:
        raise RuntimeError(
            f"One or more parallel workers exited non-zero "
            f"(session_id={session_id}): {exit_by_worker}",
        )

    logger.info("All workers finished OK (session_id=%s) exit_codes=%s", session_id, exit_by_worker)
    print(
        f"Parallel eval completed session_id={session_id} "
        f"workers={sorted(exit_by_worker.keys())}\n"
        f"  Per-task success rates are in each worker log under "
        f"outputs/logs/{session_id}/",
        flush=True,
    )


# Back-compat alias used by older call sites / docs.
run_base_eval_parallel_workers = run_eval_parallel_workers
