#!/usr/bin/env python3
"""DSRL phases 2–4 only: load FRS cold-start buffer, then RL (no dsrl_pi0 VLM steering).

Invoked by ``steerable_rl.dsrl.launch`` after Phase 1 FRS collection in libero_evals_openpi.
Expects ``FRS_COLDSTART_BUFFER`` to point at a pickle from ``frs_collect.run_frs_steering_coldstart``.
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
import tempfile
from functools import partial
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _setup_paths(dsrl_root: Path) -> Path:
    repo = _repo_root()
    pkg = _pkg_root()
    openpi_root = os.environ.get("OPENPI_ROOT", "").strip()
    if not openpi_root:
        raise RuntimeError("OPENPI_ROOT must be set")
    openpi_root = Path(openpi_root).resolve()
    for p in (str(repo), str(pkg / "src"), str(openpi_root), str(dsrl_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return openpi_root


def _inject_coldstart(coldstart_path: Path, load_mode: str):
    from steerable_rl.dsrl.replay import add_traj_to_buffer, transform_trajectories_for_coldstart_load

    with open(coldstart_path, "rb") as f:
        payload = pickle.load(f)
    trajectories = transform_trajectories_for_coldstart_load(
        payload["trajectories"], payload, load_mode
    )
    print(
        f"[FRS cold-start inject] load_mode={load_mode!r} "
        f"pickle_format={payload.get('pickle_format', 'v1')!r} "
        f"action_horizon={payload.get('action_horizon')}",
        flush=True,
    )

    import examples.vlm_steering.training.train_utils_with_vlm_steering as tu

    def _load_steering_stage(
        variant,
        agent,
        env,
        agent_dp,
        online_replay_buffer,
        success_replay_buffer,
        target_successes: int,
        *,
        wait: int = 0,
        max_trajs=None,
        wandb_logger=None,
        render: bool = False,
    ):
        del agent, env, agent_dp, wait, max_trajs, wandb_logger, render, target_successes
        omit_fail = bool(int(variant.get("phase1_omit_failures_from_rl_buffer", 0)))
        n_succ = 0
        total_env_steps = 0
        for traj in trajectories:
            if traj["is_success"]:
                add_traj_to_buffer(variant, traj, online_replay_buffer)
                add_traj_to_buffer(variant, traj, success_replay_buffer)
                n_succ += 1
            elif not omit_fail:
                add_traj_to_buffer(variant, traj, online_replay_buffer)
            total_env_steps += int(traj.get("env_steps", 0))
        print(
            f"[FRS cold-start inject] loaded {len(trajectories)} trajectories "
            f"({n_succ} successes) into replay buffers"
        )
        return n_succ, len(trajectories), total_env_steps

    tu.run_steering_stage = _load_steering_stage


def main() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--coldstart_buffer", type=Path, required=True)
    parser.add_argument("--dsrl_root", type=Path, required=True)
    parser.add_argument(
        "--coldstart_load_mode",
        default="as_saved",
        choices=["as_saved", "first", "repeat7"],
        help="repeat7: inject (1,7) from actions_post_tx_full/noises_full t=0 (assert == mean).",
    )
    args, remaining = parser.parse_known_args()

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(h)

    os.environ["FRS_COLDSTART_BUFFER"] = str(args.coldstart_buffer.resolve())
    _setup_paths(args.dsrl_root.resolve())
    _inject_coldstart(args.coldstart_buffer.resolve(), args.coldstart_load_mode)

    launch_argv = list(remaining)
    # action shapes match injected transitions (e.g. repeat7 -> (1, 7) not (1, 32)).
    launch_argv = list(remaining)
    launch_argv.extend(["--coldstart_load_mode", args.coldstart_load_mode])
    launch_script_path = args.dsrl_root / "examples/vlm_steering/training/launch_train_with_vlm_steering.py"
    sys.argv = [str(launch_script_path), *launch_argv]
    with open(launch_script_path, encoding="utf-8") as f:
        code = compile(f.read(), str(launch_script_path), "exec")
    globals_dict = {"__name__": "__main__", "__file__": str(launch_script_path)}
    exec(code, globals_dict)


if __name__ == "__main__":
    main()
