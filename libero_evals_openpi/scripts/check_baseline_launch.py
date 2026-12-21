#!/usr/bin/env python3
"""Validate that a baseline conf can be launched. Does not start eval or training."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _setup_paths() -> None:
    repo = _repo_root()
    pkg = repo / "libero_evals_openpi"
    for path in (repo, repo / "src", pkg / "src", repo / "third_party" / "libero", repo / "dsrl_pi0"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _parse_override_pairs(pairs: list[str]) -> dict:
    import yaml

    result: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid override {pair!r}; expected key=value")
        key, raw = pair.split("=", 1)
        value = yaml.safe_load(raw)
        parts = key.split(".")
        cursor = result
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return result


def _checkpoint_ready(path: str) -> Path:
    from openpi.shared import download

    resolved = Path(download.maybe_download(path))
    if not ((resolved / "params").exists() or (resolved / "model.safetensors").is_file()):
        raise FileNotFoundError(f"Checkpoint has no params/: {resolved}")
    return resolved


def _check_trainer(method: str) -> None:
    dsrl_python = _repo_root() / "dsrl_pi0" / ".venv" / "bin" / "python"
    if not dsrl_python.is_file():
        raise FileNotFoundError(f"DSRL interpreter missing: {dsrl_python}")
    scripts = {
        "dsbc": "examples/vlm_steering/training/launch_train_with_vlm_steering.py",
        "dsrl_frs": "examples/vlm_steering/training/launch_train_with_vlm_steering.py",
        "standard_bc": "examples/launch_train_standard_bc.py",
        "dsrl_vanilla": "examples/launch_train_sim_variable.py",
        "robometer": "examples/launch_train_sim_variable.py",
        "residual": "examples/launch_train_residual_libero.py",
    }
    script = scripts.get(method)
    if script is None:
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(_repo_root() / "src"),
            str(_repo_root() / "third_party" / "libero"),
            str(_repo_root()),
            str(_repo_root() / "dsrl_pi0"),
            str(_repo_root() / "libero_evals_openpi" / "src"),
            env.get("PYTHONPATH", ""),
        ]
    )
    subprocess.run(
        [str(dsrl_python), str(_repo_root() / "dsrl_pi0" / script), "--help"],
        cwd=str(_repo_root() / "dsrl_pi0"),
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if method == "robometer":
        subprocess.run(
            [str(dsrl_python), "-c", "import examples.train_utils_sim_variable_robometer_reward"],
            cwd=str(_repo_root() / "dsrl_pi0"),
            env=env,
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--override", action="append", nargs="+", default=[])
    args = parser.parse_args()

    _setup_paths()
    from steerable_rl.eval.checkpoint_resolver import require_openpi_root
    from steerable_rl.eval.config import load_experiment_config

    require_openpi_root()
    override_pairs = [pair for group in (args.override or []) for pair in group]
    overrides = _parse_override_pairs(override_pairs) if override_pairs else None
    cfg = load_experiment_config(args.conf.resolve(), overrides=overrides)
    policy = cfg.resolve_base_policy()
    checkpoint = _checkpoint_ready(policy.pretrained_checkpoint)

    task_bits = []
    for bench, spec in cfg.task_conf.items():
        n = "all" if spec.task_ids is None else str(len(spec.task_ids))
        task_bits.append(f"{bench}:{n}")

    if cfg.type == "vlm_eval":
        steer = cfg.resolve_vlm_steering()
        if args.method == "direct" and not steer.execute_steering_actions:
            raise RuntimeError("direct baseline did not set execute_steering_actions")
        if args.method in ("partial_noise", "sample_and_rank") and steer.steering_method != args.method:
            raise RuntimeError(f"{args.method} steering_method was not applied")
        if args.method == "frs" and steer.steering_method != "frs":
            raise RuntimeError("frs baseline steering_method changed")

    _check_trainer(args.method)
    print(
        f"CHECK ok method={args.method} type={cfg.type} tasks={' '.join(task_bits)} "
        f"trials={cfg.num_trials_per_task} checkpoint={checkpoint}"
    )


if __name__ == "__main__":
    main()
