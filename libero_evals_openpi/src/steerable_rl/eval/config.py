"""Experiment configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from steerable_rl.dsrl.config import DsrlTrainingConfig

import yaml

from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy, resolve_policy
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.expert_config import ExpertSteeringConfig


@dataclass
class TaskSuiteConf:
    task_ids: list[int] | None = None


@dataclass
class ExperimentConfig:
    type: Literal[
        "base",
        "expert",
        "vlm_eval",
        "dsrl_vlm",
        "dsrl_vanilla",
        "dsrl_residual",
        "standard_bc",
    ]
    base_policy: str
    expert_policy: str | None
    task_conf: dict[str, TaskSuiteConf]
    # Set by load_experiment_config; required for parallel_processes > 1 orchestration.
    conf_path: Path | None = None
    # Set on subprocess workers so log filenames stay unique within a shared session.
    parallel_worker_index: int | None = None
    debug: bool = False
    headless: bool = True
    chunk_steps: int = 5
    num_steps_wait: int = 10
    resize_size: int = 224
    delay_steps: int | list[int] = 0
    split: int = 0
    total_splits: int = 1
    parallel_processes: int = 0
    parallel_id: int = 0
    seed: int = 0
    use_init_states: bool = True
    save_all_images: bool = False
    prefix: str = ""
    run_id_note: str | None = None
    max_steps: int | None = None
    output_dir: str = "outputs"
    # None in YAML means: 3 if debug else 50. Explicit value always wins.
    num_trials_per_task: int = 50
    vlm: dict[str, Any] = field(default_factory=dict)
    expert: dict[str, Any] = field(default_factory=dict)
    dsrl: dict[str, Any] = field(default_factory=dict)

    def resolve_vlm_steering(self) -> VlmSteeringConfig:
        return VlmSteeringConfig.from_dict(self.vlm)

    def resolve_expert_steering(self) -> ExpertSteeringConfig:
        return ExpertSteeringConfig.from_dict(self.expert)

    def resolve_dsrl_training(self) -> DsrlTrainingConfig:
        from steerable_rl.dsrl.config import DsrlTrainingConfig

        return DsrlTrainingConfig.from_dict(self.dsrl)

    @property
    def benchmark_names(self) -> list[str]:
        return list(self.task_conf.keys())

    def resolve_base_policy(self) -> ResolvedPolicy:
        policy = resolve_policy(self.base_policy)
        if policy is None:
            raise ValueError("base_policy is required")
        return policy

    def resolve_expert_policy(self) -> ResolvedPolicy | None:
        return resolve_policy(self.expert_policy)


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _parse_task_conf(raw: dict) -> dict[str, TaskSuiteConf]:
    out: dict[str, TaskSuiteConf] = {}
    for benchmark, spec in raw.items():
        if isinstance(spec, dict):
            task_ids = spec.get("task_ids")
        else:
            task_ids = spec
        out[benchmark] = TaskSuiteConf(task_ids=task_ids)
    return out


def _pkg_root_from_conf(conf_path: Path) -> Path:
    for parent in conf_path.resolve().parents:
        if (parent / "checkpoint_map.json").is_file():
            return parent
    raise FileNotFoundError(
        f"Could not find libero_evals_openpi package root (checkpoint_map.json) from {conf_path}"
    )


def load_experiment_config(
    conf_path: Path,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    pkg_root = _pkg_root_from_conf(conf_path)
    defaults_path = pkg_root / "conf" / "_defaults.yaml"
    with open(defaults_path) as f:
        data = yaml.safe_load(f) or {}
    conf_path = conf_path.resolve()
    if conf_path.parent.name == "dsrl":
        dsrl_defaults_path = pkg_root / "conf" / "dsrl" / "_dsrl_defaults.yaml"
        if dsrl_defaults_path.is_file():
            with open(dsrl_defaults_path) as f:
                data = _deep_merge(data, yaml.safe_load(f) or {})
    with open(conf_path) as f:
        data = _deep_merge(data, yaml.safe_load(f) or {})
    if overrides:
        data = _deep_merge(data, overrides)

    if data.get("num_trials_per_task") is not None:
        num_trials = int(data["num_trials_per_task"])
    elif data.get("debug"):
        num_trials = 3
    else:
        num_trials = 50

    return ExperimentConfig(
        type=data["type"],
        base_policy=data["base_policy"],
        expert_policy=data.get("expert_policy"),
        task_conf=_parse_task_conf(data.get("task_conf", {})),
        conf_path=conf_path.resolve(),
        parallel_worker_index=int(data["parallel_worker_index"])
        if data.get("parallel_worker_index") is not None
        else None,
        debug=bool(data.get("debug", False)),
        headless=bool(data.get("headless", True)),
        chunk_steps=int(data.get("chunk_steps", 5)),
        num_steps_wait=int(data.get("num_steps_wait", 10)),
        resize_size=int(data.get("resize_size", 224)),
        delay_steps=data.get("delay_steps", 0),
        split=int(data.get("split", 0)),
        total_splits=int(data.get("total_splits", 1)),
        parallel_processes=int(data.get("parallel_processes", 0)),
        parallel_id=int(data.get("parallel_id", 0)),
        seed=int(data.get("seed", 0)),
        use_init_states=bool(data.get("use_init_states", True)),
        save_all_images=bool(data.get("save_all_images", False)),
        prefix=str(data.get("prefix", "")),
        run_id_note=data.get("run_id_note"),
        max_steps=data.get("max_steps"),
        output_dir=str(data.get("output_dir", "outputs")),
        num_trials_per_task=num_trials,
        vlm=dict(data.get("vlm", {})),
        expert=dict(data.get("expert", {})),
        dsrl=dict(data.get("dsrl", {})),
    )
