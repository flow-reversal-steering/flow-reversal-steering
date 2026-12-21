from steerable_rl.eval.config import ExperimentConfig, load_experiment_config
from steerable_rl.eval.checkpoint_resolver import OpenPIRootError, require_openpi_root

__all__ = [
    "ExperimentConfig",
    "load_experiment_config",
    "run_experiment",
    "require_openpi_root",
    "OpenPIRootError",
]


def run_experiment(*args, **kwargs):
    from steerable_rl.eval.registry import run_experiment as _run_experiment

    return _run_experiment(*args, **kwargs)
