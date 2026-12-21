"""In-process OpenPI policy loading."""

from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config

from steerable_rl.serve.env import configure_serve_env


def load_policy(
    config_name: str,
    checkpoint_path: str,
    *,
    device_id: int | None = None,
):
    configure_serve_env()
    pytorch_device = None
    if device_id is not None:
        pytorch_device = f"cuda:{device_id}"
    return _policy_config.create_trained_policy(
        _config.get_config(config_name),
        checkpoint_path,
        pytorch_device=pytorch_device,
    )
