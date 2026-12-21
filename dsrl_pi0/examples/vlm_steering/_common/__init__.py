"""
Shared VLM image pipeline used by every client of the task58 shell scripts:

* ``scripts/displayed_steering_libero.py``  (``run_displayed_task58.sh``)
* ``scripts/interactive_steering_libero.py`` (``run_interactive_task58.sh``)
* ``train_utils_sim_variable_vlm_steering.py`` via ``launch_train_sim_variable`` (``run_task58_training.sh``)

``obs_to_vlm_input`` is defined in ``image_pipeline`` (VLM steering owns LIBERO/Pi0 224×224 preprocessing).
``train_utils_sim_variable.obs_to_vlm_rgb`` delegates there. Preview uses the same tensor after the client JPEG round-trip.
"""
from __future__ import annotations

__all__ = [
    "VLM_JPEG_QUALITY",
    "args_from_cfg",
    "compose_vlm_steering_cfg",
    "obs_to_vlm_input",
    "obs_to_vlm_wrist_input",
    "print_final_merged_run_config_yaml",
    "rgb_after_vlm_jpeg_pipeline",
]

from .cfg_resolver import args_from_cfg, compose_vlm_steering_cfg
from .image_pipeline import (
    VLM_JPEG_QUALITY,
    obs_to_vlm_input,
    obs_to_vlm_wrist_input,
    rgb_after_vlm_jpeg_pipeline,
)
from .run_config_dump import print_final_merged_run_config_yaml
