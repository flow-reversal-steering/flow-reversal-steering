"""LIBERO observation helpers for client/runtime scripts.

This module intentionally avoids importing heavy training deps (e.g. jax).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from openpi_client import image_tools


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(float(q[3]))) / den


def obs_to_qpos(obs: dict[str, Any], variant: Any) -> np.ndarray:
    if variant.env != "libero":
        raise NotImplementedError(variant.env)
    return np.concatenate(
        (
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            _quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float32)).astype(np.float32),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        )
    )


def obs_to_pi_zero_input(obs: dict[str, Any], variant: Any) -> dict[str, Any]:
    if variant.env != "libero":
        raise NotImplementedError(variant.env)
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))
    return {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": obs_to_qpos(obs, variant),
        "prompt": str(variant.task_description),
    }

