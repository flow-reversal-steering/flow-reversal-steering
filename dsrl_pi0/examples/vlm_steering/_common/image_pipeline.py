"""
VLM-facing RGB preprocessing (224×224, Pi0-aligned LIBERO flips).

**Owned by VLM steering.** ``examples.train_utils_sim_variable.obs_to_vlm_rgb`` delegates here
so DSRL training and Pi0 stay aligned without duplicating this logic elsewhere.
"""
from __future__ import annotations

import io

import numpy as np
from openpi_client import image_tools

__all__ = [
    "VLM_JPEG_QUALITY",
    "obs_to_vlm_input",
    "obs_to_vlm_wrist_input",
    "rgb_after_vlm_jpeg_pipeline",
]


VLM_JPEG_QUALITY = 85


def obs_to_vlm_input(obs, variant) -> np.ndarray:
    """uint8 (H, W, 3) RGB for VLM / preview; same spatial path as Pi0 main camera (not SAC ``obs_to_img``)."""
    if variant.env == "libero":
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    if variant.env == "aloha_cube":
        img = np.ascontiguousarray(obs["pixels"]["top"])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    raise NotImplementedError(variant.env)


def obs_to_vlm_wrist_input(obs, variant) -> np.ndarray:
    """LIBERO eye-in-hand camera, same 224×224 + flips as training (``robot0_eye_in_hand_image``)."""
    if variant.env == "libero":
        if "robot0_eye_in_hand_image" not in obs:
            raise KeyError("obs missing robot0_eye_in_hand_image (wrist camera)")
        img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    if variant.env == "aloha_cube":
        raise NotImplementedError("obs_to_vlm_wrist_input for aloha_cube")
    raise NotImplementedError(variant.env)


def rgb_after_vlm_jpeg_pipeline(
    rgb_uint8: np.ndarray, jpeg_quality: int = VLM_JPEG_QUALITY
) -> np.ndarray:
    """JPEG encode/decode at ``jpeg_quality`` (matches OpenAI/Gemini client wire format)."""
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
