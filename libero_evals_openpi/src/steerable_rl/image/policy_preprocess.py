"""Policy and visualization image preprocessing (ported from libero_evals_minimal)."""

import numpy as np

import steerable_rl.utils.image_tools as image_tools


def preprocess_policy_images(
    img: np.ndarray,
    wrist_img: np.ndarray,
    resize_size: int,
    flip_horizontally: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flip, resize, and concatenate images for policy input and visualization."""
    img = np.ascontiguousarray(img.copy()[::-1])
    wrist_img = np.ascontiguousarray(wrist_img.copy()[::-1])

    if flip_horizontally:
        img = img[:, ::-1]
        wrist_img = wrist_img[:, ::-1]

    vis_img = np.concatenate([img, wrist_img], axis=1)
    img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, resize_size, resize_size)
    )
    wrist_img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
    )
    return img, wrist_img, vis_img
