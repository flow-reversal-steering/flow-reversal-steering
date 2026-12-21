"""DrQ-style image augmentations expected by the pixel-SAC update."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _crop_nhwc(rng, images: jnp.ndarray, pad: int = 4) -> jnp.ndarray:
    """Random crop after edge padding. ``images`` is (B, H, W, C)."""
    batch, height, width, _channels = images.shape
    padded = jnp.pad(
        images,
        ((0, 0), (pad, pad), (pad, pad), (0, 0)),
        mode="edge",
    )
    max_offset = 2 * pad
    keys = jax.random.split(rng, batch)
    offsets = jax.vmap(lambda k: jax.random.randint(k, (2,), 0, max_offset + 1))(keys)

    def _one(img, offset):
        y, x = offset[0], offset[1]
        return jax.lax.dynamic_slice(img, (y, x, 0), (height, width, img.shape[-1]))

    return jax.vmap(_one)(padded, offsets)


def batched_random_crop(rng, pixels):
    """Crop a batch of pixel observations, preserving the input rank."""
    pixels = jnp.asarray(pixels)
    squeezed = False
    if pixels.ndim == 5 and pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
        squeezed = True
    if pixels.ndim != 4:
        raise ValueError(f"batched_random_crop expects 4D/5D pixels, got shape {pixels.shape}")
    cropped = _crop_nhwc(rng, pixels)
    if squeezed:
        cropped = cropped[..., None]
    return cropped


def color_transform(rng, image):
    """Random brightness / contrast on a float image in [0, 1]."""
    image = jnp.asarray(image, dtype=jnp.float32)
    rng_b, rng_c = jax.random.split(rng)
    brightness = jax.random.uniform(rng_b, (), minval=-0.1, maxval=0.1)
    contrast = jax.random.uniform(rng_c, (), minval=0.8, maxval=1.2)
    mean = jnp.mean(image, axis=(-3, -2), keepdims=True)
    image = (image - mean) * contrast + mean + brightness
    return jnp.clip(image, 0.0, 1.0)
