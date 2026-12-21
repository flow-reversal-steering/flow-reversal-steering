"""VLM query image annotations (upstream: plumb line on agentview)."""

from __future__ import annotations

from PIL import Image, ImageDraw

import steerable_rl.utils.vlm_utils as vlm_utils


def annotate_expert_image(
    rgb: Image.Image,
    *,
    eef_pos,
    camera_transform_matrix,
    env,
    annotation: str = "plumb_line",
    line_alpha: float = 0.42,
) -> Image.Image:
    """Return an RGB PIL image with steering hints drawn for the VLM."""
    if annotation != "plumb_line":
        raise NotImplementedError(f"Unsupported image_annotations: {annotation!r}")

    pixel_coords = vlm_utils.project_to_pixels(eef_pos, camera_transform_matrix)
    table_point_pixel = vlm_utils.table_point_to_pixels(
        eef_pos, camera_transform_matrix, env
    )

    expert_img = rgb.convert("RGBA")
    overlay = Image.new("RGBA", expert_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.line(
        (
            pixel_coords[0],
            pixel_coords[1],
            pixel_coords[0],
            table_point_pixel[1],
        ),
        fill=(40, 120, 255, int(255 * line_alpha)),
        width=4,
    )
    return Image.alpha_composite(expert_img, overlay).convert("RGB")
