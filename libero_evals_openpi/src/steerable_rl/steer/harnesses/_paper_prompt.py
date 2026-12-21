"""Paper single-prompt used for Gemini (and Cosmos) FRS steering.

Matches ``andy_prompt_hint_action_amount_transfer`` — the transfer prompt from
Tang et al., *Improving Robotic Generalist Policies via Flow Reversal Steering*.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel

import steerable_rl.utils.vlm_utils as vlm_utils
from steerable_rl.steer.harness import SteeringHint
from steerable_rl.steer.vlm_client import VlmClient


PAPER_PROMPT_NAME = "andy_prompt_hint_action_amount_transfer"

_OUTPUT_MODEL: type[BaseModel] = vlm_utils.build_vlm_output_model(
    has_reasoning=True,
    has_relevant_objects=False,
    is_vector_output=True,
    motion_amounts=["less", "more"],
)


def build_paper_prompt(
    language: str,
    pixel_coords: np.ndarray | tuple[float, float] | None = None,
) -> str:
    """Single paper prompt string (gripper + plumb-line / transfer hints)."""
    coords = pixel_coords if pixel_coords is not None else (0, 0)
    return vlm_utils.andy_prompt_hint_action_amount_transfer(
        language,
        coords,
        image_annotations="plumb_line",
        has_reasoning=True,
        has_relevant_objects=False,
    )


def paper_output_model() -> type[BaseModel]:
    return _OUTPUT_MODEL


def query_paper_vlm(
    client: VlmClient,
    image: Image.Image,
    language: str,
    *,
    pixel_coords: np.ndarray | tuple[float, float] | None = None,
) -> SteeringHint:
    """Shared query path for paper-prompt harnesses (Gemini / Cosmos / …)."""
    prompt = build_paper_prompt(language, pixel_coords)
    raw: dict[str, Any] = client.query(image, prompt, output_model=_OUTPUT_MODEL)
    fine = bool(raw.get("fine", False))
    coords = np.asarray(raw.get("coords", [0, 0, 0]), dtype=np.float64).reshape(3)
    if fine:
        coords = np.zeros(3, dtype=np.float64)
    return SteeringHint(
        fine=fine,
        coords=coords,
        motion_amount=raw.get("motion_amount"),
        raw=raw,
        prompt=prompt,
        image=image,
    )
