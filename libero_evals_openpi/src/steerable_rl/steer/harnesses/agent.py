"""Agent-authored FRS harness.

This is a separate prompting/backend path from the paper Gemini/Cosmos harnesses.
It still emits the same SteeringHint contract so FRS can reverse and denoise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

import steerable_rl.utils.vlm_utils as vlm_utils
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer.vlm_client import VlmClient

_OUTPUT_MODEL = vlm_utils.build_vlm_output_model(
    has_reasoning=True,
    has_relevant_objects=False,
    is_vector_output=True,
    motion_amounts=["less", "more"],
)


def build_agent_prompt(
    language: str,
    pixel_coords: np.ndarray | tuple[float, float] | None = None,
) -> str:
    """Compact agent prompt: identify the next subgoal, then emit a coarse FRS hint."""
    coords = pixel_coords if pixel_coords is not None else (0, 0)
    x_px = int(round(float(coords[0])))
    y_px = int(round(float(coords[1])))
    return f"""You are steering a robot gripper to finish this task: {language}

The image is the third-person camera. The gripper is marked near pixel (x={x_px}, y={y_px}).
A blue vertical line drops from the gripper to the table; use it only as a depth cue.

Decide the immediate next subgoal, then output one JSON object:
- reasoning: one sentence naming the next object/place and why
- fine: true if the gripper is already close enough to grasp, place, or make a small contact motion
- coords: [x, y, z] each in {{-1, 0, 1}}
    x: -1 farther from camera, +1 closer to camera
    y: -1 image left, +1 image right
    z: -1 down, +1 up
- motion_amount: "more" if the gripper is still far from the next target, else "less"

If fine is true, set coords to [0, 0, 0]. Prefer coarse motion only when the gripper is clearly not yet at the next object or placement site.
"""


class AgentHarness(SteeringHarness):
    """Custom harness with an agent-written prompt on an OpenAI-compatible VLM."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        openai_model: str = "nvidia/Cosmos3-Nano",
        client: VlmClient | None = None,
    ):
        cfg = VlmSteeringConfig.from_dict(
            {
                "backend": "openai_compatible",
                "openai_base_url": base_url,
                "openai_model": openai_model,
                "prompt_settings": "andy_prompt_hint_action_amount_transfer",
            }
        )
        self._client = client or VlmClient(cfg)
        self.openai_model = openai_model

    def query(
        self,
        image: Image.Image,
        language: str,
        *,
        pixel_coords: np.ndarray | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> SteeringHint:
        _ = kwargs
        prompt = build_agent_prompt(language, pixel_coords)
        raw: dict[str, Any] = self._client.query(
            image, prompt, output_model=_OUTPUT_MODEL
        )
        fine = bool(raw.get("fine", False))
        coords = np.asarray(raw.get("coords", [0, 0, 0]), dtype=np.float64).reshape(3)
        if fine:
            coords = np.zeros(3, dtype=np.float64)
        motion_amount = raw.get("motion_amount")
        if motion_amount not in ("less", "more"):
            motion_amount = "less" if fine else "more"
        return SteeringHint(
            fine=fine,
            coords=coords,
            motion_amount=motion_amount,
            raw=raw,
            prompt=prompt,
            image=image,
        )
