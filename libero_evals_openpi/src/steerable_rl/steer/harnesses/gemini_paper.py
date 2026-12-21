"""Gemini ER 2 harness with the paper single prompt (FRS zero-shot).

Example::

    from steerable_rl.steer.harnesses import GeminiPaperHarness
    from steerable_rl.steer import frs

    harness = GeminiPaperHarness()
    hint = harness.query(annotated_image, task_language)
    if hint.fine:
        noises = rng.normal(size=(1, H, 32))
    else:
        expert = harness.decode_action(hint, policy, action_horizon=H)
        noises = frs.reverse_infer_noises(policy, obs, expert[..., :7], frs_cfg)
    actions = frs.denoise_with_noise(policy, obs, noises, frs_cfg, rng=rng)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer.harnesses._paper_prompt import query_paper_vlm
from steerable_rl.steer.vlm_client import VlmClient


class GeminiPaperHarness(SteeringHarness):
    """Paper FRS prompt + Gemini Robotics ER 2 (``gemini-robotics-er-2-preview``)."""

    def __init__(
        self,
        *,
        client: VlmClient | None = None,
        gemini_model: str = "gemini-robotics-er-2-preview",
        thinking_level: str = "minimal",
    ):
        cfg = VlmSteeringConfig.from_dict(
            {
                "model_preset": "gemini_er2",
                "gemini_model": gemini_model,
                "thinking_level": thinking_level,
                "prompt_settings": "andy_prompt_hint_action_amount_transfer",
            }
        )
        self._client = client or VlmClient(cfg)

    def query(
        self,
        image: Image.Image,
        language: str,
        *,
        pixel_coords: np.ndarray | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> SteeringHint:
        _ = kwargs
        return query_paper_vlm(
            self._client, image, language, pixel_coords=pixel_coords
        )
