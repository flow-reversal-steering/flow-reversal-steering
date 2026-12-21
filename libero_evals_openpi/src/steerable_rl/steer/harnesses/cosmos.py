"""Cosmos Reasoner harness with the same paper single prompt (local vLLM).

Serve the Reasoner first::

    bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3
    # or: bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos_reason2_8b

Example::

    from steerable_rl.steer.harnesses import CosmosHarness
    from steerable_rl.steer import frs

    harness = CosmosHarness(preset="cosmos3")
    hint = harness.query(annotated_image, task_language)
    expert = harness.decode_action(hint, policy, action_horizon=H)
    noises = frs.reverse_infer_noises(policy, obs, expert[..., :7], frs_cfg)
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from PIL import Image

from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer.harnesses._paper_prompt import query_paper_vlm
from steerable_rl.steer.vlm_client import VlmClient

CosmosPreset = Literal["cosmos3", "cosmos_reason2_8b"]


class CosmosHarness(SteeringHarness):
    """Paper FRS prompt + local Cosmos via OpenAI-compatible vLLM."""

    def __init__(
        self,
        *,
        preset: CosmosPreset = "cosmos3",
        base_url: str = "http://127.0.0.1:8000/v1",
        client: VlmClient | None = None,
    ):
        if preset not in ("cosmos3", "cosmos_reason2_8b"):
            raise ValueError(
                f"Unknown Cosmos preset {preset!r}; use 'cosmos3' or 'cosmos_reason2_8b'"
            )
        cfg = VlmSteeringConfig.from_dict(
            {
                "model_preset": preset,
                "openai_base_url": base_url,
                "prompt_settings": "andy_prompt_hint_action_amount_transfer",
            }
        )
        self._client = client or VlmClient(cfg)
        self.preset = preset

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
