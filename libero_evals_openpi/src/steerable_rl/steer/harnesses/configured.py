"""Config-driven harness: any backend + any registered ``prompt_settings``."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel

import steerable_rl.utils.vlm_utils as vlm_utils
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer.registry import resolve_prompt_settings
from steerable_rl.steer.vlm_client import VlmClient


class ConfiguredPaperHarness(SteeringHarness):
    """``query()`` uses ``cfg.prompt_settings`` and ``VlmClient(cfg)``.

    Prefer :class:`GeminiPaperHarness` / :class:`CosmosHarness` for the fixed
    paper single-prompt examples; use this class when YAML selects the prompt.
    """

    def __init__(
        self,
        cfg: VlmSteeringConfig,
        *,
        client: VlmClient | None = None,
    ):
        self._cfg = cfg
        self._client = client or VlmClient(cfg)
        prompt_settings = resolve_prompt_settings(cfg.prompt_settings)
        self._prompt_fn = prompt_settings["prompt_fn"]
        vlm_output_kwargs = dict(prompt_settings["vlm_output_kwargs"])
        self._vlm_output_model: type[BaseModel] = vlm_utils.build_vlm_output_model(
            has_reasoning=cfg.has_reasoning,
            has_relevant_objects=cfg.has_relevant_objects,
            **vlm_output_kwargs,
        )

    def query(
        self,
        image: Image.Image,
        language: str,
        *,
        pixel_coords: np.ndarray | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> SteeringHint:
        _ = kwargs
        coords = pixel_coords if pixel_coords is not None else (0, 0)
        prompt = self._prompt_fn(
            language,
            coords,
            image_annotations=self._cfg.image_annotations,
            has_reasoning=self._cfg.has_reasoning,
            has_relevant_objects=self._cfg.has_relevant_objects,
        )
        raw: dict[str, Any] = self._client.query(
            image, prompt, output_model=self._vlm_output_model
        )
        fine = bool(raw.get("fine", False))
        out_coords = np.asarray(raw.get("coords", [0, 0, 0]), dtype=np.float64).reshape(3)
        if fine:
            out_coords = np.zeros(3, dtype=np.float64)
        return SteeringHint(
            fine=fine,
            coords=out_coords,
            motion_amount=raw.get("motion_amount"),
            raw=raw,
            prompt=prompt,
            image=image,
        )
