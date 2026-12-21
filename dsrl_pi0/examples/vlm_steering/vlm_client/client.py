"""
Unified VLM steering queries: Gemini (Vertex / AI Studio), OpenAI-compatible (vLLM, Qwen, etc.).

Uses only modules under ``vlm_steering.vlm_client``. Legacy DSRL/eval code may still call
``examples.vlm_steering_core.query_vlm_direction`` (original prompt).
"""
from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np

from .gemini_direction_query import (
    query_direction_steering_gemini,
    query_two_axis_steering_gemini,
)
from .openai_direction_query import (
    query_direction_steering_openai,
    query_two_axis_steering_openai,
)

EndpointName = Literal["gemini", "openai_compatible"]
SteeringPromptName = Literal[
    "planar",
    "two_axis",
    "verb_coords",
    "verb_coords_one_stage",
]


def query_steering_raw_text(
    image: np.ndarray,
    endpoint: EndpointName,
    *,
    steering_prompt: SteeringPromptName = "planar",
    task_description: Optional[str] = None,
    # OpenAI-compatible
    host: str = "localhost",
    port: int = 8000,
    model: str = "Qwen/Qwen3-VL-8B-Instruct",
    timeout: float = 15.0,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
    min_p: float = 0.0,
    # Gemini
    gemini_model: str = "gemini-2.5-flash",
    gemini_timeout: float = 120.0,
    thinking_budget: int = 1024,
    max_output_tokens: int = 2048,
) -> str:
    """
    Return raw model text for a steering prompt.

    ``steering_prompt``: ``planar``, ``two_axis``, or verb-coords family; parse with ``typed_response`` using the matching
    ``VLM_RESPONSE_TYPE_*_PACKAGED`` constant.

    ``endpoint``:
      - ``openai_compatible``: OpenAI-compatible server at ``http://host:port/v1``.
      - ``gemini``: Vertex AI or Generative Language API (see ``gemini_http`` / env vars).
    """
    if endpoint == "gemini":
        if steering_prompt == "two_axis":
            return query_two_axis_steering_gemini(
                image,
                model=gemini_model,
                timeout=gemini_timeout,
                task_description=task_description,
                thinking_budget=thinking_budget,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        return query_direction_steering_gemini(
            image,
            model=gemini_model,
            timeout=gemini_timeout,
            task_description=task_description,
            thinking_budget=thinking_budget,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            prompt_name=str(steering_prompt),
        )

    if endpoint == "openai_compatible":
        if steering_prompt == "two_axis":
            return query_two_axis_steering_openai(
                image,
                host=host,
                port=port,
                model=model,
                timeout=timeout,
                task_description=task_description,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
            )
        return query_direction_steering_openai(
            image,
            host=host,
            port=port,
            model=model,
            timeout=timeout,
            task_description=task_description,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )

    raise ValueError(f"Unknown endpoint {endpoint!r}; expected 'gemini' or 'openai_compatible'.")


class VLMSteeringClient:
    """Small wrapper with fixed endpoint settings for repeated queries."""

    def __init__(
        self,
        endpoint: EndpointName,
        *,
        task_description: Optional[str] = None,
        **kwargs: Union[str, int, float, bool, None],
    ) -> None:
        self.endpoint = endpoint
        self.task_description = task_description
        self._kwargs = kwargs

    def query(self, image: np.ndarray, *, task_description: Optional[str] = None) -> str:
        td = task_description if task_description is not None else self.task_description
        return query_steering_raw_text(image, self.endpoint, task_description=td, **self._kwargs)
