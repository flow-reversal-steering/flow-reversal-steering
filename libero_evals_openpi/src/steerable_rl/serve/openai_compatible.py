"""OpenAI-compatible HTTP client (vLLM / SGLang) for local VLMs."""

from __future__ import annotations

import os
from typing import Any


def get_openai_compatible_client(
    *,
    base_url: str,
    api_key: str | None = None,
):
    """Return an ``openai.OpenAI`` client pointed at a local OpenAI-compatible server."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "The openai package is required for vlm.backend=openai_compatible. "
            "Install with: uv add openai  (or pip install openai)"
        ) from exc

    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "EMPTY")
    if not key:
        key = "EMPTY"
    return OpenAI(api_key=key, base_url=base_url)


def chat_completion_kwargs(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    json_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build kwargs for ``chat.completions.create``, with optional JSON schema guidance."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_schema is not None:
        # Prefer OpenAI-style json_schema; vLLM also accepts guided_json via extra_body.
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "vlm_steering_output",
                "schema": json_schema,
                "strict": False,
            },
        }
        kwargs["extra_body"] = {"guided_json": json_schema}
    return kwargs
