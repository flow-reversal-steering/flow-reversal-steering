"""VLM client for steering queries (Gemini API or local OpenAI-compatible server)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
from typing import Any, Type

from PIL import Image
from pydantic import BaseModel

from steerable_rl.steer.config import VlmSteeringConfig

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating markdown fences."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty VLM response")
    try:
        out = json.loads(raw)
        if isinstance(out, dict):
            return out
    except json.JSONDecodeError:
        pass
    match = _JSON_FENCE_RE.search(raw)
    if match:
        out = json.loads(match.group(1))
        if isinstance(out, dict):
            return out
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        out = json.loads(raw[start : end + 1])
        if isinstance(out, dict):
            return out
    raise ValueError(f"could not parse JSON object from VLM response: {raw[:500]!r}")


def _pil_to_data_url(image: Image.Image, *, quality: int = 85) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


class VlmClient:
    def __init__(self, cfg: VlmSteeringConfig, *, client: Any | None = None):
        self._cfg = cfg
        self._client = client
        if self._client is None:
            if cfg.backend == "gemini":
                from steerable_rl.serve.gemini import get_gemini_client

                self._client = get_gemini_client()
            elif cfg.backend == "openai_compatible":
                from steerable_rl.serve.openai_compatible import get_openai_compatible_client

                self._client = get_openai_compatible_client(
                    base_url=cfg.openai_base_url,
                    api_key=cfg.openai_api_key,
                )
            else:
                raise ValueError(f"Unsupported vlm.backend: {cfg.backend!r}")
        logger.info(
            "VLM client backend=%s model=%s",
            cfg.backend,
            cfg.resolved_model_id(),
        )

    def query(
        self,
        image: Image.Image,
        prompt: str,
        *,
        output_model: Type[BaseModel],
    ) -> dict[str, Any]:
        if self._cfg.backend == "gemini":
            return self._query_gemini(image, prompt, output_model=output_model)
        if self._cfg.backend == "openai_compatible":
            return self._query_openai(image, prompt, output_model=output_model)
        raise ValueError(f"Unsupported vlm.backend: {self._cfg.backend!r}")

    def _query_gemini(
        self,
        image: Image.Image,
        prompt: str,
        *,
        output_model: Type[BaseModel],
    ) -> dict[str, Any]:
        from google import genai
        from google.genai import errors as genai_errors

        last_error: Exception | None = None
        for attempt in range(self._cfg.retry_count):
            try:
                response = self._client.models.generate_content(
                    model=self._cfg.gemini_model,
                    contents=[image, prompt],
                    config=genai.types.GenerateContentConfig(
                        thinking_config=genai.types.ThinkingConfig(
                            thinking_level=self._cfg.thinking_level
                        ),
                        response_json_schema=output_model.model_json_schema(),
                    ),
                )
                return json.loads(response.text)
            except genai_errors.ServerError as exc:
                last_error = exc
                logger.warning(
                    "Gemini ServerError (attempt %s/%s): %s",
                    attempt + 1,
                    self._cfg.retry_count,
                    exc,
                )
                time.sleep(self._cfg.retry_wait_time)
        raise RuntimeError(
            f"Gemini query failed after {self._cfg.retry_count} attempts"
        ) from last_error

    def _query_openai(
        self,
        image: Image.Image,
        prompt: str,
        *,
        output_model: Type[BaseModel],
    ) -> dict[str, Any]:
        from steerable_rl.serve.openai_compatible import chat_completion_kwargs

        schema = output_model.model_json_schema()
        schema_hint = (
            "Respond with a single JSON object only (no markdown), matching this schema:\n"
            f"{json.dumps(schema)}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{prompt}\n\n{schema_hint}"},
                    {
                        "type": "image_url",
                        "image_url": {"url": _pil_to_data_url(image)},
                    },
                ],
            }
        ]
        kwargs = chat_completion_kwargs(
            model=self._cfg.openai_model,
            messages=messages,
            max_tokens=self._cfg.openai_max_tokens,
            temperature=self._cfg.openai_temperature,
            json_schema=schema,
        )

        last_error: Exception | None = None
        for attempt in range(self._cfg.retry_count):
            try:
                try:
                    response = self._client.chat.completions.create(**kwargs)
                except Exception as schema_exc:
                    # Some servers reject response_format / guided_json; retry without.
                    logger.warning(
                        "OpenAI-compatible structured output rejected (%s); "
                        "retrying without schema constraints.",
                        schema_exc,
                    )
                    kwargs.pop("response_format", None)
                    kwargs.pop("extra_body", None)
                    response = self._client.chat.completions.create(**kwargs)
                text = response.choices[0].message.content or ""
                return _parse_json_object(text)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "OpenAI-compatible VLM error (attempt %s/%s): %s",
                    attempt + 1,
                    self._cfg.retry_count,
                    exc,
                )
                time.sleep(self._cfg.retry_wait_time)
        raise RuntimeError(
            f"OpenAI-compatible VLM query failed after {self._cfg.retry_count} attempts "
            f"(base_url={self._cfg.openai_base_url!r}, model={self._cfg.openai_model!r})"
        ) from last_error
