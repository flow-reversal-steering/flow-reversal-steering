"""Build a :class:`SteeringHarness` from a short name or VLM config."""

from __future__ import annotations

from typing import Any

from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harness import SteeringHarness
from steerable_rl.steer.harnesses.agent import AgentHarness
from steerable_rl.steer.harnesses.configured import ConfiguredPaperHarness
from steerable_rl.steer.harnesses.cosmos import CosmosHarness
from steerable_rl.steer.harnesses.gemini_paper import GeminiPaperHarness
from steerable_rl.steer.vlm_client import VlmClient


def make_harness(
    name: str | None = None,
    *,
    cfg: VlmSteeringConfig | None = None,
    client: VlmClient | None = None,
    **kwargs: Any,
) -> SteeringHarness:
    """Factory for paper Gemini / Cosmos harnesses (or config-driven prompting).

    ``name`` values:
      - ``gemini`` / ``gemini_paper`` / ``gemini_er2`` — paper prompt + Gemini ER 2
      - ``cosmos`` / ``cosmos3`` / ``cosmos_reason2_8b`` — paper prompt + Cosmos vLLM
      - ``agent`` — agent-authored prompt on an OpenAI-compatible VLM
      - ``configured`` — use ``cfg.prompt_settings`` + ``cfg`` backend

    If ``name`` is omitted and ``cfg`` is given, returns :class:`ConfiguredPaperHarness`
    so YAML ``prompt_settings`` still apply in eval / DSRL runners.
    """
    if name is None:
        if cfg is None:
            return GeminiPaperHarness(client=client)
        return ConfiguredPaperHarness(cfg, client=client)

    key = name.lower().strip()
    if key in ("gemini", "gemini_paper", "gemini_er2"):
        gemini_kwargs = {
            k: kwargs[k]
            for k in ("gemini_model", "thinking_level")
            if k in kwargs
        }
        if cfg is not None:
            gemini_kwargs.setdefault("gemini_model", cfg.gemini_model)
            gemini_kwargs.setdefault("thinking_level", cfg.thinking_level)
        return GeminiPaperHarness(client=client, **gemini_kwargs)

    if key in ("cosmos", "cosmos3", "cosmos3_nano", "cosmos3_nano_reasoner"):
        base_url = kwargs.get("base_url")
        if base_url is None and cfg is not None:
            base_url = cfg.openai_base_url
        return CosmosHarness(
            preset="cosmos3",
            base_url=base_url or "http://127.0.0.1:8000/v1",
            client=client,
        )

    if key in ("cosmos_reason2", "cosmos_reason2_8b"):
        base_url = kwargs.get("base_url")
        if base_url is None and cfg is not None:
            base_url = cfg.openai_base_url
        return CosmosHarness(
            preset="cosmos_reason2_8b",
            base_url=base_url or "http://127.0.0.1:8000/v1",
            client=client,
        )

    if key in ("agent", "composer", "agent_harness"):
        base_url = kwargs.get("base_url")
        if base_url is None and cfg is not None:
            base_url = cfg.openai_base_url
        openai_model = kwargs.get("openai_model")
        if openai_model is None and cfg is not None:
            openai_model = cfg.openai_model
        return AgentHarness(
            base_url=base_url or "http://127.0.0.1:8000/v1",
            openai_model=openai_model or "nvidia/Cosmos3-Nano",
            client=client,
        )

    if key in ("configured", "paper", "qwen", "qwen3_vl_8b"):
        if cfg is None:
            raise ValueError("configured harness requires cfg=VlmSteeringConfig(...)")
        return ConfiguredPaperHarness(cfg, client=client)

    raise ValueError(
        f"Unknown harness {name!r}. Use: gemini_paper | cosmos3 | cosmos_reason2_8b | agent | configured"
    )
