"""VLM steering experiment settings (mirrors upstream ``GenerateConfig`` steering block)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Literal, Union

VlmBackend = Literal["gemini", "openai_compatible"]

# Named backends for YAML ``model_preset``. Explicit ``backend`` / model fields override.
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "gemini_er2": {
        "backend": "gemini",
        "gemini_model": "gemini-robotics-er-2-preview",
    },
    "qwen3_vl_8b": {
        "backend": "openai_compatible",
        "openai_model": "Qwen/Qwen3-VL-8B-Instruct",
    },
    "cosmos_reason2_8b": {
        "backend": "openai_compatible",
        "openai_model": "nvidia/Cosmos-Reason2-8B",
    },
    # Cosmos3-Nano Reasoner tower only (serve via serve_vlm_vllm.sh cosmos3).
    # Stronger embodied reasoning than Cosmos-Reason2; ~16–17 GB VRAM.
    "cosmos3": {
        "backend": "openai_compatible",
        "openai_model": "nvidia/Cosmos3-Nano",
    },
}


@dataclass(frozen=True)
class VlmSteeringConfig:
    """Flow-reversal steering (FRS) with a VLM motion-hint backend."""

    # If set, overrides ExperimentConfig.chunk_steps for env execution only.
    chunk_steps: int | None = None

    # FRS / flow denoising
    denoising_num_steps: int = 10
    denoising_t_start: float = 1.0
    denoising_t_end: float = 0.0
    noising_num_steps: int = 10
    noising_t_start: float = 0.0
    noising_t_end: float = 1.0
    # frs | partial_noise | sample_and_rank. Direct VLM execution uses execute_steering_actions.
    steering_method: str = "frs"
    execute_steering_actions: bool = False
    # Paper E.1: 16 samples, cosine similarity to the VLM reference action.
    best_of_n_num_samples: int = 16
    # Paper E.1: partial-noise to t=0.5, then 5 denoising steps of size 0.1.
    partial_noise_t: float = 0.5
    partial_noise_num_steps: int = 5

    # Backend selection. ``model_preset`` fills defaults; explicit fields win.
    # Presets: gemini_er2 | qwen3_vl_8b | cosmos_reason2_8b | cosmos3
    model_preset: str | None = None
    backend: VlmBackend = "gemini"

    # Gemini (ER 1.6 preview shut down 2026-08-31; use ER 2)
    gemini_model: str = "gemini-robotics-er-2-preview"
    thinking_level: str = "minimal"

    # OpenAI-compatible local serve (vLLM / SGLang). Prefer GPU 1 for the VLM.
    openai_base_url: str = "http://127.0.0.1:8000/v1"
    openai_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    openai_api_key: str = "EMPTY"
    openai_max_tokens: int = 2048
    openai_temperature: float = 0.2

    image_annotations: str = "plumb_line"
    has_reasoning: bool = True
    has_relevant_objects: bool = False
    prompt_settings: str = "andy_prompt_hint_action_amount_conservative"
    cardinal_magnitude: Union[float, str] = 0.5
    steering_action_strategy: str = "use_unnormalized_vector_relative"
    retry_count: int = 5
    retry_wait_time: float = 10.0

    # When true, print and write every VLM prompt + JSON response under debug_vlm/.
    dump_prompts: bool = False

    # Rollout extras (steering logs noises / expert actions per replan)
    save_steering_traj: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> VlmSteeringConfig:
        if not raw:
            return cls()
        known = {f.name for f in fields(cls)}
        data = dict(raw)
        preset_name = data.get("model_preset")
        if preset_name:
            if preset_name not in MODEL_PRESETS:
                raise ValueError(
                    f"Unknown model_preset={preset_name!r}; "
                    f"expected one of {sorted(MODEL_PRESETS)}"
                )
            # Preset supplies defaults; YAML keys (other than model_preset) override.
            merged = {**MODEL_PRESETS[preset_name], **{k: v for k, v in data.items() if k != "model_preset"}}
            merged["model_preset"] = preset_name
            data = merged
        kwargs = {k: v for k, v in data.items() if k in known}
        cfg = cls(**kwargs)
        if cfg.backend not in ("gemini", "openai_compatible"):
            raise ValueError(
                f"vlm.backend must be 'gemini' or 'openai_compatible'; got {cfg.backend!r}"
            )
        if cfg.steering_method not in ("frs", "partial_noise", "sample_and_rank"):
            raise ValueError(
                "vlm.steering_method must be 'frs', 'partial_noise', or 'sample_and_rank'; "
                f"got {cfg.steering_method!r}"
            )
        if cfg.best_of_n_num_samples < 1:
            raise ValueError("vlm.best_of_n_num_samples must be >= 1")
        if not 0.0 < cfg.partial_noise_t <= 1.0:
            raise ValueError("vlm.partial_noise_t must be in (0, 1]")
        if cfg.partial_noise_num_steps < 1:
            raise ValueError("vlm.partial_noise_num_steps must be >= 1")
        return cfg

    def resolved_model_id(self) -> str:
        """Human-readable model id for logs / episode metadata."""
        if self.backend == "gemini":
            return self.gemini_model
        return self.openai_model
