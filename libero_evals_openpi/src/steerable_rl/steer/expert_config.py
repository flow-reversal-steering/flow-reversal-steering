"""Expert-policy steering settings (FRS + dual-GPU layout)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from steerable_rl.steer.config import VlmSteeringConfig


@dataclass(frozen=True)
class ExpertSteeringConfig(VlmSteeringConfig):
    """Steer base policy using expert ``infer`` chunks instead of VLM queries."""

    # If cumulative motion aligns with the xyz subspace above this cosine, treat as manipulate.
    manipulate_cosine_threshold: float = 0.85
    # Gripper column change below this → hold (0.0); else use terminal gripper as absolute target.
    gripper_change_threshold: float = 1e-3
    base_device: int = 0
    expert_device: int = 1
    cardinal_magnitude: float = 0.5
    steering_action_strategy: str = "use_unnormalized_vector_relative"

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ExpertSteeringConfig:
        if not raw:
            return cls()
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in known}
        return cls(**kwargs)
