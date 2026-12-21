"""Abstract VLM steering harness: query any model, decode an action for FRS.

A harness owns prompting + model I/O. FRS only needs the decoded expert action
chunk (or a ``fine`` skip). Concrete examples:

* :class:`steerable_rl.steer.harnesses.gemini_paper.GeminiPaperHarness`
* :class:`steerable_rl.steer.harnesses.cosmos.CosmosHarness`
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

import steerable_rl.utils.vlm_utils as vlm_utils


@dataclass
class SteeringHint:
    """Structured VLM output before / after decoding into an FRS expert action."""

    fine: bool
    coords: np.ndarray  # (3,) discrete or continuous gripper-frame command
    motion_amount: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    prompt: str = ""
    image: Image.Image | None = None

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=np.float64).reshape(3)

    def magnitude(self, *, less: float = 0.5, more: float = 1.0) -> float:
        """Map ``motion_amount`` to a cardinal magnitude for action decoding."""
        if self.motion_amount is None:
            return less
        return vlm_utils.less_more_steering_magnitude(
            {"motion_amount": self.motion_amount},
            less_amount=less,
            more_amount=more,
        )


class SteeringHarness(ABC):
    """Query a VLM with harness-specific prompting; decode an action for FRS.

    Subclasses implement :meth:`query` (any prompting / backend). The shared
    :meth:`decode_action` turns the hint into an unnormalized expert chunk that
    :func:`steerable_rl.steer.frs.reverse_infer_noises` consumes.
    """

    @abstractmethod
    def query(
        self,
        image: Image.Image,
        language: str,
        *,
        pixel_coords: np.ndarray | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> SteeringHint:
        """Build the prompt, call the model, return a decoded :class:`SteeringHint`."""

    def decode_action(
        self,
        hint: SteeringHint,
        policy,
        *,
        action_horizon: int,
        less_magnitude: float = 0.5,
        more_magnitude: float = 1.0,
    ) -> np.ndarray:
        """Decode ``hint`` → unnormalized expert action ``(1, H, 32)`` for FRS.

        When ``hint.fine`` is True, returns zeros (FRS should sample fresh noise
        instead of reversing from a zero chunk — callers typically skip reverse
        infer and draw ``N(0, I)``).
        """
        if hint.fine:
            return np.zeros((1, action_horizon, 32), dtype=np.float32)
        return vlm_utils.use_unnormalized_vector_action_relative(
            hint.coords,
            policy,
            cardinal_magnitude=hint.magnitude(
                less=less_magnitude, more=more_magnitude
            ),
            full_chunk_len=action_horizon,
        )
