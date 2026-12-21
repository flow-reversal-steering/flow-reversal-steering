"""VLM + expert + flow-reversal steering.

Core FRS primitives live in :mod:`steerable_rl.steer.frs`. VLM prompting is
owned by a :class:`~steerable_rl.steer.harness.SteeringHarness`; see
:mod:`steerable_rl.steer.harnesses` for Gemini (paper) and Cosmos examples.
"""

from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.expert_config import ExpertSteeringConfig
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer.harnesses import CosmosHarness, GeminiPaperHarness, make_harness
from steerable_rl.steer.pipeline import SteeringPipeline, SteeringPlan

__all__ = [
    "VlmSteeringConfig",
    "ExpertSteeringConfig",
    "SteeringHarness",
    "SteeringHint",
    "GeminiPaperHarness",
    "CosmosHarness",
    "make_harness",
    "SteeringPipeline",
    "SteeringPlan",
]
