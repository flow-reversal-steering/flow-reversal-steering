"""Named steering strategies and VLM prompt presets from upstream evals."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import steerable_rl.utils.vlm_utils as vlm_utils

CardinalMagnitudeFn = Callable[[dict[str, Any]], float]
SteeringActionFn = Callable[..., Any]

CARDINAL_MAGNITUDE_FNS: dict[str, CardinalMagnitudeFn] = {
    "default": lambda _outputs: 0.5,
    "less_more_0.5-1.0": partial(
        vlm_utils.less_more_steering_magnitude, less_amount=0.5, more_amount=1.0
    ),
}

STEERING_ACTION_FNS: dict[str, SteeringActionFn] = {
    "use_unnormalized_vector_relative": vlm_utils.use_unnormalized_vector_action_relative,
}

PROMPT_SETTINGS: dict[str, dict[str, Any]] = {
    "andy_prompt_hint_action_amount": {
        "prompt_fn": vlm_utils.andy_prompt_hint_action_amount,
        "vlm_output_kwargs": {"is_vector_output": True, "motion_amounts": ["less", "more"]},
    },
    "andy_prompt_hint_action_amount_conservative": {
        "prompt_fn": vlm_utils.andy_prompt_hint_action_amount_conservative,
        "vlm_output_kwargs": {"is_vector_output": True, "motion_amounts": ["less", "more"]},
    },
    "andy_prompt_hint_action_amount_transfer": {
        "prompt_fn": vlm_utils.andy_prompt_hint_action_amount_transfer,
        "vlm_output_kwargs": {"is_vector_output": True, "motion_amounts": ["less", "more"]},
    },
}


def resolve_cardinal_magnitude_fn(
    spec: float | str,
) -> CardinalMagnitudeFn:
    if isinstance(spec, (int, float)):
        magnitude = float(spec)
        return lambda _outputs: magnitude
    return CARDINAL_MAGNITUDE_FNS.get(spec, CARDINAL_MAGNITUDE_FNS["default"])


def resolve_prompt_settings(name: str) -> dict[str, Any]:
    if name not in PROMPT_SETTINGS:
        raise KeyError(
            f"Unknown prompt_settings {name!r}. Available: {sorted(PROMPT_SETTINGS)}"
        )
    return PROMPT_SETTINGS[name]


def resolve_steering_action_fn(name: str) -> SteeringActionFn:
    if name not in STEERING_ACTION_FNS:
        raise KeyError(
            f"Unknown steering_action_strategy {name!r}. "
            f"Available: {sorted(STEERING_ACTION_FNS)}"
        )
    return STEERING_ACTION_FNS[name]
