"""Prompt builders + a small registry indexed by ``SteeringPromptName``.

Each prompt module exposes ``build_prompt(task_description: str | None, **kwargs) -> str`` and a
``RESPONSE_TYPE`` constant (matches one of the ``VLM_RESPONSE_TYPE_*_PACKAGED`` strings in
``..typed_response`` so the parser knows which envelope to expect).

The registry is the only public way ``vlm_client`` (and downstream scripts) should reach into a
specific prompt. Add new prompts by creating ``prompts/<name>.py`` with the two attributes above,
then registering it here.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

from . import planar, two_axis, verb_coords

__all__ = [
    "PromptSpec",
    "PROMPT_REGISTRY",
    "VERB_COORDS_STYLE_PROMPTS",
    "available_prompt_names",
    "build_prompt",
    "response_type_for",
    "planar",
    "two_axis",
    "verb_coords",
    "build_direction_steering_prompt",
    "build_two_axis_steering_prompt",
    "build_verb_coords_steering_prompt",
    "build_verb_coords_one_stage_steering_prompt",
]


class PromptSpec:
    """Pair of prompt builder + the response envelope ``type`` string the parser expects."""

    __slots__ = ("name", "build", "response_type")

    def __init__(self, name: str, build: Callable[..., str], response_type: str) -> None:
        self.name = name
        self.build = build
        self.response_type = response_type


# Verb/coords JSON schema (no longer requires depth-plumb overlay in the client).
VERB_COORDS_STYLE_PROMPTS: frozenset[str] = frozenset()

_PROMPT_VERB_COORDS = PromptSpec(
    "verb_coords_one_stage",
    verb_coords.build_prompt,
    verb_coords.RESPONSE_TYPE,
)

PROMPT_REGISTRY: Dict[str, PromptSpec] = {
    "planar": PromptSpec("planar", planar.build_prompt, planar.RESPONSE_TYPE),
    "two_axis": PromptSpec("two_axis", two_axis.build_prompt, two_axis.RESPONSE_TYPE),
    "verb_coords_one_stage": _PROMPT_VERB_COORDS,
    "verb_coords": PromptSpec(
        "verb_coords",
        verb_coords.build_prompt,
        verb_coords.RESPONSE_TYPE,
    ),
}


def available_prompt_names() -> tuple[str, ...]:
    return tuple(PROMPT_REGISTRY.keys())


def build_prompt(name: str, task_description: Optional[str] = None, **kwargs) -> str:
    spec = PROMPT_REGISTRY.get(str(name).lower())
    if spec is None:
        raise ValueError(
            f"Unknown prompt name {name!r}; available: {available_prompt_names()}"
        )
    return spec.build(task_description, **kwargs)


def response_type_for(name: str) -> str:
    spec = PROMPT_REGISTRY.get(str(name).lower())
    if spec is None:
        raise ValueError(
            f"Unknown prompt name {name!r}; available: {available_prompt_names()}"
        )
    return spec.response_type


def build_direction_steering_prompt(
    task_description: Optional[str] = None,
    *,
    previous_action_json: Optional[str] = None,
    overlay_depth_plumb: bool = False,
) -> str:
    """Back-compat alias for the planar prompt (legacy import path used by query modules)."""
    return planar.build_prompt(
        task_description,
        previous_action_json=previous_action_json,
        overlay_depth_plumb=overlay_depth_plumb,
    )


def build_two_axis_steering_prompt(
    task_description: Optional[str] = None,
    *,
    overlay_depth_plumb: bool = False,
) -> str:
    """Back-compat alias for the two-axis prompt."""
    return two_axis.build_prompt(task_description, overlay_depth_plumb=overlay_depth_plumb)


def build_verb_coords_one_stage_steering_prompt(
    task_description: Optional[str] = None,
    *,
    previous_action_json: Optional[str] = None,
    overlay_depth_plumb: bool = False,
) -> str:
    """``verb_coords_one_stage`` / legacy ``verb_coords`` prompt (manipulate | move + grid)."""
    return verb_coords.build_prompt(
        task_description,
        previous_action_json=previous_action_json,
        overlay_depth_plumb=overlay_depth_plumb,
    )


def build_verb_coords_steering_prompt(
    task_description: Optional[str] = None,
    *,
    previous_action_json: Optional[str] = None,
    overlay_depth_plumb: bool = False,
) -> str:
    """Same as :func:`build_verb_coords_one_stage_steering_prompt` (``verb_coords`` back-compat)."""
    return build_verb_coords_one_stage_steering_prompt(
        task_description,
        previous_action_json=previous_action_json,
        overlay_depth_plumb=overlay_depth_plumb,
    )
