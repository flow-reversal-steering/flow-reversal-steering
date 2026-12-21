"""Single verb/coords steering prompt (``manipulate`` / ``move`` + discrete grid) — see ``verb_coords_dict_to_unit_vector`` in core."""
from __future__ import annotations

import json
from typing import Optional

# Same parser branch as planar: raw text → :func:`direction_text_to_unit_vector`.
RESPONSE_TYPE = "planar_direction_packaged"

TASK_PLACEHOLDER = "__TASK__"

_BODY = """You are an expert giving commands to a robot gripper (fingers marked with green dots) from a third-person view.

You can do two things: `move` = coarse planar motion, `manipulate` = vertical and fine-grained motions.

Use `manipulate` to make grasps, place objects, or move the gripper vertically. Use `move` only if BOTH of the following conditions are fulfilled:
 1. No in-progress manipulation (gripper is open away from object, or BOTH green dots are touching object, closed)
 2. Navigation is needed over larger distances to line up the gripper with its next destination.
If you're unsure whether manipulation is in progress, use `manipulate`. Focus on the gripper (green dots), not the base of the arm.

__TASK__

The last line of your output should contain ONLY a single JSON corresponding to the next action to take. Do NOT fence the JSON, put nothing else on that line. Output in the following format:
`{"verb": "manipulate"}` **or** `{"verb": "move", "coords": [x,y]}` with each of x,y in -1, 0, 1. Omit `coords` for `manipulate`. Axes: x = image left (-1) / none (0) / right (+1); y = foreground (-1) / none (0) / background (+1).
"""


def task_sentence_for_prompt(task_description: Optional[str] = None) -> str:
    """Text substituted for :data:`TASK_PLACEHOLDER` (matches :func:`build_prompt` semantics)."""
    td = (task_description or "").strip()
    if td:
        return f"The task is: {json.dumps(td)}."
    return "The task is unspecified."


def expand_task_placeholder(template: str, task_description: Optional[str] = None) -> str:
    """Replace ``__TASK__`` with the task line for eval UIs (per-session task from ``run_meta``)."""
    if TASK_PLACEHOLDER not in template:
        return template
    return template.replace(TASK_PLACEHOLDER, task_sentence_for_prompt(task_description))


def build_prompt(
    task_description: Optional[str] = None,
    *,
    previous_action_json: Optional[str] = None,
    overlay_depth_plumb: bool = False,
) -> str:
    """Build the user message for Gemini / OpenAI-compatible VLMs (image attached separately)."""
    _ = previous_action_json
    _ = overlay_depth_plumb
    return expand_task_placeholder(_BODY, task_description)
