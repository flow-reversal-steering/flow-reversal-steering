"""Planar (left/right/closer/farther) steering prompt — replaces ``vlm_client/prompt_direction.py``."""
from __future__ import annotations

from typing import Optional

RESPONSE_TYPE = "planar_direction_packaged"


def build_prompt(
    task_description: Optional[str] = None,
    *,
    previous_action_json: Optional[str] = None,
    overlay_depth_plumb: bool = False,
) -> str:
    """Same contract as legacy ``_build_vlm_prompt`` in ``vlm_steering_core`` (camera POV + JSON keys)."""
    assert not bool(
        overlay_depth_plumb
    ), "planar prompt requires overlay_depth_plumb=False"
    task_part = ""
    if task_description and task_description.strip():
        task_part = f"The task is: {task_description.strip()}\n\n"

    _ = previous_action_json
    previous_action_part = ""

    example = '{"left": false, "right": false, "closer": false, "farther": false}'

    return (
        f"{task_part}{previous_action_part}"
        "Consider what actions to take from the **camera POV** (horizontal / in-image plane only — do not suggest vertical motion):\n"
        "- `left` / `right`: viewer's left and right in the image (not the robot's left/right).\n"
        "- `closer` / `farther`: closer or farther to the camera (along the view axis).\n\n"
        "Output three sentences reasoning about where the gripper needs to move to make progress. Then, on the next line, "
        "output ONLY a single JSON object (valid JSON, double-quoted keys) with **exactly these four keys** "
        '(all keys must appear; use false when that direction does not apply): '
        '"left", "right", "closer", "farther". '
        "Do not include `up`, `down`, or any other keys. "
        "Each value must be the literal `true` or `false` (lowercase).\n\n"
        f"Example (replace booleans as needed):\n{example}\n\n"
        "No markdown fences and no additional keys.\n"
    )
