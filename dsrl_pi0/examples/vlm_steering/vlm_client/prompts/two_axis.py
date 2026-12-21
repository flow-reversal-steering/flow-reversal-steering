"""Two-axis steering prompt — replaces ``vlm_client/prompt_two_axis.py``."""
from __future__ import annotations

from typing import Optional

RESPONSE_TYPE = "two_axis_packaged"


def build_prompt(
    task_description: Optional[str] = None,
    *,
    overlay_depth_plumb: bool = False,
) -> str:
    """Ask for ``{"ax1": "...", "ax2": "..."}`` from camera POV; both ``none`` when at target or fine motion."""
    assert not bool(
        overlay_depth_plumb
    ), "two_axis prompt requires overlay_depth_plumb=False"
    task_part = ""
    if task_description and task_description.strip():
        task_part = f"The task is: {task_description.strip()}\n\n"

    example = '{"ax1": "left", "ax2": "closer"}'
    example_done = '{"ax1": "none", "ax2": "none"}'

    return (
        f"{task_part}"
        "From the **camera / image** point of view (in-plane only; do not use up/down):\n"
        "- **ax1** — whether we should go to the **left** of the image, the **right** of the image, or **none**.\n"
        "- **ax2** — whether we should go **closer** to the camera, **farther** from the camera, or **none**.\n\n"
        "If progress requires **fine corrective movement** (small-scale alignment or grasping) rather than a clear coarse move left/right/closer/away in the image, set **both** "
        "ax1 and ax2 to **none** — do not use left/right/closer/farther for that case.\n\n"
        "Write a few sentences of reasoning, then on the next line output **only** one JSON object with **exactly** "
        'these keys (double-quoted): "ax1", "ax2". '
        "Values must be one of these literal strings (lowercase): "
        'for ax1: "left", "right", or "none"; for ax2: "closer", "farther", or "none". '
        "No markdown fences, no extra keys.\n\n"
        f"Examples:\n{example}\n{example_done}\n"
    )
