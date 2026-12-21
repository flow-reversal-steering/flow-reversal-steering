"""
OpenAI-compatible VLM queries (vLLM, Qwen-VL, etc.) using the **packaged** direction prompt.

DSRL / eval code that should keep the legacy prompt continues to call
``examples.vlm_steering_core.query_vlm_direction`` (uses ``_build_vlm_prompt`` there).
"""
from __future__ import annotations

import base64
import io
from typing import Any, Optional, Union

import numpy as np

from examples.vlm_steering.core import coerce_depth_plumb_layers, overlay_gripper_depth_plumb_line

from .prompts import (
    VERB_COORDS_STYLE_PROMPTS,
    build_direction_steering_prompt,
    build_prompt,
    build_two_axis_steering_prompt,
)
from .reply_parse import extract_reasoning_and_direction_dict


def query_direction_steering_openai(
    image: np.ndarray,
    host: str = "localhost",
    port: int = 8000,
    model: str = "Qwen/Qwen3-VL-8B-Instruct",
    timeout: float = 15.0,
    task_description: Optional[str] = None,
    previous_action: Optional[np.ndarray] = None,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
    min_p: float = 0.0,
    return_vis: bool = False,
    return_reasoning: bool = False,
    *,
    prompt_name: str = "planar",
    eef_pos_world: Optional[np.ndarray] = None,
    depth_plumb_sim: object = None,
    depth_plumb_obs: object = None,
    depth_plumb_layers: Any = None,
) -> Union[str, tuple[str, np.ndarray], tuple[str, str], tuple[str, np.ndarray, str]]:
    """
    Same wire protocol as ``vlm_steering_core.query_vlm_direction``; prompt from
    ``build_prompt(prompt_name)`` (default ``planar``), or ``build_direction_steering_prompt``
    is equivalent to ``planar``.

    ``previous_action`` is accepted for API parity. A non-empty ``depth_plumb_layers`` list (after
    :func:`coerce_depth_plumb_layers`) plus ``eef_pos_world`` enables the plumb overlay (see
    ``overlay_gripper_depth_plumb_line``). For LIBERO, pass ``depth_plumb_sim`` and ``depth_plumb_obs``.
    """
    _ = previous_action
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required for VLM steering: pip install openai")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    vis = image
    _plumb_layers = coerce_depth_plumb_layers(depth_plumb_layers)
    _use_plumb_overlay = eef_pos_world is not None and len(_plumb_layers) > 0
    if _use_plumb_overlay:
        vis = overlay_gripper_depth_plumb_line(
            np.asarray(vis, dtype=np.uint8),
            eef_pos_world,
            depth_plumb_sim=depth_plumb_sim,
            depth_plumb_obs=depth_plumb_obs,
            depth_plumb_layers=_plumb_layers,
        )

    buf = io.BytesIO()
    from PIL import Image

    Image.fromarray(vis).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    base_url = f"http://{host}:{port}/v1"
    client = OpenAI(api_key="EMPTY", base_url=base_url)
    model_name = (model or "").strip() or "Qwen/Qwen3-VL-8B-Instruct"
    pn = (prompt_name or "planar").strip().lower()
    if pn in ("planar", "two_axis"):
        assert not _use_plumb_overlay, f"{pn} prompt requires empty depth_plumb_layers (no plumb overlay)"
    if pn in VERB_COORDS_STYLE_PROMPTS:
        assert _use_plumb_overlay, f"{pn} prompt requires non-empty depth_plumb_layers (plumb on image)"
    if pn == "planar":
        prompt = build_direction_steering_prompt(
            task_description,
            previous_action_json=None,
            overlay_depth_plumb=_use_plumb_overlay,
        )
    else:
        prompt = build_prompt(
            pn,
            task_description,
            previous_action_json=None,
            overlay_depth_plumb=_use_plumb_overlay,
        )
    _common = dict(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        timeout=timeout,
    )
    try:
        response = client.chat.completions.create(
            **_common,
            extra_body={"top_k": top_k, "min_p": min_p},
        )
    except TypeError:
        response = client.chat.completions.create(**_common)
    text = (response.choices[0].message.content or "").strip()
    reasoning, _ = extract_reasoning_and_direction_dict(text)
    vis_uint8 = np.asarray(vis, dtype=np.uint8)
    if return_vis and return_reasoning:
        return text, vis_uint8, reasoning
    if return_vis:
        return text, vis_uint8
    if return_reasoning:
        return text, reasoning
    return text


def query_two_axis_steering_openai(
    image: np.ndarray,
    host: str = "localhost",
    port: int = 8000,
    model: str = "Qwen/Qwen3-VL-8B-Instruct",
    timeout: float = 15.0,
    task_description: Optional[str] = None,
    previous_action: Optional[np.ndarray] = None,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
    min_p: float = 0.0,
    return_vis: bool = False,
    return_reasoning: bool = False,
) -> Union[str, tuple[str, np.ndarray], tuple[str, str], tuple[str, np.ndarray, str]]:
    """OpenAI-compatible VLM with :func:`build_two_axis_steering_prompt` (ax1/ax2 strings)."""
    _ = previous_action
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required for VLM steering: pip install openai")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    vis = image
    buf = io.BytesIO()
    from PIL import Image

    Image.fromarray(vis).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    base_url = f"http://{host}:{port}/v1"
    client = OpenAI(api_key="EMPTY", base_url=base_url)
    model_name = (model or "").strip() or "Qwen/Qwen3-VL-8B-Instruct"
    prompt = build_two_axis_steering_prompt(task_description, overlay_depth_plumb=False)
    _common = dict(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        timeout=timeout,
    )
    try:
        response = client.chat.completions.create(
            **_common,
            extra_body={"top_k": top_k, "min_p": min_p},
        )
    except TypeError:
        response = client.chat.completions.create(**_common)
    text = (response.choices[0].message.content or "").strip()
    reasoning, _ = extract_reasoning_and_direction_dict(text)
    vis_uint8 = np.asarray(vis, dtype=np.uint8)
    if return_vis and return_reasoning:
        return text, vis_uint8, reasoning
    if return_vis:
        return text, vis_uint8
    if return_reasoning:
        return text, reasoning
    return text
