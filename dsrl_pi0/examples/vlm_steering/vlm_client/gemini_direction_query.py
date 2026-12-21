"""
Gemini steering queries: same prompt registry + depth-plumb overlay rules as
``openai_direction_query.query_direction_steering_openai`` (planar, two_axis, verb_coords*).

HTTP/Routing lives in ``gemini_http``.
"""
from __future__ import annotations

import base64
import io
import os
import urllib.parse
from typing import Any, Optional, Union

import numpy as np

from examples.vlm_steering.core import coerce_depth_plumb_layers, overlay_gripper_depth_plumb_line

from .gemini_http import (
    build_gemini_generate_content_body,
    extract_text_from_generate_content_payload,
    post_json,
    use_vertex,
    _vertex_access_token_and_project,
    _vertex_location,
)
from .prompts import (
    VERB_COORDS_STYLE_PROMPTS,
    build_direction_steering_prompt,
    build_prompt,
)


def _gemini_generate_content_jpeg(
    image_uint8: np.ndarray,
    prompt: str,
    *,
    model: str,
    timeout: float,
    thinking_budget: int,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> str:
    buf = io.BytesIO()
    from PIL import Image

    Image.fromarray(image_uint8).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    model_name = (model or "").strip() or "gemini-2.5-flash"
    vx = use_vertex()
    body = build_gemini_generate_content_body(
        prompt,
        b64,
        thinking_budget=int(thinking_budget),
        max_output_tokens=int(max_output_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        vertex=vx,
    )

    if vx:
        token, project = _vertex_access_token_and_project()
        location = _vertex_location()
        m_enc = urllib.parse.quote(model_name, safe="")
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models/{m_enc}:generateContent"
        )
        payload = post_json(
            url,
            body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            timeout=float(timeout),
        )
        return extract_text_from_generate_content_payload(payload)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini: use Vertex AI (set GOOGLE_CLOUD_PROJECT and GOOGLE_APPLICATION_CREDENTIALS / ADC), "
            "or set GEMINI_API_KEY / GOOGLE_API_KEY for the Generative Language API."
        )

    m_enc = urllib.parse.quote(model_name, safe="")
    k_enc = urllib.parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_enc}:generateContent?key={k_enc}"
    payload = post_json(
        url,
        body,
        headers={"Content-Type": "application/json"},
        timeout=float(timeout),
    )
    return extract_text_from_generate_content_payload(payload)


def query_direction_steering_gemini(
    image: np.ndarray,
    *,
    model: str = "gemini-2.5-flash",
    timeout: float = 120.0,
    task_description: Optional[str] = None,
    thinking_budget: int = 1024,
    max_output_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
    return_vis: bool = False,
    prompt_name: str = "planar",
    eef_pos_world: Optional[np.ndarray] = None,
    depth_plumb_sim: object = None,
    depth_plumb_obs: object = None,
    depth_plumb_layers: Any = None,
) -> Union[str, tuple[str, np.ndarray]]:
    """Vertex or AI Studio ``generateContent`` — prompt from ``build_prompt(prompt_name)`` (default planar).

    Verb-coords prompts require the same depth-plumb overlay inputs as the OpenAI-compatible path.
    """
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

    text = _gemini_generate_content_jpeg(
        np.asarray(vis, dtype=np.uint8),
        prompt,
        model=model,
        timeout=timeout,
        thinking_budget=thinking_budget,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    vis_uint8 = np.asarray(vis, dtype=np.uint8)
    if return_vis:
        return text, vis_uint8
    return text


def query_two_axis_steering_gemini(
    image: np.ndarray,
    *,
    model: str = "gemini-2.5-flash",
    timeout: float = 120.0,
    task_description: Optional[str] = None,
    thinking_budget: int = 1024,
    max_output_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
) -> str:
    """Vertex or AI Studio with :func:`build_two_axis_steering_prompt` (ax1/ax2 strings)."""
    out = query_direction_steering_gemini(
        image,
        model=model,
        timeout=timeout,
        task_description=task_description,
        thinking_budget=thinking_budget,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        prompt_name="two_axis",
        return_vis=False,
    )
    assert isinstance(out, str)
    return out
