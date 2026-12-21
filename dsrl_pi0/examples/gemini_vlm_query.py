"""
Gemini client for LIBERO VLM steering (same JSON contract as ``query_vlm_direction``).

**Primary (recommended):** Vertex AI ``generateContent`` with Application Default Credentials
(``GOOGLE_APPLICATION_CREDENTIALS`` or gcloud user creds). Set ``GOOGLE_CLOUD_PROJECT`` (or
``GCP_PROJECT``) and optionally ``VERTEX_LOCATION`` (default ``us-central1``).

**Fallback:** Google AI Studio ``generativelanguage.googleapis.com`` with ``GEMINI_API_KEY`` or
``GOOGLE_API_KEY`` (no project / Vertex).

Uses ``thinkingConfig.thinkingBudget`` (Gemini 2.5+) and ``generationConfig.maxOutputTokens``.
Prompt text matches ``vlm_steering._build_vlm_prompt``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple

import numpy as np

from examples.vlm_steering import _build_vlm_prompt


def _vertex_project_id() -> str:
    pid = (
        os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("GCP_PROJECT")
        or os.environ.get("VERTEX_PROJECT")
    )
    if pid and str(pid).strip():
        return str(pid).strip()
    return ""


def _vertex_location() -> str:
    return (os.environ.get("VERTEX_LOCATION") or os.environ.get("GOOGLE_CLOUD_REGION") or "us-central1").strip()


def _vertex_access_token_and_project() -> Tuple[str, str]:
    try:
        import google.auth
        import google.auth.transport.requests
    except ImportError as e:
        raise RuntimeError(
            "Vertex AI requires the google-auth package: add it to your environment (e.g. uv add google-auth)."
        ) from e

    scopes = ("https://www.googleapis.com/auth/cloud-platform",)
    credentials, project = google.auth.default(scopes=scopes)
    request = google.auth.transport.requests.Request()
    credentials.refresh(request)
    token = getattr(credentials, "token", None)
    if not token:
        raise RuntimeError("Vertex AI: failed to obtain OAuth access token after credential refresh.")

    resolved = project or _vertex_project_id()
    if not resolved and hasattr(credentials, "project_id") and credentials.project_id:
        resolved = str(credentials.project_id)
    if not resolved:
        raise RuntimeError(
            "Vertex AI: set GOOGLE_CLOUD_PROJECT or GCP_PROJECT (or use credentials that include project_id)."
        )
    return str(token), resolved


def _use_vertex() -> bool:
    if os.environ.get("GEMINI_USE_VERTEX", "").strip().lower() in ("0", "false", "no"):
        return False
    if os.environ.get("GEMINI_USE_VERTEX", "").strip().lower() in ("1", "true", "yes"):
        return True
    # Prefer Vertex when project id or service-account JSON path is set (typical with ADC).
    has_vertex_signal = bool(_vertex_project_id() or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
    if has_vertex_signal:
        return True
    return False


def _build_request_body(
    prompt: str,
    b64_jpeg: str,
    *,
    thinking_budget: int,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    vertex: bool,
) -> dict:
    # Vertex REST uses camelCase (inlineData / mimeType); Generative Language API accepts snake_case.
    if vertex:
        image_part = {"inlineData": {"mimeType": "image/jpeg", "data": b64_jpeg}}
    else:
        image_part = {"inline_data": {"mime_type": "image/jpeg", "data": b64_jpeg}}
    # Vertex ``generateContent`` requires each content block to declare ``role`` (``user`` or ``model``).
    user_turn: dict = {
        "parts": [
            {"text": prompt},
            image_part,
        ]
    }
    if vertex:
        user_turn["role"] = "user"
    return {
        "contents": [user_turn],
        "generationConfig": {
            "maxOutputTokens": int(max_output_tokens),
            "temperature": float(temperature),
            "topP": float(top_p),
            "topK": int(top_k),
            "thinkingConfig": {"thinkingBudget": int(thinking_budget)},
        },
    }


def _post_json(url: str, body: dict, *, headers: dict, timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini HTTP {e.code}: {err_body[:4000]}") from e


def _extract_text_from_generate_content_payload(payload: dict) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini: empty candidates: {payload!r}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = ""
    for p in parts:
        if isinstance(p, dict) and "text" in p:
            text += str(p.get("text") or "")
    return text.strip()


def query_gemini_steering_direction(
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
    """
    Send RGB image + steering prompt to Gemini; return raw model text (parse with
    ``direction_text_to_unit_vector``).

    Routing: Vertex AI if ``GEMINI_USE_VERTEX=1`` or ``GOOGLE_CLOUD_PROJECT`` / ``GCP_PROJECT`` is set;
    otherwise Google AI Studio API key endpoint (requires ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``).

    ``thinking_budget``: ``thinkingConfig.thinkingBudget`` (Gemini 2.5+ thinking models).
    ``max_output_tokens``: ``generationConfig.maxOutputTokens`` (visible text including JSON).
    """
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    from PIL import Image

    Image.fromarray(image).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    model_name = (model or "").strip() or "gemini-2.5-flash"
    prompt = _build_vlm_prompt(task_description, previous_action_json=None)

    use_vx = _use_vertex()
    body = _build_request_body(
        prompt,
        b64,
        thinking_budget=thinking_budget,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        vertex=use_vx,
    )

    if use_vx:
        token, project = _vertex_access_token_and_project()
        location = _vertex_location()
        m_enc = urllib.parse.quote(model_name, safe="")
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models/{m_enc}:generateContent"
        )
        payload = _post_json(
            url,
            body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            timeout=timeout,
        )
        return _extract_text_from_generate_content_payload(payload)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini: use Vertex AI (set GOOGLE_CLOUD_PROJECT and GOOGLE_APPLICATION_CREDENTIALS / ADC), "
            "or set GEMINI_API_KEY / GOOGLE_API_KEY for the Generative Language API."
        )

    m_enc = urllib.parse.quote(model_name, safe="")
    k_enc = urllib.parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_enc}:generateContent?key={k_enc}"
    payload = _post_json(
        url,
        body,
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    return _extract_text_from_generate_content_payload(payload)
