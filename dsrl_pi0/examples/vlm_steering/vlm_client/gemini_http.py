"""Gemini REST helpers (Vertex AI and Generative Language API) for packaged steering queries."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Tuple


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


def use_vertex() -> bool:
    if os.environ.get("GEMINI_USE_VERTEX", "").strip().lower() in ("0", "false", "no"):
        return False
    if os.environ.get("GEMINI_USE_VERTEX", "").strip().lower() in ("1", "true", "yes"):
        return True
    has_vertex_signal = bool(_vertex_project_id() or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
    if has_vertex_signal:
        return True
    return False


def build_gemini_generate_content_body(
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
    if vertex:
        image_part = {"inlineData": {"mimeType": "image/jpeg", "data": b64_jpeg}}
    else:
        image_part = {"inline_data": {"mime_type": "image/jpeg", "data": b64_jpeg}}
    user_turn: dict = {
        "parts": [
            {"text": prompt},
            image_part,
        ]
    }
    if vertex:
        user_turn["role"] = "user"
    gen: dict = {
        "maxOutputTokens": int(max_output_tokens),
        "temperature": float(temperature),
        "topP": float(top_p),
        "topK": int(top_k),
    }
    if int(thinking_budget) > 0:
        gen["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}
    return {"contents": [user_turn], "generationConfig": gen}


def post_json(url: str, body: dict, *, headers: dict, timeout: float) -> dict:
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


def extract_text_from_generate_content_payload(payload: dict) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini: empty candidates: {payload!r}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = ""
    for p in parts:
        if isinstance(p, dict) and "text" in p:
            text += str(p.get("text") or "")
    return text.strip()
