"""Gemini API client wrapper (used by VLM eval in phase 2)."""

from __future__ import annotations

import os

from google import genai


def get_gemini_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required for VLM eval.")
    return genai.Client(api_key=api_key)
