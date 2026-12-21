"""Split VLM reply text into free-form reasoning and the trailing direction JSON object."""
from __future__ import annotations

import json
from typing import Optional


def _extract_dict_from_vlm_text(text: str) -> Optional[dict]:
    """Parse a JSON object from model output, preferring the last valid dict block."""
    if not text or not text.strip():
        return None
    s = text.strip()
    if "```" in s:
        chunks = s.split("```")
        for ch in chunks:
            ch = ch.strip()
            if ch.lower().startswith("json"):
                ch = ch[4:].lstrip()
            if ch.startswith("{") and "}" in ch:
                s = ch
                break

    starts = [i for i, c in enumerate(s) if c == "{"]
    if not starts:
        return None
    decoder = json.JSONDecoder()
    best_obj = None
    best_start = -1
    for start in starts:
        tail = s[start:]
        try:
            obj, _ = decoder.raw_decode(tail)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and start >= best_start:
            best_obj = obj
            best_start = start
    return best_obj


def extract_reasoning_and_direction_dict(text: str) -> tuple[str, Optional[dict]]:
    """
    Return (reasoning_text, direction_dict).

    Reasoning is all non-JSON text before the last valid JSON dict candidate.
    """
    if not text:
        return "", None
    s = text.strip()
    d = _extract_dict_from_vlm_text(s)
    if d is None:
        return s, None

    starts = [i for i, c in enumerate(s) if c == "{"]
    decoder = json.JSONDecoder()
    best_start = -1
    for start in starts:
        tail = s[start:]
        try:
            obj, _ = decoder.raw_decode(tail)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj == d and start >= best_start:
            best_start = start
    reasoning = s[:best_start].strip() if best_start >= 0 else ""
    return reasoning, d
