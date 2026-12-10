"""Thin wrapper around the Anthropic SDK that insists on strict JSON."""
from __future__ import annotations

import base64
import json
import re
from typing import Any

from ..config import Settings


class LLMError(Exception):
    pass


def _client(settings: Settings, timeout: int | None = None):
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key, timeout=timeout or settings.llm_timeout_s, max_retries=1)


def repair_truncated_json(text: str) -> dict | None:
    """Best-effort parse of a reply whose JSON was cut off by max_tokens.

    Walks the string tracking brace/bracket depth (ignoring braces inside
    strings), and truncates back to the last position where the structure was
    balanced enough to close cleanly, then appends the missing closers. Returns
    the parsed dict, or None if nothing usable can be recovered. Added for The
    Laureate (3 Dec 2026): a 19-row fixture table overran the token budget and
    the whole reply was discarded instead of keeping the rows that arrived.
    """
    s = text.strip()
    start = s.find("{")
    if start < 0:
        return None
    s = s[start:]
    depth = 0
    in_str = False
    esc = False
    stack: list[str] = []
    # last index (exclusive) at which we had just finished a complete array/obj
    # element at the top useful level, i.e. right after a '}' or ']' or a scalar
    safe_end = -1
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            # a completed element boundary we could safely close after
            safe_end = i + 1
        elif ch == "," and stack:
            # end of an element inside an array/object
            safe_end = i  # cut BEFORE the comma
    if safe_end <= 0:
        return None
    frag = s[:safe_end]
    # rebuild the opener stack for the fragment and close it
    depth_stack: list[str] = []
    in_str = False
    esc = False
    for ch in frag:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth_stack.append(ch)
        elif ch in "}]":
            if depth_stack:
                depth_stack.pop()
    closers = "".join("}" if c == "{" else "]" for c in reversed(depth_stack))
    candidate = frag + closers
    try:
        data = json.loads(candidate)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def extract_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("model reply contained no JSON object")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"model reply was not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("model reply JSON is not an object")
    return data


def ask_json(settings: Settings, system: str, text: str, images: list[bytes] | None = None,
             max_tokens: int = 800, repair: bool = False, timeout: int | None = None) -> dict[str, Any]:
    """Send text (+ JPEG images) and return the parsed JSON object. Raises LLMError."""
    if not settings.anthropic_api_key:
        raise LLMError("ANTHROPIC_API_KEY is not set")
    content: list[dict] = []
    for img in images or []:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(img).decode()}})
    content.append({"type": "text", "text": text})
    try:
        # No `temperature`: the pinned SDK (anthropic 1.8.0) no longer accepts sampling parameters on
        # messages.create, and passing one raises TypeError before any request is sent.
        resp = _client(settings, timeout).messages.create(
            model=settings.classifier_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )
    except Exception as exc:  # network, auth, rate limit, bad model id
        raise LLMError(f"{type(exc).__name__}: {exc}") from exc
    reply = "".join(getattr(b, "text", "") for b in resp.content)
    try:
        return extract_json(reply)
    except LLMError:
        if repair:
            salvaged = repair_truncated_json(reply)
            if salvaged is not None:
                return salvaged
        raise
