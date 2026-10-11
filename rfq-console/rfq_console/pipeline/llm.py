"""Thin wrapper around the Anthropic SDK that insists on strict JSON."""
from __future__ import annotations

import base64
import json
import re
from typing import Any

from ..config import Settings


class LLMError(Exception):
    pass


def _client(settings: Settings):
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key, timeout=settings.llm_timeout_s, max_retries=1)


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
             max_tokens: int = 800) -> dict[str, Any]:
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
        resp = _client(settings).messages.create(
            model=settings.classifier_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )
    except Exception as exc:  # network, auth, rate limit, bad model id
        raise LLMError(f"{type(exc).__name__}: {exc}") from exc
    reply = "".join(getattr(b, "text", "") for b in resp.content)
    return extract_json(reply)
