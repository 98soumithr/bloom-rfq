"""
claude_detect.py — semantic entity detection for spec pages.

Why this exists: the config term list can only find names it already knows.
Design firms are an open set — a new hotel brings a new designer — and
"SIMS PATRICK STUDIO" is structurally identical to "MARRIOTT ATLANTA": both
are capitalised multi-word proper nouns. Only meaning separates them, so no
pattern rule can catch one and spare the other.

This pass asks Claude what each entity *is*. The config list stays as a fast,
deterministic path for the known set (manufacturers mostly) and as a safety
net if this pass misses something.

Two modes:
    detect_from_text(text)   cheap, for pages with a usable OCR layer
    detect_from_image(png)   vision, for CAD title blocks where Tesseract
                             fails on vertical or stylised text

Fail-loud: any error returns a flag rather than an empty result, so a failed
call can never look like "nothing sensitive on this page".
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-4-6"

# Categories mirror the Section 5 remove list exactly, plus the keep list so
# Claude actively marks what must survive rather than staying silent about it.
SYSTEM_PROMPT = """You identify sensitive entities on lighting specification \
sheets before they are sent to overseas factories.

The company is a middleman. If a factory learns the designer's identity it can \
approach them directly and cut the middleman out. That is the commercial risk \
that matters most.

Classify every entity you find into exactly one of these categories:

REMOVE:
- DESIGN_FIRM: interior design or architecture practice that specified the \
fixture. Often ends in Studio, Design, Associates, Group, Partners, Interiors, \
Architects, or is a surname pairing. HIGHEST PRIORITY.
- MANUFACTURER: lighting brand or manufacturer of the original fixture. A \
competitor.
- REP_NAME: an individual person's name — sales rep, contact, specifier.
- PHONE: any telephone number.
- EMAIL: any email address.
- WEBSITE: any web address or domain, including supplier sites priced against.
- ADDRESS_OF_FIRM: a street address belonging to the design firm or \
manufacturer, NOT the hotel project site.

KEEP (identify but never remove):
- PROJECT_NAME: the hotel or venue, e.g. "Marriott Atlanta".
- HOTEL_ADDRESS: the project site address.
- ITEM_CODE: fixture reference code, e.g. LT507BR, CD500LT.
- SPEC_DETAIL: dimensions, finish, material, lamping, quantity.

Rules:
- Return the entity text EXACTLY as it appears, matching the source characters. \
Do not correct spelling, expand abbreviations, or change case.
- A hotel brand is PROJECT_NAME, never MANUFACTURER.
- If unsure whether a proper noun is a design firm or a hotel, return it as \
DESIGN_FIRM with confidence "low". Over-flagging is acceptable; a silent miss \
is not.
- Return only entities actually present. Invent nothing.

Respond with ONLY a JSON object, no prose and no markdown fences:
{"entities": [{"text": "...", "category": "...", "confidence": "high|medium|low"}]}"""

REMOVE_CATEGORIES = {
    "DESIGN_FIRM": "highest",
    "MANUFACTURER": "high",
    "REP_NAME": "high",
    "PHONE": "high",
    "EMAIL": "high",
    "WEBSITE": "medium",
    "ADDRESS_OF_FIRM": "medium",
}

KEEP_CATEGORIES = {"PROJECT_NAME", "HOTEL_ADDRESS", "ITEM_CODE", "SPEC_DETAIL"}


class ClaudeUnavailable(RuntimeError):
    """Raised when the key is missing or the call fails. Never swallowed."""


def _post(payload: dict, timeout: int = 90, api_key: str | None = None) -> dict:
    # Explicit key wins over env, so n8n can supply it per-request when the
    # container has none. Passed as a parameter rather than mutating os.environ,
    # which would be unsafe if request concurrency is ever raised above one.
    key = (api_key or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
    if not key:
        raise ClaudeUnavailable(
            "No Anthropic key available - not in the container environment and "
            "none supplied in the X-Anthropic-Key request header. The semantic "
            "pass cannot run, so unknown design firms will not be detected."
        )

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:400]
        raise ClaudeUnavailable(f"HTTP {exc.code} from Anthropic API: {body}")
    except Exception as exc:  # noqa: BLE001
        raise ClaudeUnavailable(f"{type(exc).__name__}: {exc}")


def _parse_entities(data: dict) -> list[dict]:
    text = "".join(
        b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
    ).strip()

    # Strip fences defensively even though the prompt forbids them.
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ClaudeUnavailable(f"Response was not valid JSON: {exc}. Got: {text[:200]}")

    out = []
    for e in parsed.get("entities", []):
        t = (e.get("text") or "").strip()
        cat = (e.get("category") or "").strip().upper()
        if not t or not cat:
            continue
        out.append({
            "text": t,
            "category": cat,
            "confidence": (e.get("confidence") or "medium").lower(),
        })
    return out


def detect_from_text(page_text: str, model: str = DEFAULT_MODEL,
                     api_key: str | None = None) -> list[dict]:
    """Cheap path: OCR text in, classified entities out."""
    if not page_text.strip():
        return []
    return _parse_entities(_post({
        "model": model,
        "max_tokens": 2000,
        "system": SYSTEM_PROMPT,
        "messages": [{
            "role": "user",
            "content": f"Specification page text:\n\n{page_text[:12000]}",
        }],
    }, api_key=api_key))


def detect_from_image(png_bytes: bytes, model: str = DEFAULT_MODEL,
                      api_key: str | None = None) -> list[dict]:
    """
    Vision path for CAD title blocks. Tesseract is weak on rotated and vertical
    text, which is exactly what title blocks contain — one of the three
    documented failure modes for this module.
    """
    return _parse_entities(_post({
        "model": model,
        "max_tokens": 2000,
        "system": SYSTEM_PROMPT,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(png_bytes).decode(),
                    },
                },
                {
                    "type": "text",
                    "text": "Read this specification page, including any text "
                            "rotated or set vertically inside drawing title "
                            "blocks, side margins, and footers. Classify every "
                            "entity you find.",
                },
            ],
        }],
    }, api_key=api_key))


def to_remove_terms(entities: list[dict]) -> list[tuple[str, str, str, str]]:
    """
    Filter to removable entities.
    Returns (text, kind, priority, confidence) for the coordinate mapper.
    """
    out = []
    for e in entities:
        cat = e["category"]
        if cat in REMOVE_CATEGORIES:
            out.append((e["text"], cat, REMOVE_CATEGORIES[cat], e["confidence"]))
    return out


def to_keep_terms(entities: list[dict]) -> list[str]:
    """Entities Claude says must survive — merged into the keep-list guard."""
    return [e["text"] for e in entities if e["category"] in KEEP_CATEGORIES]
