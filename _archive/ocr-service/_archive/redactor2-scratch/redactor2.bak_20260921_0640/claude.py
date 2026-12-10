"""
One place for every Claude call.

Three properties the old logo_sweep did not have, each of which cost us a real
miss on Swish:

  temperature 0     the same logo image was found on two pages and missed on a
                    third. Default temperature is 1.0; answers varied per page.
  retries           a failed call silently left a page untouched.
  explicit failure  a page whose call failed is marked NOT VERIFIED. It is
                    never allowed to look like a clean page.

Token use is counted per job so cost per RFQ is a measured number. The counters
are lock-guarded because page work now runs on a thread pool.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time

MODEL = os.environ.get("REDACTOR_MODEL", "claude-sonnet-4-6")
MAX_RETRIES = 3
TIMEOUT = 120.0


class ClaudeError(RuntimeError):
    pass


class Claude:
    def __init__(self, api_key: str | None = None):
        self.key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.in_tokens = 0
        self.out_tokens = 0
        self.calls = 0
        self.failures = 0
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return bool(self.key)

    def ask_json(self, prompt: str, images: list[bytes] | None = None,
                 max_tokens: int = 2000) -> dict:
        """Send a prompt, get JSON back. Raises ClaudeError after retries."""
        if not self.key:
            raise ClaudeError("no ANTHROPIC_API_KEY")
        import httpx

        content: list[dict] = []
        for png in (images or []):
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.b64encode(png).decode()}})
        content.append({"type": "text", "text": prompt})

        last = ""
        for attempt in range(MAX_RETRIES):
            try:
                r = httpx.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": self.key,
                             "anthropic-version": "2023-06-01",
                             "content-type": "application/json"},
                    json={"model": MODEL, "max_tokens": max_tokens,
                          "temperature": 0,
                          "messages": [{"role": "user", "content": content}]},
                    timeout=TIMEOUT)
                if r.status_code in (429, 500, 502, 503, 529):
                    last = f"HTTP {r.status_code}"
                    time.sleep(2 ** attempt * 2)
                    continue
                r.raise_for_status()
                body = r.json()
                u = body.get("usage", {})
                with self._lock:
                    self.in_tokens += u.get("input_tokens", 0)
                    self.out_tokens += u.get("output_tokens", 0)
                    self.calls += 1
                text = "".join(b.get("text", "") for b in body.get("content", [])
                               if b.get("type") == "text")
                return _parse_json(text)
            except ClaudeError:
                raise
            except Exception as exc:              # network, parse, etc.
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(2 ** attempt)

        with self._lock:
            self.failures += 1
        raise ClaudeError(f"failed after {MAX_RETRIES} attempts: {last}")

    def usage(self) -> dict:
        return {"calls": self.calls, "failures": self.failures,
                "input_tokens": self.in_tokens, "output_tokens": self.out_tokens,
                "model": MODEL}


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception as exc:
            raise ClaudeError(f"unparseable JSON: {exc}")
    raise ClaudeError("no JSON in reply")
