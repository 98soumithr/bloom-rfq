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
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

MODEL = os.environ.get("REDACTOR_MODEL", "claude-sonnet-4-6")

# A model per task, so the register (which decides everything downstream) and
# a per-page audit need not be the same choice. Set REDACTOR_MODEL_REGISTER or
# REDACTOR_MODEL_AUDIT to override; unset means the default model, which is
# what ships. Nothing switches model until there is a way to measure the
# difference.
TASK_MODELS = {
    "register": os.environ.get("REDACTOR_MODEL_REGISTER", ""),
    "page": os.environ.get("REDACTOR_MODEL_PAGE", ""),
    "audit": os.environ.get("REDACTOR_MODEL_AUDIT", ""),
    "adjudicate": os.environ.get("REDACTOR_MODEL_ADJUDICATE", ""),
}
CACHE_MIN_CHARS = 2000
MAX_RETRIES = 3
TIMEOUT = 120.0

# v5 stage-2 changes ---------------------------------------------------------
# 1. Structured outputs. The old code asked for JSON in the prompt and dug it
#    out of prose afterwards: json.loads, strip fences, regex for {...}. When
#    all three failed the page silently lost its structure pass -- Westin p3
#    and p8, Orleans p3 and p5, each one a page that then leaked. A schema
#    passed in output_config.format constrains the reply, so there is nothing
#    to parse defensively. GA on the model already in use. If the endpoint
#    rejects it the client falls back to the old behaviour and says so once.
# 2. Disk cache. The same page used to give different answers on different
#    runs (ledger #23: Project No and dates removed in one run, readable in
#    the next). Keyed on model + prompt + images + schema, so a re-run is a
#    re-run, and a retried job costs nothing.
CACHE_DIR = os.environ.get("REDACTOR_CACHE_DIR", "/var/lib/bloom-rfq/claude_cache")
CACHE_ON = os.environ.get("REDACTOR_CACHE", "1") not in ("0", "false", "no")


class ClaudeError(RuntimeError):
    pass


class Claude:
    def __init__(self, api_key: str | None = None):
        self.key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.in_tokens = 0
        self.out_tokens = 0
        self.calls = 0
        self.failures = 0
        self.cache_hits = 0
        self.schema_calls = 0
        self.schema_supported = True
        self._lock = threading.Lock()

    def _cache_key(self, prompt, images, max_tokens, schema, model=None) -> str:
        h = hashlib.sha256()
        h.update((model or MODEL).encode())
        h.update(str(max_tokens).encode())
        h.update(prompt.encode("utf-8", "replace"))
        h.update(json.dumps(schema, sort_keys=True).encode() if schema else b"-")
        for im in images or []:
            h.update(hashlib.sha256(im).hexdigest().encode())
        return h.hexdigest()

    def _cache_get(self, key):
        if not CACHE_ON:
            return None
        try:
            p = Path(CACHE_DIR) / key[:2] / f"{key}.json"
            if p.exists():
                return json.loads(p.read_text())
        except Exception:
            pass
        return None

    def _cache_put(self, key, value) -> None:
        if not CACHE_ON:
            return
        try:
            p = Path(CACHE_DIR) / key[:2] / f"{key}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(value))
            tmp.replace(p)
        except Exception:
            pass

    @property
    def available(self) -> bool:
        return bool(self.key)

    def ask_json(self, prompt: str, images: list[bytes] | None = None,
                 max_tokens: int = 2000, schema: dict | None = None,
                 task: str = "") -> dict:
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

        model = TASK_MODELS.get(task) or MODEL
        key = self._cache_key(prompt, images, max_tokens, schema, model)
        hit = self._cache_get(key)
        if hit is not None:
            with self._lock:
                self.cache_hits += 1
            return hit

        last = ""
        use_schema = bool(schema) and self.schema_supported
        for attempt in range(MAX_RETRIES):
            try:
                r = httpx.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": self.key,
                             "anthropic-version": "2023-06-01",
                             "content-type": "application/json"},
                    json=self._payload(content, max_tokens,
                                       schema if use_schema else None,
                                       model),
                    timeout=TIMEOUT)
                if r.status_code == 400 and use_schema and "output_config" in r.text:
                    # The endpoint does not take a schema. Never try again this
                    # run, and carry on exactly as the old client did.
                    with self._lock:
                        self.schema_supported = False
                    use_schema = False
                    last = "output_config rejected; falling back to prose JSON"
                    continue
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
                    if use_schema:
                        self.schema_calls += 1
                text = "".join(b.get("text", "") for b in body.get("content", [])
                               if b.get("type") == "text")
                try:
                    out = _parse_json(text)
                except ClaudeError as exc:
                    # A malformed reply is now retried like any other transient
                    # failure. It used to abort the call on the first attempt,
                    # which is how a page lost its structure pass for good.
                    last = f"unparseable reply: {exc}"[:200]
                    time.sleep(2 ** attempt)
                    continue
                self._cache_put(key, out)
                return out
            except Exception as exc:              # network, parse, etc.
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(2 ** attempt)

        with self._lock:
            self.failures += 1
        raise ClaudeError(f"failed after {MAX_RETRIES} attempts: {last}")

    @staticmethod
    def _payload(content, max_tokens: int, schema: dict | None,
                 model: str | None = None) -> dict:
        # Prompt caching. The register summary and the standing instructions
        # are repeated on every per-page call -- on a 44-page job that is the
        # same large block 44 times. Marking the leading text block cacheable
        # bills it once.
        if isinstance(content, list):
            for blk in content:
                if (blk.get("type") == "text"
                        and len(blk.get("text", "")) > CACHE_MIN_CHARS):
                    blk["cache_control"] = {"type": "ephemeral"}
                    break
        elif isinstance(content, str) and len(content) > CACHE_MIN_CHARS:
            content = [{"type": "text", "text": content,
                        "cache_control": {"type": "ephemeral"}}]
        body = {"model": model or MODEL, "max_tokens": max_tokens,
                "temperature": 0,
                "messages": [{"role": "user", "content": content}]}
        if schema:
            body["output_config"] = {"format": {"type": "json_schema",
                                                "schema": schema}}
        return body

    def usage(self) -> dict:
        return {"calls": self.calls, "failures": self.failures,
                "cache_hits": self.cache_hits,
                "schema_calls": self.schema_calls,
                "schema_supported": self.schema_supported,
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
