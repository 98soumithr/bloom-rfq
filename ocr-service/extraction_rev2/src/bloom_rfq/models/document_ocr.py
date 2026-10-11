from __future__ import annotations

import base64
import json
import mimetypes
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

from ..schema import PageData
from .unlimited_ocr import (
    IsolatedMlxUnlimitedOCRBackend,
    normalize_unlimited_output,
    usable_unlimited_output,
)


BACKEND_ALIASES = {
    "paddle-vl": "paddle_vl",
    "paddleocr-vl": "paddle_vl",
    "paddle_vl": "paddle_vl",
    "glm-ocr": "glm_ocr",
    "glm_ocr": "glm_ocr",
    "hunyuan-ocr": "hunyuan_ocr",
    "hunyuan_ocr": "hunyuan_ocr",
    "qwen3-vl": "qwen3_vl",
    "qwen3_vl": "qwen3_vl",
    "monkey-ocr": "monkey_ocr",
    "monkeyocr": "monkey_ocr",
    "monkey_ocr": "monkey_ocr",
    "unlimited": "unlimited_ocr",
    "unlimited-ocr": "unlimited_ocr",
    "unlimited_ocr": "unlimited_ocr",
}


DEFAULT_MODEL_IDS = {
    "paddle_vl": "mlx-community/PaddleOCR-VL-1.6-4bit",
    "glm_ocr": "mlx-community/GLM-OCR-bf16",
    "hunyuan_ocr": "tencent/HunyuanOCR",
    "qwen3_vl": "Qwen/Qwen3-VL-2B-Instruct",
    "monkey_ocr": "zenosai/MonkeyOCRv2-B-Parsing",
}


DEFAULT_ENDPOINTS = {
    "paddle_vl": "mlx://local",
    "glm_ocr": "http://127.0.0.1:8080/chat/completions",
    "hunyuan_ocr": "http://127.0.0.1:8081/v1/chat/completions",
    "qwen3_vl": "http://127.0.0.1:8082/v1/chat/completions",
    "monkey_ocr": "http://127.0.0.1:8083/v1/chat/completions",
}


TRANSCRIPTION_PROMPT = """Read this ONE lighting-fixture RFQ page.
Transcribe only visible content. Preserve printed labels, values, units, punctuation,
table rows, and reading order. Never infer or complete missing information. Do not
evaluate OCR quality and do not add commentary. Return Markdown or one LABEL: VALUE
pair per line. Important labels include DESCRIPTION, DIMENSIONS, MATERIAL 1,
MATERIAL 2, FINISH, LAMPING, BULB QUANTITY, VOLTAGE, SHADE, SWITCH, CORD,
MOUNTING, FIXTURE QUANTITY, and NOTES.
Known fixture code: {known_fixture}
"""


class DocumentOCRBackend(Protocol):
    name: str

    def transcribe(self, image_paths: list[str], *, known_fixture: str | None = None) -> str:
        ...

    def close(self) -> None:
        ...


def canonical_backend_name(name: str) -> str:
    key = name.strip().lower()
    if key not in BACKEND_ALIASES:
        raise ValueError(f"unknown document OCR backend: {name}")
    return BACKEND_ALIASES[key]


def parse_backend_chain(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    raw_names = value.split(",") if isinstance(value, str) else list(value)
    chain: list[str] = []
    for raw_name in raw_names:
        name = canonical_backend_name(str(raw_name))
        if name not in chain:
            chain.append(name)
    return chain


def _image_data_uri(path: str) -> str:
    image_path = Path(path)
    mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _content_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        parts: list[str] = []
        for item in payload:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                value = item.get("text") or item.get("content")
                if value:
                    parts.append(str(value))
        return "\n".join(parts)
    if isinstance(payload, dict):
        for key in ("markdown_result", "md_results", "text", "content", "result", "output"):
            if payload.get(key):
                return _content_text(payload[key])
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                return _content_text(choice.get("message") or choice.get("text") or choice)
        json_result = payload.get("json_result")
        if json_result:
            return json.dumps(json_result, ensure_ascii=False)
    return ""


class OpenAICompatibleOCRBackend:
    """Small HTTP client for locally hosted document/OCR VLM servers."""

    name = "document_ocr"

    def __init__(
        self,
        endpoint: str,
        model_id: str,
        *,
        max_tokens: int = 4096,
        timeout: float = 300.0,
        api_key: str | None = None,
    ):
        self.endpoint = endpoint
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.api_key = api_key

    def _payload(self, image_paths: list[str], known_fixture: str | None) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": TRANSCRIPTION_PROMPT.format(known_fixture=known_fixture or "UNKNOWN")}
        ]
        content.extend(
            {"type": "image_url", "image_url": {"url": _image_data_uri(path)}}
            for path in image_paths
        )
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }

    def transcribe(self, image_paths: list[str], *, known_fixture: str | None = None) -> str:
        body = json.dumps(self._payload(image_paths, known_fixture)).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {exc.code} from {self.name}: {detail}") from exc
        return normalize_unlimited_output(_content_text(payload))

    def close(self) -> None:
        return None


class IsolatedMLXDocumentOCRBackend:
    """Adapt the crash-safe MLX transcription worker to the shared interface."""

    def __init__(self, name: str, model_id: str, *, max_tokens: int = 4096):
        self.name = name
        self._backend = IsolatedMlxUnlimitedOCRBackend(model_id, max_tokens=max_tokens)

    def transcribe(self, image_paths: list[str], *, known_fixture: str | None = None) -> str:
        return self._backend.transcribe(image_paths)

    def close(self) -> None:
        self._backend.close()


class PaddleOCRVLBackend(OpenAICompatibleOCRBackend):
    name = "paddle_vl"


class GLMOCRBackend(OpenAICompatibleOCRBackend):
    name = "glm_ocr"

    def _payload(self, image_paths: list[str], known_fixture: str | None) -> dict[str, Any]:
        if "/glmocr/parse" in self.endpoint.rstrip("/"):
            if len(image_paths) == 1:
                file_value: str | list[str] = _image_data_uri(image_paths[0])
            else:
                file_value = [_image_data_uri(path) for path in image_paths]
            return {"file": file_value, "model": self.model_id}
        return super()._payload(image_paths, known_fixture)


class HunyuanOCRBackend(OpenAICompatibleOCRBackend):
    name = "hunyuan_ocr"


class Qwen3VLOCRBackend(OpenAICompatibleOCRBackend):
    name = "qwen3_vl"


class MonkeyOCRBackend(OpenAICompatibleOCRBackend):
    name = "monkey_ocr"


BACKEND_CLASSES = {
    "paddle_vl": PaddleOCRVLBackend,
    "glm_ocr": GLMOCRBackend,
    "hunyuan_ocr": HunyuanOCRBackend,
    "qwen3_vl": Qwen3VLOCRBackend,
    "monkey_ocr": MonkeyOCRBackend,
}


def create_document_backend(
    name: str,
    *,
    endpoints: Mapping[str, str] | None = None,
    model_ids: Mapping[str, str] | None = None,
    max_tokens: int = 4096,
    timeout: float = 300.0,
    api_key: str | None = None,
    unlimited_model: str = "mlx-community/Unlimited-OCR-4bit",
) -> DocumentOCRBackend:
    canonical = canonical_backend_name(name)
    if canonical == "unlimited_ocr":
        return IsolatedMlxUnlimitedOCRBackend(unlimited_model, max_tokens=max_tokens)
    endpoint_map = {**DEFAULT_ENDPOINTS, **dict(endpoints or {})}
    model_map = {**DEFAULT_MODEL_IDS, **dict(model_ids or {})}
    if endpoint_map[canonical].startswith("mlx://"):
        return IsolatedMLXDocumentOCRBackend(
            canonical,
            model_map[canonical],
            max_tokens=max_tokens,
        )
    backend_class = BACKEND_CLASSES[canonical]
    return backend_class(
        endpoint_map[canonical],
        model_map[canonical],
        max_tokens=max_tokens,
        timeout=timeout,
        api_key=api_key,
    )


def _spec_richness(page: PageData) -> int:
    upper = page.text.upper()
    return sum(
        label in upper
        for label in ("DESCRIPTION", "DIMENSIONS", "MATERIAL", "FINISH", "LAMPING", "SHADE", "VOLTAGE")
    )


def _fixture_pages(
    pages: list[PageData],
    fixture_id: str,
    page_numbers: list[int],
    *,
    max_pages: int,
) -> list[PageData]:
    by_page = {page.number: page for page in pages}
    exact = [
        by_page[number]
        for number in page_numbers
        if number in by_page
        and by_page[number].image_path
        and fixture_id in by_page[number].fixture_codes
    ]
    pool = exact or [
        by_page[number]
        for number in page_numbers
        if number in by_page and by_page[number].image_path
    ]
    candidates: list[PageData] = []
    specs = [page for page in pool if page.page_role in {"spec", "manufacturer_datasheet"}]
    drawings = [page for page in pool if page.page_role == "drawing"]
    if specs:
        candidates.append(max(specs, key=_spec_richness))
    if drawings:
        candidates.append(max(drawings, key=_spec_richness))
    return candidates[:max_pages]


def supplement_with_document_backups(
    pages: list[PageData],
    roster: Iterable[tuple[str, list[int]]],
    *,
    chain: str | Iterable[str],
    endpoints: Mapping[str, str] | None = None,
    model_ids: Mapping[str, str] | None = None,
    max_tokens: int = 4096,
    max_pages_per_fixture: int = 2,
    timeout: float = 300.0,
    api_key: str | None = None,
    unlimited_model: str = "mlx-community/Unlimited-OCR-4bit",
    backends: Mapping[str, DocumentOCRBackend] | None = None,
) -> list[str]:
    """Try independent OCR models in order until each page has usable evidence."""
    names = parse_backend_chain(chain)
    warnings: list[str] = []
    active: dict[str, DocumentOCRBackend] = dict(backends or {})
    owned: set[str] = set()
    try:
        for fixture_id, page_numbers in roster:
            for page in _fixture_pages(
                pages,
                fixture_id,
                page_numbers,
                max_pages=max_pages_per_fixture,
            ):
                attempt_errors: list[str] = []
                accepted = False
                for name in names:
                    try:
                        backend = active.get(name)
                        if backend is None:
                            backend = create_document_backend(
                                name,
                                endpoints=endpoints,
                                model_ids=model_ids,
                                max_tokens=max_tokens,
                                timeout=timeout,
                                api_key=api_key,
                                unlimited_model=unlimited_model,
                            )
                            active[name] = backend
                            owned.add(name)
                        text = normalize_unlimited_output(
                            backend.transcribe([str(page.image_path)], known_fixture=fixture_id)
                        )
                    except Exception as exc:
                        attempt_errors.append(f"{name}: {exc}")
                        continue
                    if not usable_unlimited_output(text, page_role=page.page_role):
                        attempt_errors.append(f"{name}: low-quality output rejected")
                        continue
                    page.supplemental_ocr[name] = text
                    if name == "unlimited_ocr":
                        page.unlimited_ocr_text = text
                    accepted = True
                    break
                if not accepted:
                    detail = "; ".join(attempt_errors) or "no backends configured"
                    warnings.append(
                        f"document OCR backups exhausted for {fixture_id} page {page.number}: {detail}"
                    )
    finally:
        for name in owned:
            active[name].close()
    return warnings
