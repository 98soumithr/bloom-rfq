from __future__ import annotations

import multiprocessing as mp
import re
import time
from html import unescape
from pathlib import Path
from typing import Any, Iterable

from ..schema import PageData


DET_RE = re.compile(r"<\|det\|>([^<\s]+)(?:\s*\[[^\]]*\])?\s*<\|/det\|>(.*)", re.DOTALL)


def normalize_unlimited_output(raw: str) -> str:
    """Remove layout control tokens while retaining readable table rows."""
    def table_text(match: re.Match[str]) -> str:
        rows: list[str] = []
        for row in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", match.group(0)):
            cells = [
                re.sub(r"(?is)<[^>]+>", "", unescape(cell)).strip()
                for cell in re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", row)
            ]
            cells = [cell for cell in cells if cell]
            if len(cells) >= 2:
                rows.append(f"{cells[0].rstrip(':')}: {cells[1]}")
            elif cells:
                rows.append(cells[0])
        return "\n".join(rows)

    raw = re.sub(r"(?is)<table[^>]*>.*?</table>", table_text, raw or "")
    blocks: list[str] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        detected = DET_RE.match(line)
        if detected:
            line = detected.group(2).strip()
        line = re.sub(r"<\|/?(?:det|grounding|ref)\|>", "", line).strip()
        if not line:
            continue
        line = unescape(re.sub(r"(?is)<[^>]+>", "", line)).strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and all(re.fullmatch(r":?-{2,}:?", cell or "-") for cell in cells):
                continue
            if len(cells) == 2 and cells[0] and cells[1]:
                line = f"{cells[0]}: {cells[1]}"
        blocks.append(line)
    return "\n".join(blocks).strip()


RFQ_LABEL_RE = re.compile(
    r"(?im)^\s*(?:DESCRIPTION|DIMENSIONS|OVERALL DIMENSIONS|MATERIAL(?:\s*[12])?|"
    r"FINISH|LAMPING|BULB QUANTITY|SOCKET TYPE|VOLTAGE|SHADE(?: MATERIAL| FINISH| DIMENSIONS)?)"
    r"\s*(?::\s*.*)?$"
)


def usable_unlimited_output(text: str, *, page_role: str) -> bool:
    normalized = normalize_unlimited_output(text)
    if len(normalized) < 20:
        return False
    upper = normalized.upper()
    if ("GROUND TRUTH" in upper and "OCR RESULT" in upper) or "ACCORDING TO RULE" in upper:
        return False
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    if len(lines) >= 12 and len(set(lines)) / len(lines) < 0.35:
        return False
    if page_role in {"spec", "manufacturer_datasheet"} and len(RFQ_LABEL_RE.findall(normalized)) < 2:
        return False
    return True


def _spec_richness(page: PageData) -> int:
    return sum(
        token in page.text.upper()
        for token in ("DESCRIPTION", "DIMENSIONS", "MATERIAL", "FINISH", "LAMPING", "BULB QUANTITY", "SHADE")
    )


class MlxUnlimitedOCRBackend:
    name = "unlimited_ocr_mlx"

    def __init__(self, model_id: str, *, max_tokens: int = 8192):
        from mlx_vlm import load

        self.max_tokens = max_tokens
        self.model, self.processor = load(model_id)

    def transcribe(self, image_paths: list[str]) -> str:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        task = "Multi page parsing." if len(image_paths) > 1 else "document parsing."
        prompt = apply_chat_template(
            self.processor,
            self.model.config,
            task,
            num_images=len(image_paths),
        )
        result = generate(
            self.model,
            self.processor,
            prompt,
            image=[str(path) for path in image_paths],
            max_tokens=self.max_tokens,
            temperature=0.0,
            base_size=1024,
            image_size=640,
            cropping=True,
        )
        return normalize_unlimited_output(str(getattr(result, "text", result)))


def _mlx_worker(connection: Any, model_id: str, max_tokens: int) -> None:
    try:
        backend = MlxUnlimitedOCRBackend(model_id, max_tokens=max_tokens)
        connection.send(("ready", None))
    except BaseException as exc:  # pragma: no cover - runtime/hardware dependent
        try:
            connection.send(("load_error", f"{type(exc).__name__}: {exc}"))
        finally:
            connection.close()
        return
    try:
        while True:
            message = connection.recv()
            if message[0] == "close":
                return
            _, image_paths = message
            try:
                connection.send(("result", backend.transcribe(image_paths)))
            except BaseException as exc:  # pragma: no cover - runtime/hardware dependent
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


class IsolatedMlxUnlimitedOCRBackend:
    """Keep Metal inference out of the main extraction process."""

    name = "unlimited_ocr_mlx"

    def __init__(
        self,
        model_id: str,
        *,
        max_tokens: int = 8192,
        load_timeout: float = 1800.0,
        group_timeout: float = 1200.0,
    ):
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self._connection = parent
        self._process = context.Process(
            target=_mlx_worker,
            args=(child, model_id, max_tokens),
            name="bloom-rfq-unlimited-ocr",
            daemon=True,
        )
        self._group_timeout = group_timeout
        self._failed_reason: str | None = None
        self._process.start()
        child.close()
        status, payload = self._receive(load_timeout, "loading Unlimited-OCR")
        if status != "ready":
            self.close()
            raise RuntimeError(str(payload or "Unlimited-OCR worker failed to start"))

    def _receive(self, timeout: float, operation: str) -> tuple[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._connection.poll(0.25):
                try:
                    return self._connection.recv()
                except EOFError:
                    break
            if not self._process.is_alive():
                break
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
            reason = f"Unlimited-OCR worker timed out while {operation}"
        else:
            reason = f"Unlimited-OCR worker exited while {operation} (exit code {self._process.exitcode})"
        self._failed_reason = reason
        raise RuntimeError(reason)

    def transcribe(
        self,
        image_paths: list[str],
        *,
        known_fixture: str | None = None,
    ) -> str:
        # The shared document-OCR interface supplies the fixture code for
        # prompt-aware backends. Unlimited-OCR has a fixed parsing prompt, so
        # it intentionally ignores this optional context.
        del known_fixture
        if self._failed_reason:
            raise RuntimeError(self._failed_reason)
        try:
            self._connection.send(("transcribe", image_paths))
        except (BrokenPipeError, EOFError, OSError) as exc:
            self._failed_reason = f"Unlimited-OCR worker unavailable: {exc}"
            raise RuntimeError(self._failed_reason) from exc
        status, payload = self._receive(self._group_timeout, "transcribing a fixture group")
        if status == "result":
            return str(payload or "")
        raise RuntimeError(str(payload or "Unlimited-OCR inference failed"))

    def close(self) -> None:
        if getattr(self, "_process", None) is None:
            return
        if self._process.is_alive():
            try:
                self._connection.send(("close",))
            except (BrokenPipeError, EOFError, OSError):
                pass
            self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
        self._connection.close()


def supplement_fixture_pages(
    pages: list[PageData],
    roster: Iterable[tuple[str, list[int]]],
    *,
    model_id: str,
    max_tokens: int = 8192,
    max_pages_per_fixture: int = 4,
    backend: Any | None = None,
) -> list[str]:
    """Append quality-gated, single-page OCR to authoritative fixture pages."""
    warnings: list[str] = []
    by_page = {page.number: page for page in pages}
    owns_backend = backend is None
    if backend is None:
        try:
            backend = IsolatedMlxUnlimitedOCRBackend(model_id, max_tokens=max_tokens)
        except Exception as exc:
            return [f"Unlimited-OCR unavailable: {exc}"]
    try:
        for fixture_id, page_numbers in roster:
            exact = [
                by_page[number]
                for number in page_numbers
                if number in by_page
                and by_page[number].image_path
                and fixture_id in by_page[number].fixture_codes
            ]
            pool = exact or [by_page[number] for number in page_numbers if number in by_page and by_page[number].image_path]
            specs = [page for page in pool if page.page_role in {"spec", "manufacturer_datasheet"}]
            drawings = [page for page in pool if page.page_role == "drawing"]
            candidates: list[PageData] = []
            if specs:
                candidates.append(max(specs, key=_spec_richness))
            if drawings:
                candidates.append(max(drawings, key=_spec_richness))
            candidates = candidates[:max_pages_per_fixture]
            if not candidates:
                continue
            for page in candidates:
                try:
                    transcription = normalize_unlimited_output(
                        backend.transcribe([str(page.image_path)])
                    )
                except Exception as exc:
                    warnings.append(f"Unlimited-OCR failed for {fixture_id} page {page.number}: {exc}")
                    break
                if not usable_unlimited_output(transcription, page_role=page.page_role):
                    warnings.append(f"Unlimited-OCR rejected low-quality output for {fixture_id} page {page.number}")
                    continue
                # Keep supplemental OCR separate from baseline text. Rules can
                # compare candidates without letting one OCR stream become a
                # continuation of a field from another stream.
                page.unlimited_ocr_text = transcription
                page.supplemental_ocr["unlimited_ocr"] = transcription
    finally:
        if owns_backend:
            backend.close()
    return warnings
