from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

from .schema import PageData
from .dimension_geometry import dimension_callouts


PRINTABLE_RE = re.compile(r"[A-Za-z0-9]")


def text_health(text: str) -> float:
    if not text or len(text.strip()) < 12:
        return 0.0
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    printable = sum(c.isprintable() and c != "�" for c in chars) / len(chars)
    useful = sum(c.isalnum() or c in "-/#.:()\"'&,+?" for c in chars) / len(chars)
    controls = sum(ord(c) < 32 and c not in "\n\r\t" for c in text) / max(1, len(text))
    tokens = re.findall(r"\S+", text)
    lexical_words = sum(bool(re.search(r"[A-Za-z]{3}", token)) for token in tokens) / max(1, len(tokens))
    cid_penalty = min(0.7, text.lower().count("(cid:") / max(1, len(text) / 30))
    lexical = min(1.0, len(PRINTABLE_RE.findall(text)) / 80)
    encoding_penalty = min(0.85, controls * 30 + max(0.0, 0.28 - lexical_words))
    return max(0.0, min(1.0, printable * 0.35 + useful * 0.35 + lexical * 0.3 - cid_penalty - encoding_penalty))


def render_page(page, out_path: Path, dpi: int = 220) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = page.get_size()
    scale = min(dpi / 72.0, math.sqrt(30_000_000 / max(1, width * height)))
    bitmap = page.render(scale=scale)
    try:
        bitmap.to_pil().save(out_path)
    finally:
        bitmap.close()
    return out_path


def _native_words(page) -> list[dict[str, Any]]:
    return [dict(text=w['text'], bbox=(w['x0'], w['top'], w['x1'], w['bottom']),
                 block=0, line=round(w['top']), word=i)
            for i, w in enumerate(page.dedupe_chars().extract_words())]


def _tesseract_ocr(image_path: Path, page_width: float, page_height: float, languages: str) -> tuple[str, list[dict[str, Any]]]:
    try:
        import pytesseract
        from pytesseract import Output
    except Exception as exc:  # pragma: no cover - optional executable/package
        raise RuntimeError("Tesseract OCR is unavailable") from exc

    image = Image.open(image_path)
    original_width, original_height = image.size
    rotation = 0
    try:
        orientation = pytesseract.image_to_osd(image, output_type=Output.DICT, timeout=20)
        if float(orientation.get("orientation_conf", 0)) >= 3:
            rotation = int(orientation.get("rotate", 0)) % 360
            image = image.rotate(-rotation, expand=True)
    except (pytesseract.TesseractError, RuntimeError):
        # Sparse drawings often have too few letters for orientation detection.
        pass
    data = pytesseract.image_to_data(image, lang=languages, output_type=Output.DICT, config="--psm 11", timeout=90)
    sx = page_width / original_width
    sy = page_height / original_height
    def original_point(x, y):
        if rotation == 90:
            return y, original_height - x
        if rotation == 180:
            return original_width - x, original_height - y
        if rotation == 270:
            return original_width - y, x
        return x, y
    words: list[dict[str, Any]] = []
    lines: dict[tuple[int, int, int], list[str]] = {}
    for i, raw in enumerate(data.get("text", [])):
        text = str(raw).strip()
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1
        if not text or conf < 15:
            continue
        left = float(data["left"][i])
        top = float(data["top"][i])
        width = float(data["width"][i])
        height = float(data["height"][i])
        corners = [original_point(x, y) for x in (left, left+width) for y in (top, top+height)]
        bbox = (min(x for x,y in corners)*sx, min(y for x,y in corners)*sy,
                max(x for x,y in corners)*sx, max(y for x,y in corners)*sy)
        words.append(
            {
                "text": text,
                "bbox": bbox,
                "confidence": max(0.0, min(1.0, conf / 100)),
                "block": int(data.get("block_num", [0])[i]),
                "line": int(data.get("line_num", [0])[i]),
                "word": int(data.get("word_num", [0])[i]),
            }
        )
        key = (
            int(data.get("block_num", [0])[i]),
            int(data.get("par_num", [0])[i]),
            int(data.get("line_num", [0])[i]),
        )
        lines.setdefault(key, []).append(text)
    text = "\n".join(" ".join(parts) for _, parts in sorted(lines.items()))
    # Sparse OCR is good for locating fields, but it can drop a small token in
    # the middle of a technical row (for example the height in W x D x H).
    # Dense OCR reads those rows as a unit. Add only its dimension rows so the
    # stronger reading is available without duplicating whole descriptions.
    dense_text = pytesseract.image_to_string(image, lang=languages, config="--psm 6", timeout=90)
    dense_dimension_rows: list[str] = []
    dimension_row = re.compile(
        r"(?i)^\s*(OVERALL DIMENSIONS|OTHER DIMENSIONS|SHADE(?:/DIFFUSER)? DIMENSIONS|DIMENSIONS|"
        r"FIXTURE HEIGHT|O/A HEIGHT|WIDTH|HEIGHT|DEPTH|BASE|CANOPY|BACKPLATE)\s+(.+\d.*)$"
    )
    for line in dense_text.splitlines():
        match = dimension_row.match(line)
        if match:
            dense_dimension_rows.append(f"{match.group(1)}: {match.group(2).strip()}")
    if dense_dimension_rows:
        text += "\n" + "\n".join(dense_dimension_rows)
    if re.search(r"(?im)^\s*QTY\s*$", text) and not re.search(r"(?i)\bQTY\s*\d", text):
        if dense_text.strip():
            text = text + "\n" + dense_text
    return text, words


def _paddle_ocr(image_path: Path, page_width: float, page_height: float) -> tuple[str, list[dict[str, Any]]]:
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PaddleOCR is unavailable") from exc
    ocr = PaddleOCR(use_doc_orientation_classify=True, use_doc_unwarping=True, use_textline_orientation=True)
    result = ocr.predict(str(image_path))
    image = Image.open(image_path)
    sx, sy = page_width / image.width, page_height / image.height
    lines: list[str] = []
    words: list[dict[str, Any]] = []
    for page_result in result:
        payload = getattr(page_result, "json", None)
        payload = payload() if callable(payload) else payload
        payload = payload or {}
        rec_texts = payload.get("rec_texts") or payload.get("res", {}).get("rec_texts") or []
        rec_scores = payload.get("rec_scores") or payload.get("res", {}).get("rec_scores") or []
        rec_boxes = payload.get("rec_boxes") or payload.get("res", {}).get("rec_boxes") or []
        for index, text in enumerate(rec_texts):
            text = str(text).strip()
            if not text:
                continue
            score = float(rec_scores[index]) if index < len(rec_scores) else 0.75
            box = rec_boxes[index] if index < len(rec_boxes) else None
            bbox = None
            if box is not None and len(box) >= 4:
                flat = list(box)
                if len(flat) == 4 and not isinstance(flat[0], (list, tuple)):
                    x0, y0, x1, y1 = map(float, flat)
                else:
                    xs = [float(p[0]) for p in flat]
                    ys = [float(p[1]) for p in flat]
                    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                bbox = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
            lines.append(text)
            words.append({"text": text, "bbox": bbox, "confidence": score, "block": index, "line": index, "word": 0})
    return "\n".join(lines), words


def ingest_pdf(
    pdf_path: str | Path,
    work_dir: str | Path,
    *,
    dpi: int = 220,
    languages: str = "eng",
    minimum_health: float = 0.62,
    ocr_backend: str = "auto",
) -> list[PageData]:
    pdf_path = Path(pdf_path)
    work_dir = Path(work_dir)
    pages_dir = work_dir / "pages"
    if not 72 <= dpi <= 600:
        raise ValueError("render DPI must be between 72 and 600")
    if ocr_backend not in {"auto", "tesseract"}:
        raise ValueError("The private pipeline supports local Tesseract OCR only")
    pages: list[PageData] = []
    with pdfplumber.open(pdf_path) as document, pdfium.PdfDocument(str(pdf_path)) as rendered:
        for index, page in enumerate(document.pages, start=1):
            errors = []
            try:
                native_text = page.dedupe_chars().extract_text() or ""
                words = _native_words(page)
            except Exception as exc:
                native_text, words = "", []
                errors.append(f"native extraction failed: {type(exc).__name__}")
            health = text_health(native_text)
            render = rendered[index - 1]
            try:
                image_path = render_page(render, pages_dir / f"page_{index:04d}.png", dpi)
                width, height = render.get_size()
            finally:
                render.close()
            # Large image regions may contain specifications even when a page
            # has a healthy native header. Route these hybrid pages through OCR.
            image_area = sum(abs((i['x1']-i['x0']) * (i['bottom']-i['top'])) for i in page.images)
            needs_ocr = health < minimum_health or len(native_text.strip()) < 550 or image_area > width*height*.2
            text, source = native_text, "native_text"
            if needs_ocr:
                try:
                    candidate, candidate_words = _tesseract_ocr(image_path, width, height, languages)
                    candidate_health = text_health(candidate)
                    if candidate_health >= minimum_health:
                        # Do not append damaged CID text or duplicate word boxes.
                        text, words, health, source = candidate, candidate_words, candidate_health, "tesseract"
                        if text_health(native_text) >= minimum_health:
                            additions = [line for line in native_text.splitlines() if line.strip() and line.strip().casefold() not in candidate.casefold()]
                            text += "\n" + "\n".join(additions)
                    elif health < minimum_health:
                        errors.append("OCR yielded no reliable text")
                except Exception as exc:
                    errors.append(f"OCR failed: {exc}")
            if errors:
                source += ": " + " | ".join(errors)
            pages.append(PageData(number=index, width=width, height=height, text=text,
                                  words=words, text_source=source, health=health,
                                  image_path=str(image_path), dimension_callouts=dimension_callouts(page)))
    return pages
