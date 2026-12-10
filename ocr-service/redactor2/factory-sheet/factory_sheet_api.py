"""Bloom legacy factory-sheet API.

This endpoint populates Bloom's larger factory workbook template without
rebuilding or restyling it. Fixture quantity is sourced only from the explicit
fixture-level `quantity` field. Lamp, bulb, socket, or shade quantities remain
inside the lamping text and are never promoted to factory quantity.

Run inside the OCR container:
    python -m uvicorn factory_sheet_api:app --host 0.0.0.0 --port 8083
"""

from __future__ import annotations

import base64
import io
import os
import re
from copy import copy
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
from PIL import Image as PILImage
from pydantic import BaseModel, Field


VERSION = "bloom-legacy-factory-1.0.0"
TEMPLATE_PATH = Path(
    os.getenv(
        "BLOOM_FACTORY_TEMPLATE",
        "/app/factory-sheet/Larger_line_item_sheet_for_factory.xlsx",
    )
)
DATA_START_ROW = 12
DATA_END_ROW = 52
MAX_ITEMS = DATA_END_ROW - DATA_START_ROW + 1

app = FastAPI(title="Bloom Factory Workbook", version=VERSION)


class SheetRequest(BaseModel):
    items: list[dict[str, Any]] = Field(min_length=1)
    project_name: str = "PROJECT NAME"
    filename: str | None = None


def _unwrap(value: Any) -> Any:
    if isinstance(value, dict) and "value" in value:
        return value.get("value")
    return value


def _field(item: dict[str, Any], key: str, *aliases: str) -> Any:
    fields = item.get("fields") if isinstance(item.get("fields"), dict) else {}
    for candidate in (key, *aliases):
        if candidate in item:
            value = _unwrap(item.get(candidate))
            if value not in (None, ""):
                return value
        if candidate in fields:
            value = _unwrap(fields.get(candidate))
            if value not in (None, ""):
                return value
    return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"[ \t]+", " ", str(value)).strip()
    return text or None


def _fixture_quantity(item: dict[str, Any]) -> int | float | None:
    """Return only an explicit fixture quantity.

    Do not inspect lamping or any other descriptive field. That is the exact
    separation required by Bloom's local workbook behavior.
    """
    value = _field(item, "quantity", "fixture_quantity", "order_quantity")
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value if value > 0 else None
    text = str(value).strip().replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        number = float(text)
        if number <= 0:
            return None
        return int(number) if number.is_integer() else number
    return None


def _first_image_b64(item: dict[str, Any]) -> str | None:
    for key in ("image_b64", "photo_b64", "image_base64"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.split(",", 1)[-1]
    images = item.get("images")
    if isinstance(images, list) and images:
        first = images[0]
        if isinstance(first, str):
            return first.split(",", 1)[-1]
        if isinstance(first, dict):
            value = first.get("b64") or first.get("data") or first.get("base64")
            if isinstance(value, str) and value.strip():
                return value.split(",", 1)[-1]
    return None


def _add_image(ws, row: int, encoded: str) -> None:
    try:
        raw = base64.b64decode(encoded, validate=False)
        source = PILImage.open(io.BytesIO(raw))
        source.load()
        if source.mode not in {"RGB", "RGBA"}:
            source = source.convert("RGB")
        source.thumbnail((285, 190), PILImage.Resampling.LANCZOS)
        stream = io.BytesIO()
        source.save(stream, format="PNG", optimize=True)
        stream.seek(0)
        image = XLImage(stream)
        image.width, image.height = source.size
        ws.add_image(image, f"A{row}")
    except Exception as exc:
        raise ValueError(f"invalid image for row {row}: {exc}") from exc


def _combined_dimensions(item: dict[str, Any]) -> str | None:
    spec = _text(_field(item, "dimensions_spec", "dimensions"))
    drawing = _text(_field(item, "dimensions_drawing"))
    if spec and drawing and spec.casefold() != drawing.casefold():
        return f"{spec}\nDRAWING: {drawing}"
    return spec or drawing


def _remarks(item: dict[str, Any]) -> str | None:
    # Keep the factory-editable REMARKS column blank unless the extractor
    # explicitly returned a remarks value. General source notes are not remarks
    # and do not fit the legacy column without destroying its layout.
    return _text(_field(item, "remarks"))


def build_workbook(payload: SheetRequest) -> tuple[bytes, int]:
    if not TEMPLATE_PATH.is_file():
        raise FileNotFoundError(f"factory template not found: {TEMPLATE_PATH}")
    if len(payload.items) > MAX_ITEMS:
        raise ValueError(
            f"template supports {MAX_ITEMS} fixtures; received {len(payload.items)}"
        )

    workbook = load_workbook(TEMPLATE_PATH)
    ws = workbook.active
    ws["G5"] = _text(payload.project_name) or "PROJECT NAME"
    ws["K9"] = date.today()
    ws["K9"].number_format = "yyyy-mm-dd"

    # Preserve the template formulas, table, fills, protection, terms, and its
    # existing crating illustration. Clear only user-populated data columns.
    for row in range(DATA_START_ROW, DATA_END_ROW + 1):
        for column in (*range(1, 11), 11, 12, 18, 19):
            ws.cell(row, column).value = None
        ws.cell(row, 13).value = f"=J{row}*K{row}+L{row}"
        ws.cell(row, 14).value = f"=IFERROR(M{row}/J{row},0)"
        ws.cell(row, 16).value = f"=O{row}*J{row}"
        ws.cell(row, 17).value = f"=IFERROR(O{row}/N{row},0)"
    ws["Q53"] = "=IFERROR(O53/N53,0)"

    image_count = 0
    for offset, item in enumerate(payload.items):
        row = DATA_START_ROW + offset
        values = {
            2: _text(_field(item, "fixture_type", "item_name")),
            3: _text(_field(item, "spec_number", "anchor_code", "fixture_id", "item_code")),
            4: _text(_field(item, "blg_number", "blg_no")),
            5: _text(_field(item, "description", "detailed_description")),
            6: _text(_field(item, "material", "base_metal")),
            7: _text(_field(item, "finish")),
            8: _text(_field(item, "lamping")),
            9: _combined_dimensions(item),
            10: _fixture_quantity(item),
            19: _remarks(item),
        }
        for column, value in values.items():
            ws.cell(row, column).value = value

        remarks_cell = ws.cell(row, 19)
        remarks_alignment = copy(remarks_cell.alignment)
        remarks_alignment.wrap_text = True
        remarks_alignment.vertical = "center"
        remarks_cell.alignment = remarks_alignment

        encoded = _first_image_b64(item)
        if encoded:
            _add_image(ws, row, encoded)
            image_count += 1

    # Keep the template's calculated columns live in Excel.
    try:
        workbook.calculation.fullCalcOnLoad = True
        workbook.calculation.forceFullCalc = True
        workbook.calculation.calcMode = "auto"
    except AttributeError:
        pass

    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue(), image_count


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": VERSION,
        "template_present": TEMPLATE_PATH.is_file(),
        "template": str(TEMPLATE_PATH),
        "capacity": MAX_ITEMS,
    }


@app.post("/v1/sheet")
def create_sheet(payload: SheetRequest):
    try:
        workbook_bytes, image_count = build_workbook(payload)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"factory workbook failed: {type(exc).__name__}: {exc}",
        ) from exc

    requested = Path(payload.filename or f"{payload.project_name}_FACTORY.xlsx").name
    filename = requested if requested.lower().endswith(".xlsx") else f"{requested}.xlsx"
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
        "X-Bloom-Fixture-Count": str(len(payload.items)),
        "X-Bloom-Embedded-Images": str(image_count),
        "X-Bloom-Generator-Version": VERSION,
    }
    return StreamingResponse(
        io.BytesIO(workbook_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers=headers,
    )
