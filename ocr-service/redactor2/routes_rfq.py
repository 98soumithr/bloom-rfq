"""
FastAPI routes for the RFQ extraction test flow.

Mount in ocr-service main.py:
    from routes_rfq import router as rfq_router
    app.include_router(rfq_router)

Three endpoints, deliberately separate so failures are isolatable:
  /rfq/profile   Pass 0 only. No model calls, no cost. Run this first.
  /rfq/extract   Pass 0 + 1 + 2. Items JSON + run report. No file written.
  /rfq/sheet     Items JSON -> populated Bloom workbook, verified or refused.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from extract_rfq import extract_rfq
from page_router import detect_schedule_pages, geometry_rhythm, route_pdf
from sheet_writer import SheetWriteError, generate_sheet

router = APIRouter(prefix="/rfq", tags=["rfq"])

TEMPLATE_PATH = Path(os.environ.get(
    "BLOOM_TEMPLATE_PATH", "/app/templates/bloom_factory_sheet.xlsx"))
WORK_DIR = Path(os.environ.get("BLOOM_WORK_DIR", tempfile.gettempdir()))


class SheetRequest(BaseModel):
    items: list[dict[str, Any]]
    view: str = Field(default="factory", pattern="^(factory|client|internal)$")
    # spec20 = Build Spec v2's confirmed 20 columns in v2's order (default).
    # spec25 = template geometry plus the six missing columns.
    # template19 = the template's own geometry, unchanged.
    columns: str = Field(default="spec20",
                         pattern="^(spec20|spec25|template19)$")
    project_name: str | None = None
    filename: str | None = None


def _spool(payload: bytes, name: str | None) -> Path:
    if payload[:5] != b"%PDF-":
        raise HTTPException(400, "not a PDF")
    target = WORK_DIR / f"in_{uuid.uuid4().hex[:8]}.pdf"
    target.write_bytes(payload)
    return target


@router.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": TEMPLATE_PATH.exists(),
        "template": str(TEMPLATE_PATH),
        "api_key_present": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "model": os.environ.get("BLOOM_CLAUDE_MODEL", "claude-sonnet-4-6"),
    }


@router.post("/profile")
async def profile(file: UploadFile = File(...)) -> JSONResponse:
    """Pass 0 only: page routing, text-health, OCR recovery. Costs nothing.

    Run this on a new RFQ before spending an extraction. If a page lands in a
    lane that looks wrong, fixing it here is free.
    """
    path = _spool(await file.read(), file.filename)
    try:
        profiles = route_pdf(path)
        return JSONResponse({
            "source_filename": file.filename,
            "page_count": len(profiles),
            "lanes": {lane: sum(1 for p in profiles if p.lane == lane)
                      for lane in ("TEXT", "OCR", "VISION", "DRAWING", "SKIP")},
            "schedule_pages": detect_schedule_pages(profiles),
            "page_rhythm": geometry_rhythm(profiles),
            "pages": [p.to_dict() for p in profiles],
        })
    finally:
        path.unlink(missing_ok=True)


@router.post("/extract")
async def extract(file: UploadFile = File(...)) -> JSONResponse:
    """PDF in, per-item records plus a run report out. No side effects."""
    payload = await file.read()
    path = _spool(payload, file.filename)
    try:
        result = await extract_rfq(payload, source_path=str(path))
    except Exception as exc:
        raise HTTPException(500, f"extraction failed: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)
    result["source_filename"] = file.filename
    return JSONResponse(result)


def _unlink(path: Path) -> None:
    path.unlink(missing_ok=True)


@router.post("/sheet")
async def sheet(request: SheetRequest,
                background: BackgroundTasks) -> FileResponse:
    """Items in, populated Bloom workbook out. Verified or refused."""
    if not TEMPLATE_PATH.exists():
        raise HTTPException(500, f"template missing at {TEMPLATE_PATH}")

    name = request.filename or f"rfq_{request.view}_{uuid.uuid4().hex[:8]}.xlsx"
    if not name.endswith(".xlsx"):
        name += ".xlsx"
    output = WORK_DIR / name

    try:
        report = generate_sheet(
            request.items, template_path=TEMPLATE_PATH, output_path=output,
            view=request.view, columns=request.columns,
            project_name=request.project_name,
        )
    except SheetWriteError as exc:
        raise HTTPException(400, str(exc)) from exc

    if not report["ok"]:
        # Fail closed: an unverified workbook is never returned.
        output.unlink(missing_ok=True)
        raise HTTPException(500, {"message": "verification failed",
                                  "report": report})

    # FileResponse needs the file to exist while it streams, so cleanup runs
    # after the response is sent. Without this, every generated workbook --
    # client-derived data -- accumulates in the container until a rebuild.
    background.add_task(_unlink, output)

    return FileResponse(
        output,
        media_type=("application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"),
        filename=name,
        headers={"X-Bloom-Items": str(report["items_written"]),
                 "X-Bloom-Rows-Inserted": str(report["rows_inserted"])},
    )
