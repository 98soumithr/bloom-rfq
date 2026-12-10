"""
routes_redact_v2.py — HTTP endpoints for the text-removal redaction engine.

Mounted alongside the existing /health and /ocr routes. Uses the same multipart
field name ("file") as /ocr so n8n calls stay consistent.

    GET  /v2/health   dependency + config check, no work done
    POST /v2/redact   JSON: base64 PDF + full run report
    POST /v2/pdf      the redacted PDF bytes directly

/v2/redact returns JSON rather than a file because the run report carries the
per-page review flags. Fail-loud needs those in the same response n8n branches
on, otherwise a flagged page can reach the FACTORY folder unnoticed.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

import redact_v2

router = APIRouter()

CONFIG_PATH = Path(os.environ.get("REDACT_CONFIG", "/app/redact_config.json"))
MAX_UPLOAD_BYTES = int(os.environ.get("REDACT_MAX_BYTES", 60 * 1024 * 1024))


def _load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Config not found at {CONFIG_PATH}. Running with no term "
                   "lists would silently under-redact. Refusing.",
        )
    try:
        return json.loads(CONFIG_PATH.read_text())
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Config is not valid JSON: {exc}")


@router.get("/v2/health")
def v2_health() -> JSONResponse:
    status: dict = {"ok": True, "engine": "text-removal", "checks": {}}

    for mod, label in (("pikepdf", "pikepdf"), ("pdfplumber", "pdfplumber")):
        try:
            m = __import__(mod)
            status["checks"][label] = getattr(m, "__version__", "present")
        except Exception as exc:  # noqa: BLE001
            status["checks"][label] = f"FAIL: {exc}"
            status["ok"] = False

    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
            status["checks"]["config"] = {
                "path": str(CONFIG_PATH),
                "design_firms": len(cfg.get("design_firms", [])),
                "manufacturers": len(cfg.get("manufacturers", [])),
                "keep_terms": len(cfg.get("keep_terms", [])),
                "use_claude": bool(cfg.get("use_claude", True)),
            }
        except Exception as exc:  # noqa: BLE001
            status["checks"]["config"] = f"FAIL: {exc}"
            status["ok"] = False
    else:
        status["checks"]["config"] = f"FAIL: missing at {CONFIG_PATH}"
        status["ok"] = False

    status["checks"]["anthropic_key_in_env"] = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return JSONResponse(status, status_code=200 if status["ok"] else 503)


def _process(upload: UploadFile, api_key: str | None):
    name = (upload.filename or "").lower()
    if not name.endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF input is accepted.")

    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"{len(raw)} bytes exceeds {MAX_UPLOAD_BYTES}.")

    cfg = _load_config()
    if api_key:
        cfg["_api_key"] = api_key

    tmp = Path(tempfile.mkdtemp(prefix="v2_"))
    src = tmp / Path(upload.filename).name
    src.write_bytes(raw)

    try:
        summary = redact_v2.run(src, tmp / "out", cfg)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(tmp, ignore_errors=True)
        # Never 200 on failure: a caller treating that as success would ship an
        # unredacted document.
        raise HTTPException(status_code=500,
                            detail=f"Redaction failed: {type(exc).__name__}: {exc}")

    return summary, Path(summary["output_pdf"]), tmp


@router.post("/v2/redact")
def v2_redact(
    file: UploadFile = File(...),
    x_anthropic_key: str | None = Header(default=None),
) -> JSONResponse:
    summary, out_pdf, tmp = _process(file, x_anthropic_key)
    try:
        return JSONResponse({
            **{k: v for k, v in summary.items() if k != "output_pdf"},
            "pdf_base64": base64.b64encode(out_pdf.read_bytes()).decode(),
        })
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@router.post("/v2/pdf")
def v2_pdf(
    file: UploadFile = File(...),
    x_anthropic_key: str | None = Header(default=None),
) -> Response:
    summary, out_pdf, tmp = _process(file, x_anthropic_key)
    try:
        return Response(
            content=out_pdf.read_bytes(),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{out_pdf.name}"',
                "X-Redact-Strings-Removed": str(summary["strings_removed"]),
                "X-Redact-Review-Required": str(summary["review_required"]).lower(),
                "X-Redact-Pages-Flagged":
                    ",".join(map(str, summary["pages_needing_review"])) or "none",
                "X-Redact-Size-Ratio": str(summary["size_ratio"]),
            },
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
