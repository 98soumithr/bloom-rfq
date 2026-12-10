"""Bloom lighting-spec redaction API.

Wraps `redact_lighting_pdfs_linux.py` so n8n can call it. The redaction logic
itself is untouched; this module only handles HTTP, temp files, and shaping the
response the workflow already reads.

Run inside the OCR container:
    python -m uvicorn redact_api:app --host 0.0.0.0 --port 8084
"""

from __future__ import annotations

import base64
import os
import shutil
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

import redact_lighting_pdfs_linux as engine


VERSION = "bloom-redact-raster-1.0.0"

app = FastAPI(title="Bloom Lighting Redaction", version=VERSION)


def _run_options(dpi: int, vision: bool, provider: str, model: str | None,
                 ollama_url: str, vision_timeout: int, pages: str | None,
                 output_dir: str, max_output_mb: float,
                 strict_size: bool) -> SimpleNamespace:
    """Build the argument object `process_pdf` expects.

    `process_pdf` was written against argparse. Rather than restructure working
    redaction code to suit an HTTP caller, hand it the same shape it already
    knows. Every attribute it reads is set explicitly here so a future field
    added to the CLI fails loudly rather than silently defaulting.
    """
    resolved = model or (engine.DEFAULT_ANTHROPIC_MODEL
                         if provider == "anthropic" else "qwen3-vl:4b-instruct")
    return SimpleNamespace(
        dpi=dpi,
        pages=pages,
        no_vertical=False,
        no_vision=not vision,
        model=resolved,
        ollama_url=ollama_url,
        vision_timeout=vision_timeout,
        output_dir=output_dir,
        max_output_mb=max_output_mb,
        strict_size=strict_size,
    )


@app.get("/health")
def health():
    key_present = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    return {
        "status": "ok",
        "version": VERSION,
        "engine": "raster (PDFium render + white-box composite)",
        "vision_provider": engine.VISION_PROVIDER,
        "anthropic_key_present": key_present,
        "max_output_mb": engine.MAX_OUTPUT_BYTES / 1_000_000,
    }


@app.post("/v1/redact")
async def redact(
    file: UploadFile = File(...),
    dpi: int = Form(200),
    vision: bool = Form(True),
    vision_provider: str = Form("anthropic"),
    model: str | None = Form(None),
    ollama_url: str = Form("http://127.0.0.1:11434"),
    vision_timeout: int = Form(300),
    pages: str | None = Form(None),
    max_output_mb: float = Form(7.0),
    strict_size: bool = Form(False),
):
    payload = await file.read()
    if not payload:
        raise HTTPException(400, "empty upload")

    provider = (vision_provider or "anthropic").strip().lower()
    if provider not in {"anthropic", "ollama"}:
        raise HTTPException(400, f"unknown vision_provider: {vision_provider}")
    engine.VISION_PROVIDER = provider

    workdir = Path(tempfile.mkdtemp(prefix="bloom_redact_"))
    try:
        source = workdir / (Path(file.filename or "input.pdf").name or "input.pdf")
        if source.suffix.lower() != ".pdf":
            source = source.with_suffix(".pdf")
        source.write_bytes(payload)

        outdir = workdir / "out"
        outdir.mkdir()
        args = _run_options(dpi, vision, provider, model, ollama_url,
                            vision_timeout, pages, str(outdir),
                            max_output_mb, strict_size)

        try:
            out_path, report, size_info = engine.process_pdf(args, source)
        except Exception as exc:
            raise HTTPException(
                500,
                f"redaction failed: {type(exc).__name__}: {exc}\n"
                + traceback.format_exc(limit=3),
            ) from exc

        pdf_bytes = Path(out_path).read_bytes()

        # The audit CSV the engine writes, returned alongside the PDF. Without
        # it the workflow has a redacted file and no record of what was taken
        # out of it, which is not a package anyone should send to a factory.
        report_path = Path(size_info.get("report_csv") or "")
        report_csv_b64 = (base64.b64encode(report_path.read_bytes()).decode()
                          if report_path.is_file() else None)

        # Counts per category, so the caller can confirm an identity was
        # actually removed rather than trusting a total.
        by_kind = dict(size_info.get("by_kind") or {})

        # A page is "covered" only if the engine reported on it. The workflow
        # cross-checks this against the pages the router found no text layer on;
        # a page absent here was never processed, and a redacted PDF that omits
        # a page is the silent miss the whole gate exists to catch.
        page_reports = [
            {
                "page": int(row["page"]),
                "status": row["status"],
                "strings_removed": int(row["redactions"]),
                "removed_by_kind": row.get("removed_by_kind", ""),
                "images_blanked": 0,
                "vision_used": bool(row["vision_used"]),
                "review_reason": row["review_reason"],
            }
            for row in report
        ]
        needing_review = [r["page"] for r in page_reports if r["status"] != "PASS"]
        total_removed = sum(r["strings_removed"] for r in page_reports)

        # Oversize is a document-level condition, not a page fault. The file is
        # still returned - the operator needs something to review, and Drive
        # has no size limit. It is surfaced so the run can never read as clean.
        oversize = bool(size_info.get("oversize"))

        return {
            "status": "oversize" if oversize else "ok",
            "source": file.filename,
            "pages": len(page_reports),
            "page_count": len(page_reports),
            "targets_identified": total_removed,
            "strings_removed": total_removed,
            "removed_by_kind": by_kind,
            "images_blanked": 0,
            "page_reports": page_reports,
            "pages_needing_review": needing_review,
            "review_required": bool(needing_review) or oversize,
            "output_oversize": oversize,
            "output_mb": round(len(pdf_bytes) / 1_000_000, 2),
            "max_output_mb": max_output_mb,
            "render_scale": size_info.get("scale"),
            "jpeg_quality": size_info.get("quality"),
            "input_bytes": len(payload),
            "output_bytes": len(pdf_bytes),
            "size_ratio": round(len(pdf_bytes) / len(payload), 3) if payload else None,
            "vision_used": any(r["vision_used"] for r in page_reports),
            "vision_provider": provider,
            "report_csv_b64": report_csv_b64,
            "pdf_base64": base64.b64encode(pdf_bytes).decode(),
        }
    finally:
        # Client RFQ data does not linger on disk after the response is built.
        shutil.rmtree(workdir, ignore_errors=True)
