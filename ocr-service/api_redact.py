"""
HTTP wrapper around redact_lighting_pdfs.py.

The redactor is a CLI: PDF in, four files out in an output directory. n8n cannot
shell out, so this exposes it as a route the same way the folder builder was
exposed. Nothing about the redaction logic lives here -- this only moves bytes
in and out and parses the CSV report.

Mount on the existing service:
    from api_redact import router as redact_router
    app.include_router(redact_router)

Or standalone for testing:
    uvicorn api_redact:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /redactor/health     is the script present, is Tesseract there
    POST /redactor/run        PDF in, redacted PDF + report + review PDF out
    GET  /redactor/download/{job_id}/{which}
"""
from __future__ import annotations

import base64
import csv
import io
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

# Where the redactor lives on the container.
SCRIPT = Path(os.environ.get("REDACTOR_PATH", "/app/redactor/redact_lighting_pdfs.py"))
WORK = Path("/tmp/redact_jobs")
WORK.mkdir(parents=True, exist_ok=True)

# The local build can call Ollama for logo proposals. There is no Ollama on this
# server, so vision is off by default -- the README is explicit that without it
# "logo coverage is not guaranteed", which is a flag for the report, not a
# failure. Set REDACTOR_VISION=1 if Ollama is ever added.
VISION_DEFAULT = os.environ.get("REDACTOR_VISION", "0") in ("1", "true", "yes")

router = APIRouter()


@router.get("/redactor/health")
def health() -> dict:
    out = {
        "script": str(SCRIPT),
        "script_present": SCRIPT.exists(),
        "vision_default": VISION_DEFAULT,
    }
    try:
        r = subprocess.run(["tesseract", "--version"],
                           capture_output=True, text=True, timeout=10)
        out["tesseract"] = r.stdout.splitlines()[0] if r.returncode == 0 else None
    except Exception as exc:
        out["tesseract"] = f"missing: {exc}"
    for mod in ("PIL", "pytesseract", "pypdfium2"):
        try:
            __import__(mod)
            out[mod] = True
        except Exception:
            out[mod] = False
    out["ok"] = bool(out["script_present"] and out.get("tesseract")
                     and out.get("pypdfium2"))
    return out


@router.post("/redactor/run")
async def run(
    file: UploadFile = File(...),
    dpi: int = Form(200),
    vision: bool = Form(VISION_DEFAULT),
    pages: str = Form(""),
    review_pdf: bool = Form(True),
):
    """Redact one PDF.

    Returns the redacted PDF as base64 plus the parsed CSV report. The review
    PDF is returned as a download link rather than inline -- it renders the
    ORIGINAL page with outlines, so it must never be mistaken for the deliverable
    and must never be OCR'd to judge quality.
    """
    if not SCRIPT.exists():
        return JSONResponse(status_code=503, content={
            "ok": False,
            "error": f"redactor not installed at {SCRIPT}",
            "hint": "docker cp the redactor folder to /app/redactor"})

    job_id = uuid.uuid4().hex[:12]
    job = WORK / job_id
    src_dir, out_dir = job / "in", job / "out"
    src_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = src_dir / (file.filename or "input.pdf")
    src.write_bytes(await file.read())
    in_mb = round(src.stat().st_size / 1e6, 2)

    cmd = [sys.executable, str(SCRIPT), str(src), "--output-dir", str(out_dir),
           "--dpi", str(int(dpi))]
    if not vision:
        cmd.append("--no-vision")
    if not review_pdf:
        cmd.append("--no-review-pdf")
    if pages.strip():
        cmd += ["--pages", pages.strip()]

    started = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=1800, cwd=str(SCRIPT.parent))
    except subprocess.TimeoutExpired:
        return JSONResponse(status_code=504, content={
            "ok": False, "job_id": job_id, "error": "redactor timed out at 30 min"})
    elapsed = round(time.time() - started, 1)

    redacted = _find(out_dir, "_redacted.pdf")
    report = _find(out_dir, "_report.csv")
    review = _find(out_dir, "_review.pdf")
    learned = _find(out_dir, "_learned.txt")

    if not redacted:
        # The 7 MB ladder fails the run rather than emitting a larger file, so a
        # missing output is a real outcome, not just a crash. Surface stderr.
        return JSONResponse(status_code=500, content={
            "ok": False, "job_id": job_id, "elapsed_s": elapsed,
            "error": "no redacted PDF produced",
            "returncode": proc.returncode,
            "stderr": proc.stderr[-3000:],
            "stdout": proc.stdout[-1500:]})

    rows, pages_total, review_pages, leak_pages = _parse_report(report)
    out_mb = round(redacted.stat().st_size / 1e6, 2)

    return {
        "ok": True,
        "job_id": job_id,
        "source": src.name,
        "elapsed_s": elapsed,
        "size_mb_in": in_mb,
        "size_mb_out": out_mb,
        "over_7mb": out_mb > 7.0,
        "vision_used": vision,
        "pages": pages_total,
        "pages_needing_review": review_pages,
        "leaks": leak_pages,                    # the only thing that matters
        "report": rows,
        "learned_names": (learned.read_text(errors="replace").splitlines()
                          if learned else []),
        "redacted_pdf_b64": base64.b64encode(redacted.read_bytes()).decode(),
        "redacted_filename": redacted.name,
        "review_pdf_url": f"/redactor/download/{job_id}/review" if review else None,
        "stderr_tail": proc.stderr[-600:] if proc.stderr else "",
    }


@router.get("/redactor/download/{job_id}/{which}")
def download(job_id: str, which: str):
    out_dir = WORK / job_id / "out"
    suffix = {"redacted": "_redacted.pdf", "review": "_review.pdf",
              "report": "_report.csv", "learned": "_learned.txt"}.get(which)
    if not suffix:
        return JSONResponse(status_code=400, content={"error": "unknown file"})
    f = _find(out_dir, suffix)
    if not f:
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(f, filename=f.name)


@router.delete("/redactor/{job_id}")
def cleanup(job_id: str):
    shutil.rmtree(WORK / job_id, ignore_errors=True)
    return {"ok": True, "removed": job_id}


def _find(d: Path, suffix: str) -> Path | None:
    if not d.exists():
        return None
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name.endswith(suffix):
            return p
    return None


def _parse_report(path: Path | None):
    """Parse the per-page CSV.

    Two columns, and the difference matters: review_reason is a LEAK -- identity
    still readable on the redacted page. notes is machine chatter (what vision
    declined, rejected boxes) and is NOT a leak.
    """
    if not path or not path.exists():
        return [], 0, 0, []
    rows = list(csv.DictReader(io.StringIO(path.read_text(errors="replace"))))
    leaks = []
    review = 0
    for r in rows:
        reason = (r.get("review_reason") or "").strip()
        if reason:
            review += 1
            leaks.append({"page": r.get("page"), "reason": reason[:300]})
    return rows, len(rows), review, leaks


app = FastAPI(title="Bloom RFQ — redactor")
app.include_router(router)
