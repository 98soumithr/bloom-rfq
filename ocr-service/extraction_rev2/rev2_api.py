"""HTTP wrapper around extraction_rev2 for n8n.

Run inside bloom-rfq-ocr-service-1 (reached via Caddy at https://rfq.bloomlightinggroup.com/rev2/):
    REV2_API_KEY=... PYTHONPATH=/opt/extraction_rev2/src uvicorn rev2_api:app --host 0.0.0.0 --port 8085

Flow (n8n side):
    POST   /v2/jobs                  {"project": "..."}      -> job_id
    POST   /v2/jobs/{id}/files       multipart "file" (x N)
    POST   /v2/jobs/{id}/start
    GET    /v2/jobs/{id}             poll until status is done / failed
    GET    /v2/jobs/{id}/files/{n}   download manifest entry n
    DELETE /v2/jobs/{id}             purge local copies

The manifest lists every output with its path RELATIVE to the Dropbox project
folder, so n8n only prefixes "<root>/<project>/" and uploads.

Jobs run one at a time (single worker thread), matching the production
decision of sequential, atomic jobs. Job folders are deleted by DELETE or after
JOB_TTL_HOURS, whichever comes first.
"""

from __future__ import annotations

import hmac
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pypdfium2 as pdfium
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from bloom_rfq.pipeline import extract, load_config, write_json
from bloom_rfq.schema import ExtractionResult
from bloom_rfq.workbook import WorkbookBuildError, build_factory_workbook

JOBS_ROOT = Path(os.environ.get("REV2_JOBS_ROOT", "/tmp/rev2_jobs"))
TEMPLATE = Path(
    os.environ.get(
        "REV2_TEMPLATE",
        "/opt/extraction_rev2/templates/Larger_line item sheet for factory that bloom made.xlsx",
    )
)
API_KEY = os.environ.get("REV2_API_KEY")  # required: n8n calls this over the public internet
JOB_TTL_HOURS = float(os.environ.get("REV2_JOB_TTL_HOURS", "24"))
CONTAINER = "Design Intent Specs Cut Sheet"

app = FastAPI(title="Bloom RFQ extraction rev2")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_queue: "queue.Queue[str]" = queue.Queue()
_worker_thread: threading.Thread | None = None

DROPBOX_ILLEGAL = re.compile(r'[\\/:*?"<>|]')


# ---------------------------------------------------------------- helpers
def safe_name(value: str) -> str:
    """Replace only characters Dropbox rejects. No other normalisation."""
    cleaned = DROPBOX_ILLEGAL.sub("_", value or "").strip().rstrip(".")
    return cleaned or "UNNAMED"


def _auth(key: str | None) -> None:
    # Fail closed: without a configured key the service refuses all job routes.
    if not API_KEY:
        raise HTTPException(status_code=503, detail="REV2_API_KEY not configured on server")
    if not key or not hmac.compare_digest(key, API_KEY):
        raise HTTPException(status_code=401, detail="bad or missing X-API-Key")


def _job_dir(job_id: str) -> Path:
    return JOBS_ROOT / job_id


def _save(job: dict) -> None:
    path = _job_dir(job["job_id"]) / "job.json"
    path.write_text(json.dumps(job, indent=2, default=str))


def _get(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return job


def _set(job: dict, **changes) -> None:
    with _lock:
        job.update(changes)
        job["updated_at"] = time.time()
        _save(job)


def _sweep_expired() -> None:
    if not JOBS_ROOT.exists():
        return
    cutoff = time.time() - JOB_TTL_HOURS * 3600
    for path in JOBS_ROOT.iterdir():
        if path.is_dir() and path.stat().st_mtime < cutoff:
            shutil.rmtree(path, ignore_errors=True)
            with _lock:
                _jobs.pop(path.name, None)


class _Manifest:
    """Collects outputs and keeps Dropbox-relative paths unique."""

    def __init__(self) -> None:
        self.entries: list[dict] = []
        self._seen: set[str] = set()

    def add(self, rel_path: str, local: Path, kind: str) -> None:
        if not local.exists():
            return
        candidate, n = rel_path, 2
        while candidate.casefold() in self._seen:
            stem, dot, ext = rel_path.rpartition(".")
            candidate = f"{stem} ({n}).{ext}" if dot else f"{rel_path} ({n})"
            n += 1
        self._seen.add(candidate.casefold())
        self.entries.append(
            {"index": len(self.entries), "path": candidate, "local": str(local), "kind": kind}
        )


def _split_pages(source: Path, pages: list[int], target: Path) -> None:
    src = pdfium.PdfDocument(str(source))
    out = pdfium.PdfDocument.new()
    try:
        indexes = [p - 1 for p in pages if 1 <= p <= len(src)]
        if not indexes:
            return
        out.import_pages(src, indexes)
        target.parent.mkdir(parents=True, exist_ok=True)
        out.save(str(target))
    finally:
        out.close()
        src.close()


# ---------------------------------------------------------------- worker
def _process(job: dict) -> None:
    job_dir = _job_dir(job["job_id"])
    out = job_dir / "out"
    folder = job["folder_name"]
    pdfs = [job_dir / "in" / name for name in job["files"]]
    multi = len(pdfs) > 1
    manifest = _Manifest()
    documents: list[dict] = []
    config = load_config(None, {"embed_images": True})

    for pdf in pdfs:
        stem = safe_name(pdf.stem)
        _set(job, stage=f"Reading {pdf.name}")
        work = job_dir / "work" / stem
        try:
            result, validation = extract(pdf, work, config=config)
        except Exception as exc:  # mirror cli.py: still emit a draft workbook
            result = ExtractionResult(str(pdf), [], [], warnings=[f"{type(exc).__name__}: {exc}"])
            validation = {
                "review_required": True,
                "fixture_count": 0,
                "fixture_issues": {},
                "pipeline_warnings": result.warnings,
            }

        _set(job, stage=f"Building sheet for {pdf.name}")
        sheet_name = f"{folder} Factory Sheet.xlsx" if not multi else f"{folder} Factory Sheet - {stem}.xlsx"
        sheet_path = out / "sheets" / stem / sheet_name
        # A document with no fixtures must not produce a sheet: an empty one
        # used to ship AND verify as passing, because verify()'s per-row loop
        # was an empty range (REICH, audit H3). But it must not kill the whole
        # job either. An attachment can legitimately carry no fixtures -- a
        # shop drawing, a rendering, a cover letter, a prior quote -- and
        # multi-attachment RFQs are the common shape. Grand Hyatt, 16 Nov 2026:
        # three PDFs, two extracted cleanly, and a one-page Revit drawing of
        # the LT-157 lamp took the entire run down with it.
        #
        # The try/except above this, which exists to tolerate one bad document,
        # cannot help: build_factory_workbook() is called outside it.
        try:
            report = build_factory_workbook(
                result,
                TEMPLATE,
                sheet_path,
                project_name=job["project"],
                review_required=bool(validation["review_required"]),
            )
        except WorkbookBuildError as exc:
            if pdf.suffix.lower() not in {".xlsx", ".xlsm"}:
                manifest.add(f"{CONTAINER}/{stem} ORIGINAL.pdf", pdf, "original")
            documents.append(
                {
                    "file": pdf.name,
                    "fixture_count": len(result.fixtures),
                    "review_required": True,
                    "workbook_ok": False,
                    "workbook_problems": [f"{type(exc).__name__}: {exc}"],
                    "pipeline_warnings": validation.get("pipeline_warnings"),
                    "flagged_items": sorted(validation.get("fixture_issues", {}).keys()),
                    "no_sheet_built": True,
                }
            )
            continue
        manifest.add(f"{CONTAINER}/Factory/{sheet_name}", sheet_path, "factory_sheet")
        # A spreadsheet source is never delivered. For a PDF the "original" is
        # the redacted cut sheet and safe to hand a factory; a schedule
        # workbook carries BIDDER 1..8, Unit Price and Extended Cost -- the
        # designer's bid comparison. Dropping those columns from the factory
        # sheet is not enough: shipping the original would hand the factory
        # eight competitors' numbers in full.
        is_sheet = pdf.suffix.lower() in {".xlsx", ".xlsm"}
        if not is_sheet:
            manifest.add(f"{CONTAINER}/{stem} ORIGINAL.pdf", pdf, "original")

        _set(job, stage=f"Preparing item folders for {pdf.name}")
        for fixture in result.fixtures:
            code = safe_name(fixture.fixture_id)
            item_pdf = out / "items" / stem / code / f"{code}.pdf"
            if is_sheet:
                # A schedule row is not a page: there is nothing to split, and
                # the manifest must not promise an item PDF that cannot exist.
                # The row already carries a flag saying no cut sheet was sent.
                continue
            try:
                _split_pages(pdf, fixture.pages, item_pdf)
            except Exception as exc:
                fixture.flags.append(f"item page split failed: {exc}")
            manifest.add(f"{CONTAINER}/Items/{code}/{code}.pdf", item_pdf, "item_pdf")
            if fixture.image_path and Path(fixture.image_path).exists():
                item_jpg = out / "items" / stem / code / f"{code}.jpg"
                item_jpg.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fixture.image_path, item_jpg)
                manifest.add(f"{CONTAINER}/Items/{code}/{code}.jpg", item_jpg, "item_image")

        review_json = out / "review" / f"{stem}.json"
        write_json(result, validation, review_json)
        manifest.add(f"_EXTRACTION_REVIEW - {stem}.json", review_json, "review_json")

        documents.append(
            {
                "file": pdf.name,
                "fixture_count": len(result.fixtures),
                "review_required": bool(validation["review_required"]),
                "workbook_ok": report.get("ok"),
                "workbook_problems": report.get("problems"),
                "pipeline_warnings": validation.get("pipeline_warnings"),
                "flagged_items": sorted(validation.get("fixture_issues", {}).keys()),
            }
        )

    # Fail the job only when NO document produced a sheet. One attachment with
    # no fixtures is ordinary and is recorded per-document above; an RFQ where
    # nothing at all could be read is a real failure and still fails.
    if documents and not any(not d.get("no_sheet_built") for d in documents):
        raise RuntimeError(
            "no factory sheet could be built from any attachment: "
            + "; ".join(
                f"{d['file']}: {(d.get('workbook_problems') or ['unknown'])[0]}"
                for d in documents
            )[:600]
        )
    _set(job, manifest=manifest.entries, documents=documents)


def _worker() -> None:
    while True:
        job_id = _queue.get()
        try:
            job = _jobs.get(job_id)
            if job is None:
                continue
            _set(job, status="running", started_at=time.time(), stage="Starting")
            _process(job)
            _set(job, status="done", stage="Ready", finished_at=time.time())
        except Exception as exc:
            job = _jobs.get(job_id)
            if job is not None:
                _set(
                    job,
                    status="failed",
                    stage="Needs attention",
                    error=f"{type(exc).__name__}: {exc}",
                    trace=traceback.format_exc()[-4000:],
                    finished_at=time.time(),
                )
        finally:
            job = _jobs.get(job_id)
            if job is not None:
                # Page renders are large and never uploaded.
                shutil.rmtree(_job_dir(job_id) / "work", ignore_errors=True)
            _queue.task_done()


def _startup() -> None:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    # A restart kills the worker thread; any unfinished job cannot resume.
    for path in JOBS_ROOT.glob("*/job.json"):
        try:
            job = json.loads(path.read_text())
        except Exception:
            continue
        if job.get("status") in {"created", "queued", "running"}:
            job.update(status="failed", stage="Needs attention", error="service restarted mid-job")
            path.write_text(json.dumps(job, indent=2))
        _jobs[job["job_id"]] = job
    global _worker_thread
    if _worker_thread is None or not _worker_thread.is_alive():
        _worker_thread = threading.Thread(target=_worker, daemon=True)
        _worker_thread.start()


@asynccontextmanager
async def _lifespan(_app):
    _startup()
    yield


# Works on both old and new Starlette (1.x removed @app.on_event).
app.router.lifespan_context = _lifespan


# ---------------------------------------------------------------- routes
class CreateJob(BaseModel):
    project: str


@app.get("/health")
def health() -> dict:
    worker = bool(_worker_thread and _worker_thread.is_alive())
    return {
        "ok": worker and bool(API_KEY) and TEMPLATE.is_file(),
        "worker_alive": worker,
        "key_configured": bool(API_KEY),
        "template_found": TEMPLATE.is_file(),
        "queued": _queue.qsize(),
    }


@app.post("/v2/jobs")
def create_job(body: CreateJob, x_api_key: str | None = Header(default=None)) -> dict:
    _auth(x_api_key)
    if not TEMPLATE.is_file():
        raise HTTPException(status_code=500, detail=f"template not found: {TEMPLATE}")
    project = (body.project or "").strip()
    if not project:
        raise HTTPException(status_code=422, detail="project is required")
    _sweep_expired()
    job_id = uuid.uuid4().hex[:12]
    (_job_dir(job_id) / "in").mkdir(parents=True)
    job = {
        "job_id": job_id,
        "project": project,  # original string, written to the sheet
        "folder_name": safe_name(project),  # Dropbox-safe folder name
        "status": "created",
        "stage": "Waiting for files",
        "files": [],
        "manifest": [],
        "documents": [],
        "created_at": time.time(),
    }
    with _lock:
        _jobs[job_id] = job
    _set(job)
    return {"job_id": job_id, "folder_name": job["folder_name"]}


@app.post("/v2/jobs/{job_id}/files")
async def add_file(
    job_id: str, file: UploadFile = File(...), x_api_key: str | None = Header(default=None)
) -> dict:
    _auth(x_api_key)
    job = _get(job_id)
    if job["status"] != "created":
        raise HTTPException(status_code=409, detail="job already started")
    data = await file.read()
    # A fixture schedule can arrive as a spreadsheet (Ritz Carlton Nizuc
    # Cancun, 17 Nov 2026: 18 fixtures, no cut sheets). Accepted only when the
    # name says spreadsheet AND the bytes say zip -- the name on its own is
    # the weak check that lets a mislabelled file through. The real suffix is
    # kept because pipeline.extract() dispatches on it; renaming to .pdf would
    # hand the workbook to the PDF reader.
    upload_name = Path(file.filename or "upload.pdf").name
    suffix = Path(upload_name.lower()).suffix
    is_sheet = suffix in {".xlsx", ".xlsm"} and data[:2] == b"PK"
    if not is_sheet and b"%PDF" not in data[:1024]:
        raise HTTPException(status_code=415, detail=f"not a PDF: {file.filename}")
    ext = suffix if is_sheet else ".pdf"
    name = safe_name(upload_name)
    if not name.lower().endswith(ext):
        name += ext
    stem, n = name[: -len(ext)], 2
    while name.casefold() in {f.casefold() for f in job["files"]}:
        name = f"{stem} ({n}){ext}"
        n += 1
    (_job_dir(job_id) / "in" / name).write_bytes(data)
    _set(job, files=job["files"] + [name])
    return {"job_id": job_id, "file": name, "count": len(job["files"])}


@app.post("/v2/jobs/{job_id}/start")
def start_job(job_id: str, x_api_key: str | None = Header(default=None)) -> dict:
    _auth(x_api_key)
    job = _get(job_id)
    if job["status"] != "created":
        return {"job_id": job_id, "status": job["status"]}  # idempotent
    if not job["files"]:
        raise HTTPException(status_code=422, detail="no PDFs uploaded")
    _set(job, status="queued", stage="Waiting to start")
    _queue.put(job_id)
    return {"job_id": job_id, "status": "queued", "position": _queue.qsize()}


@app.get("/v2/jobs/{job_id}")
def job_status(job_id: str, x_api_key: str | None = Header(default=None)) -> dict:
    _auth(x_api_key)
    job = _get(job_id)
    public = {k: v for k, v in job.items() if k != "trace"}
    public["manifest"] = [
        {k: v for k, v in entry.items() if k != "local"} for entry in job.get("manifest", [])
    ]
    public["elapsed_seconds"] = round(time.time() - job.get("started_at", time.time()))
    return public


@app.get("/v2/jobs/{job_id}/files/{index}")
def download(job_id: str, index: int, x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    job = _get(job_id)
    entries = job.get("manifest", [])
    if job["status"] != "done" or not 0 <= index < len(entries):
        raise HTTPException(status_code=404, detail="no such output")
    entry = entries[index]
    return FileResponse(entry["local"], filename=Path(entry["path"]).name)


@app.delete("/v2/jobs/{job_id}")
def delete_job(job_id: str, x_api_key: str | None = Header(default=None)) -> dict:
    _auth(x_api_key)
    job = _get(job_id)
    if job["status"] in {"queued", "running"}:
        raise HTTPException(status_code=409, detail="job still running")
    shutil.rmtree(_job_dir(job_id), ignore_errors=True)
    with _lock:
        _jobs.pop(job_id, None)
    return {"deleted": job_id}
