"""
HTTP surface for the redactor.

Asynchronous by design. The old /redactor/run was an `async def` that called a
blocking subprocess.run, which stalls FastAPI's event loop: while a redaction
ran, every other route on port 8000 -- /rfq/assets, the health checks -- hung
with it. Here the work happens on a worker thread and n8n polls.

    POST   /redactor/v2/jobs              files[] + project_name -> {job_id}
    POST   /redactor/v2/jobs/json         base64 files in JSON (n8n cannot send
                                          a variable number of binaries)
    GET    /redactor/v2/jobs/{id}         status, stage, scorecard, flags
    GET    /redactor/v2/jobs/{id}/files/{name}   factory | review | report | log
    DELETE /redactor/v2/jobs/{id}         remove everything for this job
    GET    /redactor/v2/health
    POST   /redactor/v2/purge             TTL sweep for the NDA retention rule

Mount alongside the existing routers:
    from redactor2.api import router as redactor2_router
    app.include_router(redactor2_router)
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .claude import Claude
from .pipeline import cleanup_pages, run
from .policy import load as load_policy

WORK = Path(os.environ.get("REDACTOR2_WORK", "/var/lib/bloom-rfq/redact_jobs"))
try:
    WORK.mkdir(parents=True, exist_ok=True)
except Exception:                       # fall back if not writable yet
    WORK = Path("/tmp/redact2_jobs")
    WORK.mkdir(parents=True, exist_ok=True)

MAX_CONCURRENT = int(os.environ.get("REDACTOR2_WORKERS", "1"))
_slots = threading.Semaphore(MAX_CONCURRENT)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()

router = APIRouter()


def _set(jid: str, **kw) -> None:
    with _lock:
        _jobs.setdefault(jid, {}).update(kw)
        snap = {k: v for k, v in _jobs[jid].items() if k != "result"}
    # Status is also written to disk. It used to live only in memory, so when
    # Syracuse's large pages killed the process (exit 137) the restarted
    # service no longer knew the job existed, and n8n could only report
    # "unknown job". The job folder survives a restart; now its status does.
    try:
        d = WORK / jid
        if d.exists():
            (d / "status.json").write_text(json.dumps(snap, default=str))
    except Exception:
        pass


def _get(job_id: str) -> dict | None:
    with _lock:
        if job_id in _jobs:
            return dict(_jobs[job_id])
    # Not in memory: the service restarted since this job began. Say what is
    # actually known instead of "unknown job".
    d = WORK / job_id
    if not d.exists():
        return None
    try:
        snap = json.loads((d / "status.json").read_text())
    except Exception:
        snap = {"job_id": job_id, "created": d.stat().st_mtime}
    if (d / "result.json").exists():
        snap.update(status="done", stage="done",
                    result=json.loads((d / "result.json").read_text()))
        return snap
    last = snap.get("stage", "?")
    snap.update(status="failed", stage="failed",
                error=f"the redaction service restarted while this job was at "
                      f"stage '{last}' (usually memory on very large pages). "
                      f"Submit it again; nothing was sent to Dropbox.")
    return snap


def _worker(job_id: str, job_dir: Path, inputs: list[Path], project: str,
            suppress: list[dict] | None = None,
            add: list[dict] | None = None) -> None:
    started = time.time()
    _set(job_id, status="queued", stage="waiting for a slot")
    with _slots:
        _set(job_id, status="running", stage="ingest", started=started)
        try:
            result = run(job_dir, inputs, project,
                         progress=lambda s: _set(job_id, stage=s),
                         suppress=suppress, add=add)
            _set(job_id, status="done", stage="done", result=result,
                 elapsed_s=round(time.time() - started, 1))
        except Exception as exc:
            _set(job_id, status="failed", stage="failed",
                 error=f"{type(exc).__name__}: {exc}"[:400],
                 traceback=traceback.format_exc()[-3000:],
                 elapsed_s=round(time.time() - started, 1))


@router.get("/redactor/v2/health")
def health() -> dict:
    import subprocess
    out = {"work_dir": str(WORK), "workers": MAX_CONCURRENT,
           "policy_version": load_policy()["version"],
           "anthropic_key": Claude().available}
    try:
        r = subprocess.run(["tesseract", "--version"], capture_output=True,
                           text=True, timeout=10)
        out["tesseract"] = r.stdout.splitlines()[0] if r.returncode == 0 else None
    except Exception as exc:
        out["tesseract"] = f"missing: {exc}"
    for mod in ("PIL", "pytesseract", "pypdfium2", "pikepdf", "pdfplumber",
                "numpy", "httpx"):
        try:
            __import__(mod)
            out[mod] = True
        except Exception:
            out[mod] = False
    out["ok"] = bool(out.get("tesseract") and out.get("pypdfium2")
                     and out.get("pikepdf") and out["anthropic_key"])
    return out


@router.post("/redactor/v2/jobs")
async def create_job(files: list[UploadFile] = File(...),
                     project_name: str = Form(...),
                     suppress: str = Form(""),
                     add: str = Form("")):
    """Start a redaction. Returns immediately with a job id."""
    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK / job_id
    in_dir = job_dir / "in"
    in_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for f in files:
        name = Path(f.filename or "input.pdf").name     # never trust the name
        name = "".join(c for c in name if c.isalnum() or c in " ._-()")[:120]
        dest = in_dir / (name or f"input_{len(saved)}.pdf")
        data = await f.read()
        if not data:
            continue
        dest.write_bytes(data)
        saved.append(dest)

    if not saved:
        shutil.rmtree(job_dir, ignore_errors=True)
        return JSONResponse(status_code=422,
                            content={"ok": False,
                                     "error": "no file content received"})

    _set(job_id, job_id=job_id, project=project_name, status="queued",
         stage="queued", created=time.time(), inputs=[p.name for p in saved])
    # 26 Oct 2026: regions a reviewer marked "do not redact", as JSON:
    # [{"page": 16, "x0": .1, "y0": .2, "x1": .4, "y1": .5}, ...] with the
    # rectangle normalised 0-1. Malformed input is dropped rather than
    # failing the job: losing a suppression means a box stays painted, which
    # is the safe direction.
    _sup: list[dict] = []
    if suppress:
        try:
            parsed = json.loads(suppress)
            if isinstance(parsed, list):
                _sup = [r for r in parsed if isinstance(r, dict)]
        except ValueError:
            _sup = []
    _add: list[dict] = []
    if add:
        try:
            parsed = json.loads(add)
            if isinstance(parsed, list):
                _add = [r for r in parsed if isinstance(r, dict)]
        except ValueError:
            _add = []
    if _sup or _add:
        _set(job_id, suppressed=len(_sup), added=len(_add))
    threading.Thread(target=_worker,
                     args=(job_id, job_dir, saved, project_name, _sup, _add),
                     daemon=True).start()
    return {"ok": True, "job_id": job_id, "project": project_name,
            "files": [p.name for p in saved]}


class _JsonFile(BaseModel):
    name: str
    data_b64: str


class _JsonJob(BaseModel):
    project_name: str
    files: list[_JsonFile]


@router.post("/redactor/v2/jobs/json")
def create_job_json(body: _JsonJob):
    """Same as /jobs, but files arrive base64 in JSON.

    n8n's HTTP node cannot send a variable number of binary files as multipart,
    and an RFQ can arrive as one PDF or twelve. JSON has no such limit.
    """
    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK / job_id
    in_dir = job_dir / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for i, f in enumerate(body.files):
        name = Path(f.name or f"input_{i}.pdf").name
        name = "".join(c for c in name if c.isalnum() or c in " ._-()")[:120]
        if not name.lower().endswith(".pdf"):
            continue                    # non-PDFs are not RFQ content
        try:
            data = base64.b64decode(f.data_b64)
        except Exception:
            continue
        if not data:
            continue
        dest = in_dir / (name or f"input_{i}.pdf")
        if dest.exists():
            dest = in_dir / f"{dest.stem}_{i}{dest.suffix}"
        dest.write_bytes(data)
        saved.append(dest)
    if not saved:
        shutil.rmtree(job_dir, ignore_errors=True)
        return JSONResponse(status_code=422, content={
            "ok": False, "error": "no readable PDF content received"})
    _set(job_id, job_id=job_id, project=body.project_name, status="queued",
         stage="queued", created=time.time(), inputs=[p.name for p in saved])
    threading.Thread(target=_worker,
                     args=(job_id, job_dir, saved, body.project_name),
                     daemon=True).start()
    return {"ok": True, "job_id": job_id, "project": body.project_name,
            "files": [p.name for p in saved]}


@router.get("/redactor/v2/jobs/{job_id}")
def job_status(job_id: str):
    j = _get(job_id)
    if not j:
        return JSONResponse(status_code=404,
                            content={"ok": False, "error": "unknown job"})
    now = time.time()
    out = {"ok": True, "job_id": job_id, "project": j.get("project"),
           "status": j.get("status"), "stage": j.get("stage"),
           "elapsed_s": round(now - j.get("created", now), 1)}
    if j.get("status") == "done":
        r = j["result"]
        out.update({
            "pages_in": r["pages_in"], "pages_out": r["pages_out"],
            "pages_dropped": r["pages_dropped"], "boxes": r["boxes"],
            "box_rects": r.get("box_rects"),
            "entities": r["entities"], "flags": r["flags"],
            "flag_counts": r["flag_counts"],
            "scorecard": r.get("scorecard", {}),
            "templates": r.get("templates", {}),
            "keep_zones": r.get("keep_zones"),
            "blocked_by_keep_zone": r.get("blocked_by_keep_zone"),
            "size_mb": r["size_mb"], "over_cap": r["over_cap"],
            "correction_rounds": r["correction_rounds"],
            "claude": r["claude"], "errors": r["errors"],
            "timings_s": r["timings_s"], "policy_version": r["policy_version"],
            "needs_review": r.get("needs_review", True),
        })
    elif j.get("status") == "failed":
        out.update({"error": j.get("error"), "traceback": j.get("traceback")})
    return out


@router.get("/redactor/v2/jobs/{job_id}/files/{which}")
def job_file(job_id: str, which: str):
    j = _get(job_id)
    if not j or j.get("status") != "done":
        return JSONResponse(status_code=404,
                            content={"ok": False, "error": "not ready"})
    project = (j.get("project") or "PROJECT").strip()
    safe = "".join(c for c in project if c.isalnum() or c in " ._-()") or "PROJECT"
    mapping = {
        "factory": ("factory.pdf", f"{safe} FACTORY.pdf"),
        "review": ("review.pdf", "_REDACTION_REVIEW (INTERNAL ONLY).pdf"),
        "report": ("report.csv", "_REDACTION_REPORT.csv"),
        "log": ("log.txt", "_redaction_log.txt"),
        "result": ("result.json", "_redaction_result.json"),
        # 26 Oct 2026: the geometry of every box that shipped, so the console
        # can draw them over the page and let a human switch one off.
        "final_boxes": ("final_boxes.json", "_final_boxes.json"),
        "keep_zones": ("keep_zones.json", "_keep_zones.json"),
    }
    if which not in mapping:
        return JSONResponse(status_code=400,
                            content={"ok": False, "error": "unknown file"})
    src, download_name = mapping[which]
    path = WORK / job_id / src
    if not path.exists():
        return JSONResponse(status_code=404,
                            content={"ok": False, "error": f"{src} not found"})
    return FileResponse(path, filename=download_name)


@router.delete("/redactor/v2/jobs/{job_id}")
def delete_job(job_id: str, keep_result: bool = True):
    """Remove client files once they are safely in Dropbox."""
    job_dir = WORK / job_id
    if keep_result:
        cleanup_pages(job_dir)
        for p in ("merged.pdf", "words.json", "factory.pdf", "review.pdf"):
            (job_dir / p).unlink(missing_ok=True)
        shutil.rmtree(job_dir / "in", ignore_errors=True)
    else:
        shutil.rmtree(job_dir, ignore_errors=True)
    with _lock:
        _jobs.pop(job_id, None)
    return {"ok": True, "removed": job_id, "kept_result": keep_result}


def purge_old(hours: float | None = None) -> dict:
    """Safety net for the NDA retention rule."""
    cfg = load_policy()
    limit = (hours or cfg["retain_job_hours"]) * 3600
    now, removed = time.time(), []
    for d in WORK.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > limit:
                shutil.rmtree(d, ignore_errors=True)
                removed.append(d.name)
        except Exception:
            continue
    return {"removed": removed}


@router.post("/redactor/v2/purge")
def purge(hours: float = Form(None)):
    return purge_old(hours)
