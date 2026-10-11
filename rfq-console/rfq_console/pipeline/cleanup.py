"""Stage 12 — clean up.

Server jobs are deleted as soon as their files are downloaded (redact / extract). This stage
retries any delete that did not go through, and records when the local run files will be purged
(RETENTION_DAYS after the run finishes; the maintenance task does the purge and records it).
"""
from __future__ import annotations

import time

from ..clients.extraction import ExtractionClient
from ..clients.redactor import RedactorClient
from .context import RunContext


def pending_server_jobs(ctx: RunContext) -> list[dict]:
    jobs = []
    red = ctx.load_progress("redact") or {}
    j = red.get("job") or {}
    if j.get("job_id"):
        jobs.append({"service": "redaction", "job_id": j["job_id"], "deleted": bool(j.get("deleted"))})
    ext = ctx.load_progress("extract") or {}
    for key, e in (ext.get("docs") or {}).items():
        if e.get("job_id"):
            jobs.append({"service": "extraction", "job_id": e["job_id"], "deleted": bool(e.get("deleted")), "key": key})
    return jobs


def run(ctx: RunContext) -> dict:
    s = ctx.settings
    jobs = pending_server_jobs(ctx)
    retried = []
    todo = [j for j in jobs if not j["deleted"]]
    if todo:
        red = ctx.load_progress("redact") or {}
        ext = ctx.load_progress("extract") or {}
        with RedactorClient(s.redactor_url) as rc, ExtractionClient(s.extraction_url, s.extraction_api_key) as ec:
            for j in todo:
                ok = rc.delete(j["job_id"]) if j["service"] == "redaction" else ec.delete(j["job_id"])
                j["deleted"] = ok
                retried.append(j)
                if ok and j["service"] == "redaction":
                    red["job"]["deleted"] = True
                elif ok:
                    ext["docs"][j["key"]]["deleted"] = True
        if red:
            ctx.save_progress("redact", red)
        if ext:
            ctx.save_progress("extract", ext)
    purge_after = time.time() + s.retention_days * 86400
    left = [j for j in jobs if not j["deleted"]]
    ctx.log(f"{len(jobs) - len(left)}/{len(jobs)} server job(s) deleted"
            + (f" ({len(retried)} retried now)" if retried else "")
            + (f"; {len(left)} could not be deleted (the services' own TTL/purge will remove them)" if left else "")
            + f"; local files kept for {s.retention_days:g} day(s)", stage="cleanup", level="warn" if left else "info")
    return {"server_jobs": jobs, "retried": len(retried), "not_deleted": len(left), "purge_after": purge_after,
            "retention_days": s.retention_days}


def summary_line(out: dict) -> str:
    n = len(out.get("server_jobs", []))
    return f"{n - out.get('not_deleted', 0)}/{n} server job(s) deleted, local files kept {out.get('retention_days', 0):g} d"
