"""Machine API for n8n: ingest, deliveries, notifications. Auth: X-API-Key header."""
from __future__ import annotations

import hmac
import secrets
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import automail
from .db import dumps, loads
from .failures import StageFailure
from .pipeline import handnotes, notify
from .pipeline.context import RunContext
from .pipeline.deliver import INTERNAL_KINDS, NO_OVERWRITE_KINDS
from .pipeline.unpack import sha256_file

CHUNK = 1024 * 1024
DELIVERY_LEASE_S = 600


class DeliveredBody(BaseModel):
    ok: bool = True
    error: str | None = None
    # optional, additive: Dropbox's upload response {id, path_display, rev, size, content_hash};
    # when present, the verify stage checks size and content_hash against the local file.
    dropbox: dict | None = None


class MasterDoneBody(BaseModel):
    ok: bool = True
    error: str | None = None
    conflict: bool = False        # Dropbox refused the upload because the sheet changed since the download
    dropbox: dict | None = None   # Dropbox's upload response {id, path_display, rev, size}
    result: dict | None = None    # what /apply reported (rows, order numbers)


class SentBody(BaseModel):
    ok: bool = True
    error: str | None = None


def read_header_block(path: Path, limit: int = 512 * 1024) -> bytes:
    """Read only the RFC822 header block (up to the first blank line)."""
    out = bytearray()
    with path.open("rb") as fh:
        for line in fh:
            out += line
            if line in (b"\r\n", b"\n") or len(out) > limit:
                break
    return bytes(out)


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("r%Y%m%d-%H%M%S-") + secrets.token_hex(3)


def build_router(app_state) -> APIRouter:
    settings = app_state.settings
    db = app_state.db
    router = APIRouter(prefix=f"{settings.root_path}/api")

    def require_key(request: Request) -> None:
        key = request.headers.get("x-api-key", "")
        if not settings.ingest_api_key or not hmac.compare_digest(key.encode(), settings.ingest_api_key.encode()):
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    @router.post("/ingest", dependencies=[Depends(require_key)])
    async def ingest(eml: UploadFile, gmail_id: str | None = Form(None), gmail_label_ids: str | None = Form(None)):
        settings.ensure_dirs()
        tmp = settings.incoming_dir / f"{secrets.token_hex(8)}.eml"
        size = 0
        try:
            with tmp.open("wb") as out:
                while True:
                    chunk = await eml.read(CHUNK)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > settings.max_eml_bytes:
                        raise HTTPException(status_code=413, detail=f"email larger than {settings.max_eml_bytes} bytes")
                    out.write(chunk)
            if size == 0:
                raise HTTPException(status_code=400, detail="empty eml")
            headers = BytesParser(policy=policy.default).parsebytes(read_header_block(tmp), headersonly=True)
            sha = sha256_file(tmp)
            message_id = str(headers.get("Message-ID", "") or "").strip() or f"sha256:{sha}"
            existing = db.one("SELECT id, status FROM runs WHERE message_id = ?", (message_id,))
            if existing:
                tmp.unlink(missing_ok=True)
                return JSONResponse({"run_id": existing["id"], "status": existing["status"], "duplicate": True})
            gid = (gmail_id or "").strip()[:64] or None
            glabels = (gmail_label_ids or "").strip()[:500] or None
            auto_kind = automail.classify(headers, settings.alert_from)
            run_id = new_run_id()
            if auto_kind == "own_alert":
                return record_own_alert(run_id, message_id, headers, size, sha, gid, glabels)
            run_dir = settings.runs_dir / run_id
            run_dir.mkdir(parents=True)
            shutil.move(str(tmp), run_dir / "email.eml")

            def h(name: str) -> str:
                try:
                    return str(headers.get(name, "") or "")
                except Exception:
                    return ""

            try:
                with db.tx() as conn:  # run row + receive stage in one transaction (the worker may claim at once)
                    conn.execute(
                        """INSERT INTO runs (id, message_id, received_at, subject, from_addr, to_addr, email_date,
                               eml_bytes, eml_sha256, status, stage, stage_index, queued_at, pipeline_mode,
                               gmail_id, gmail_label_ids, auto_mail)
                           VALUES (?,?,?,?,?,?,?,?,?, 'queued', 'receive', 1, ?, ?, ?, ?, ?)""",
                        (run_id, message_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), h("Subject"),
                         h("From"), h("To"), h("Date"), size, sha, time.time(), settings.pipeline_mode,
                         gid, glabels, auto_kind),
                    )
                    now = time.time()
                    conn.execute("""INSERT INTO stages (run_id, stage, status, started_at, finished_at, summary, attempts)
                                    VALUES (?, 'receive', 'ok', ?, ?, ?, 1)""",
                                 (run_id, now, now, f"{size / 1024:,.0f} KB stored"))
            except sqlite3.IntegrityError:  # same Message-ID raced in
                shutil.rmtree(run_dir, ignore_errors=True)
                row = db.one("SELECT id, status FROM runs WHERE message_id = ?", (message_id,))
                return JSONResponse({"run_id": row["id"], "status": row["status"], "duplicate": True})
            db.add_event(run_id, f"Received from n8n ({size / 1024:,.0f} KB), Message-ID {message_id[:120]}"
                         + (f", Gmail id {gid}" if gid else ""), stage="receive")
            if auto_kind:
                db.add_event(run_id, f"This email is {automail.LABELS[auto_kind]}: it is analysed and listed, "
                             "but no alert will be sent for it", stage="receive", level="warn")
            if app_state.worker:
                app_state.worker.wake()
            return JSONResponse({"run_id": run_id, "status": "queued", "duplicate": False}, status_code=202)
        finally:
            tmp.unlink(missing_ok=True)
            await eml.close()

    def record_own_alert(run_id, message_id, headers, size, sha, gid, glabels) -> JSONResponse:
        """Our own alert came back through intake: a lightweight 'ignored' record, nothing else.
        The email itself is not kept, no stage runs and no alert is queued (that would loop)."""
        def h(name: str) -> str:
            try:
                return str(headers.get(name, "") or "")
            except Exception:
                return ""
        now = time.time()
        marker = h("X-RFQ-Console") or f"Auto-Submitted: {h('Auto-Submitted')}"
        try:
            db.execute(
                """INSERT INTO runs (id, message_id, received_at, subject, from_addr, to_addr, email_date, eml_bytes,
                       eml_sha256, status, reason_code, reason, queued_at, finished_at, pipeline_mode, gmail_id,
                       gmail_label_ids, auto_mail)
                   VALUES (?,?,?,?,?,?,?,?,?, 'ignored', 'own_alert', ?, ?, ?, ?, ?, ?, 'own_alert')""",
                (run_id, message_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), h("Subject"), h("From"),
                 h("To"), h("Date"), size, sha, f"Ignored: this is one of rfq-console's own alert emails ({marker}).",
                 now, now, settings.pipeline_mode, gid, glabels))
        except sqlite3.IntegrityError:
            row = db.one("SELECT id, status FROM runs WHERE message_id = ?", (message_id,))
            return JSONResponse({"run_id": row["id"], "status": row["status"], "duplicate": True})
        return JSONResponse({"run_id": run_id, "status": "ignored", "duplicate": False, "ignored": "own_alert"})

    @router.get("/runs/{run_id}", dependencies=[Depends(require_key)])
    def run_status(run_id: str):
        run = db.get_run(run_id)
        if not run:
            raise HTTPException(404, "run not found")
        return {k: run[k] for k in ("id", "status", "stage", "decision", "reason_code", "reason", "project_name",
                                    "item_count", "output_path", "purged_at")}

    # ---------------------------------------------------------------- deliveries
    @router.get("/deliveries/pending", dependencies=[Depends(require_key)])
    def deliveries_pending(limit: int = 50):
        now = time.time()
        rows = db.all(
            """SELECT d.* FROM deliveries d JOIN runs r ON r.id = d.run_id
               WHERE r.status = 'awaiting_delivery' AND d.status = 'pending' AND COALESCE(d.next_attempt_at, 0) <= ?
               ORDER BY r.queued_at, d.id LIMIT ?""", (now, min(limit, 200)))
        base = f"{settings.api_base_url or settings.console_base_url}{settings.root_path}/api/runs"
        out = []
        for r in rows:
            db.update("deliveries", r["id"], next_attempt_at=now + DELIVERY_LEASE_S)  # lease
            out.append({"run_id": r["run_id"], "file_id": r["id"], "kind": r["kind"], "dropbox_path": r["dropbox_path"],
                        "download_url": f"{base}/{r['run_id']}/files/{r['id']}", "bytes": r["bytes"],
                        "sha256": r["sha256"], "oversize": bool(r["oversize"]), "attempt": r["attempts"] + 1,
                        # additive (see docs/N8N_CONTRACT.md): upload with this Dropbox mode, autorename off;
                        # `internal` files go to "<Project>/_INTERNAL - do not send/". 7 Oct 2026: Factory/ files are
                        # "add" -- the same bytes are a no-op, different bytes at that path a conflict, never an
                        # overwrite (the team's own FINAL FACTORY copy lives in that folder).
                        "mode": "add" if r["kind"] in NO_OVERWRITE_KINDS else "overwrite",
                        "internal": r["kind"] in INTERNAL_KINDS,
                        "content_hash": r["content_hash"]})
        return {"files": out, "count": len(out)}

    @router.get("/runs/{run_id}/files/{file_id}", dependencies=[Depends(require_key)])
    def download_delivery(run_id: str, file_id: int):
        row = db.one("SELECT * FROM deliveries WHERE id = ? AND run_id = ?", (file_id, run_id))
        if not row:
            raise HTTPException(404, "file not found")
        path = (settings.runs_dir / run_id / row["local_path"]).resolve()
        if not str(path).startswith(str((settings.runs_dir / run_id).resolve())) or not path.exists():
            raise HTTPException(404, "file missing on disk")
        return FileResponse(path, filename=Path(row["dropbox_path"]).name, media_type="application/octet-stream",
                            headers={"X-Content-SHA256": row["sha256"], "X-Dropbox-Path": quote(row["dropbox_path"])})

    @router.post("/runs/{run_id}/files/{file_id}/delivered", dependencies=[Depends(require_key)])
    def delivered(run_id: str, file_id: int, body: DeliveredBody):
        row = db.one("SELECT * FROM deliveries WHERE id = ? AND run_id = ?", (file_id, run_id))
        if not row:
            raise HTTPException(404, "file not found")
        run = db.get_run(run_id)
        now = time.time()
        if row["status"] == "delivered":
            return {"ok": True, "status": "delivered", "already": True}
        if body.ok:
            db.update("deliveries", file_id, status="delivered", delivered_at=now, last_error=None,
                      dropbox_meta=dumps(body.dropbox) if body.dropbox else None)
            db.add_event(run_id, f"Uploaded to Dropbox: {row['dropbox_path']}", stage="deliver")
        else:
            attempts = row["attempts"] + 1
            err = (body.error or "unknown error")[:500]
            if attempts <= settings.delivery_max_retries:
                delay = settings.delivery_backoff_s[min(attempts - 1, len(settings.delivery_backoff_s) - 1)]
                db.update("deliveries", file_id, status="pending", attempts=attempts, last_error=err,
                          next_attempt_at=now + delay)
                db.add_event(run_id, f"Upload failed ({err}); retry {attempts}/{settings.delivery_max_retries} "
                             f"in {delay // 60 or 1} min: {row['dropbox_path']}", stage="deliver", level="warn")
                return {"ok": True, "status": "retry_scheduled", "retry_in_s": delay}
            db.update("deliveries", file_id, status="failed", attempts=attempts, last_error=err)
            if run and run["status"] == "awaiting_delivery":
                from .worker import Worker

                db.set_stage(run_id, "deliver", "failed", finished=True, summary=f"upload failed: {row['dropbox_path']}")
                backoff = ", ".join(f"{d // 60 or 1} min" for d in settings.delivery_backoff_s[:settings.delivery_max_retries])
                Worker(settings, db).handle_failure(
                    RunContext(settings, db, run_id), "deliver",
                    StageFailure("delivery_failed",
                                 f"n8n could not upload {row['dropbox_path']!r} to Dropbox: {err}",
                                 tried=[f"Retried the upload {settings.delivery_max_retries} times with back-off ({backoff})"]))
            return {"ok": True, "status": "failed"}
        remaining = db.one("SELECT COUNT(*) AS n FROM deliveries WHERE run_id = ? AND status != 'delivered'", (run_id,))["n"]
        if remaining == 0 and run and run["status"] == "awaiting_delivery":
            total = db.one("SELECT COUNT(*) AS n FROM deliveries WHERE run_id = ?", (run_id,))["n"]
            db.set_stage(run_id, "deliver", "ok", finished=True, summary=f"{total} file(s) confirmed in Dropbox")
            db.update_run(run_id, status="queued", queued_at=now)
            db.add_event(run_id, "All files confirmed by n8n", stage="deliver")
            if app_state.worker:
                app_state.worker.wake()
        return {"ok": True, "status": "delivered", "remaining": remaining}

    # ---------------------------------------------------------------- notifications
    # ---------------------------------------------------------------- master quote sheet (7 Oct 2026)
    @router.get("/master/pending", dependencies=[Depends(require_key)])
    def master_pending(limit: int = 1):
        """Runs whose rows still have to go on the Master Quote Sheet. One at a time by default: every one is a
        download -> edit -> upload of the same workbook."""
        now = time.time()
        rows = db.all(
            """SELECT m.* FROM master_log m JOIN runs r ON r.id = m.run_id
               WHERE m.status = 'pending' AND COALESCE(m.next_attempt_at, 0) <= ?
                 AND r.status NOT IN ('failed', 'skipped', 'ignored')
               ORDER BY m.created_at LIMIT ?""", (now, max(1, min(limit, 10))))
        out = []
        for r in rows:
            db.update("master_log", r["id"], next_attempt_at=now + 600)  # lease
            payload = loads(r["payload"], {})
            out.append({"run_id": r["run_id"], "sheet_path": settings.master_sheet_path,
                        "project": payload.get("project"), "attempt": r["attempts"] + 1})
        return {"items": out, "count": len(out)}

    @router.post("/master/{run_id}/apply", dependencies=[Depends(require_key)])
    async def master_apply(run_id: str, file: UploadFile):
        """The workbook n8n just downloaded -> the same workbook with this run's rows added (X-Master-Result)."""
        import json as _json
        from fastapi.responses import Response

        from . import master_sheet

        row = db.one("SELECT * FROM master_log WHERE run_id = ?", (run_id,))
        if not row:
            raise HTTPException(404, "no master sheet entry for this run")
        data = await file.read()
        try:
            new, result = master_sheet.apply(data, loads(row["payload"], {}))
        except Exception as exc:  # noqa: BLE001 - reported back to n8n, the run is not touched
            result, new = {"ok": False, "error": f"could not edit the workbook: {exc}"[:400]}, data
        return Response(content=new if result.get("ok") else b"",
                        status_code=200 if result.get("ok") else 422,
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"X-Master-Result": quote(_json.dumps(result)),
                                 "X-Master-Changed": "0" if result.get("already") else "1"})

    @router.post("/master/{run_id}/done", dependencies=[Depends(require_key)])
    def master_done(run_id: str, body: MasterDoneBody):
        row = db.one("SELECT * FROM master_log WHERE run_id = ?", (run_id,))
        if not row:
            raise HTTPException(404, "no master sheet entry for this run")
        now = time.time()
        if body.ok:
            res = body.result or {}
            db.update("master_log", row["id"], status="done", done_at=now, last_error=None,
                      result=dumps({**res, "dropbox": body.dropbox}))
            rows_txt = ", ".join(f"{w.get('project')} (row {w.get('row')}"
                                 + (f", {w['order_number']}" if w.get("order_number") else "") + ")"
                                 for w in res.get("rows") or [])
            db.add_event(run_id, "Master Quote Sheet: " + (rows_txt or "rows were already on the sheet")
                         + (f"; contact {res['contact']}" if res.get("contact") else "; no contact name found")
                         + (f"; the sheet already had {', '.join(res['similar'])}" if res.get("similar") else ""),
                         stage="deliver")
            return {"ok": True, "status": "done"}
        attempts = row["attempts"] + 1  # a conflict counts too: a sheet saved every few seconds never clears
        err = (body.error or "unknown error")[:500]
        if attempts < settings.master_sheet_max_attempts:
            delay = 60 if body.conflict else min(3600, 120 * 2 ** max(0, attempts - 1))
            db.update("master_log", row["id"], status="pending", attempts=attempts, last_error=err,
                      next_attempt_at=now + delay)
            if not body.conflict:
                db.add_event(run_id, f"Master Quote Sheet update failed ({err}); retry {attempts}/"
                             f"{settings.master_sheet_max_attempts}", stage="deliver", level="warn")
            return {"ok": True, "status": "retry_scheduled", "retry_in_s": delay}
        db.update("master_log", row["id"], status="failed", attempts=attempts, last_error=err)
        db.add_event(run_id, f"Master Quote Sheet NOT updated after {attempts} attempts ({err}); add the row(s) by "
                     "hand", stage="deliver", level="error")
        return {"ok": True, "status": "failed"}

    @router.get("/notifications/pending", dependencies=[Depends(require_key)])
    def notifications_pending(limit: int = 50):
        rows = notify.pending(db, min(limit, 200), settings)
        return {"notifications": [notify.to_json(settings, r) for r in rows], "count": len(rows)}

    @router.post("/notifications/{nid}/sent", dependencies=[Depends(require_key)])
    def notification_sent(nid: int, body: SentBody | None = None):
        row = db.one("SELECT * FROM notifications WHERE id = ?", (nid,))
        if not row:
            raise HTTPException(404, "notification not found")
        if row["status"] == "sent":
            return {"ok": True, "status": "sent", "already": True}
        if body is not None and not body.ok:
            attempts = (row["attempts"] or 0) + 1
            err = (body.error or "send failed")[:500]
            if attempts >= settings.notify_max_attempts:
                db.update("notifications", nid, error=err, attempts=attempts, status="failed")
                db.add_event(row["run_id"], f"Alert could not be sent after {attempts} attempts; given up: {err}",
                             stage="notify", level="error")
                return {"ok": True, "status": "failed", "attempts": attempts}
            db.update("notifications", nid, error=err, attempts=attempts)
            return {"ok": True, "status": "pending", "attempts": attempts}
        db.update("notifications", nid, status="sent", channel="n8n", sent_at=time.time(), error=None)
        return {"ok": True, "status": "sent"}

    # ------------------------------------------- handwritten notes, read back
    @router.post("/handnotes/apply", dependencies=[Depends(require_key)])
    async def handnotes_apply(scan: UploadFile = File(...), sheet: UploadFile = File(...),
                              project: str = Form(""), dropbox_path: str = Form(""),
                              run_id: str = Form("")):
        """n8n posts the new scan AND the sheet it just pulled from Dropbox.

        The sheet that comes in is the one that goes back out, with the notes
        added. The server never substitutes a copy of its own, so anything the
        factory or the team typed into Dropbox since the run finished survives.
        """
        scan_bytes = await scan.read()
        sheet_bytes = await sheet.read()
        if not scan_bytes or not sheet_bytes:
            raise HTTPException(400, "both a scan and a sheet are required")
        import hashlib

        digest = hashlib.sha256(scan_bytes).hexdigest()
        project = (project or "").strip()

        # The same scan twice is the same answer. n8n retries, and Dropbox can
        # report a file more than once.
        prior = db.one("SELECT * FROM handnote_jobs WHERE scan_sha256 = ? AND project = ?"
                       " AND status IN ('working','ready','nothing','delivered')"
                       " ORDER BY id DESC LIMIT 1",
                       (digest, project))
        if prior is not None:
            note = ("this scan is still being read; keep polling the same job"
                    if prior["status"] == "working"
                    else "this scan has already been read; nothing was done again")
            return {"job_id": prior["id"], "status": prior["status"], "repeat": True,
                    "cells_changed": prior["cells_changed"],
                    "poll": f"/api/handnotes/{prior['id']}", "note": note}

        rid = (run_id or "").strip() or None
        if not rid and project:
            m = db.one("SELECT id FROM runs WHERE project_name = ? ORDER BY received_at DESC LIMIT 1",
                       (project,))
            rid = m["id"] if m else None

        now = handnotes.now_iso_hn()
        job_id = db.execute(
            "INSERT INTO handnote_jobs (run_id, project, scan_name, scan_sha256, sheet_name,"
            " dropbox_path, status, created_at, updated_at) VALUES (?,?,?,?,?,?,'working',?,?)",
            (rid, project, scan.filename or "scan.pdf", digest, sheet.filename or "sheet.xlsx",
             (dropbox_path or "").strip(), now, now))
        d = handnotes.job_dir(settings, job_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "scan.pdf").write_bytes(scan_bytes)
        (d / "sheet.xlsx").write_bytes(sheet_bytes)
        handnotes.start_job(db, settings, job_id)
        return {"job_id": job_id, "status": "working", "poll": f"/api/handnotes/{job_id}"}

    @router.get("/handnotes/{job_id}", dependencies=[Depends(require_key)])
    def handnotes_status(job_id: int):
        row = db.one("SELECT * FROM handnote_jobs WHERE id = ?", (job_id,))
        if row is None:
            raise HTTPException(404, "no such job")
        out = {"job_id": row["id"], "status": row["status"], "project": row["project"],
               "run_id": row["run_id"], "scan": row["scan_name"], "pages": row["pages"],
               "fixtures": row["fixtures"], "cells_changed": row["cells_changed"],
               "model": row["model"], "took_s": row["took_s"], "error": row["error"],
               "result": loads(row["result"], {})}
        if row["status"] == "ready":
            out["upload_this_sheet"] = f"/api/handnotes/{job_id}/sheet"
            out["to_this_path"] = row["dropbox_path"]
        return out

    @router.get("/handnotes/{job_id}/sheet", dependencies=[Depends(require_key)])
    def handnotes_sheet(job_id: int):
        """The sheet with the notes in it, for n8n to put back where it came from."""
        row = db.one("SELECT * FROM handnote_jobs WHERE id = ?", (job_id,))
        if row is None:
            raise HTTPException(404, "no such job")
        if row["status"] not in ("ready", "delivered"):
            raise HTTPException(409, f"this job is {row['status']}; there is nothing to upload")
        path = handnotes.job_dir(settings, job_id) / "sheet.xlsx"
        if not path.is_file():
            raise HTTPException(404, "the updated sheet is no longer on disk")
        name = Path(row["dropbox_path"]).name or row["sheet_name"] or "Factory Sheet.xlsx"
        return FileResponse(path, filename=name,
                            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    @router.post("/handnotes/{job_id}/uploaded", dependencies=[Depends(require_key)])
    def handnotes_uploaded(job_id: int, body: DeliveredBody):
        """n8n confirms the updated sheet is back in Dropbox."""
        row = db.one("SELECT * FROM handnote_jobs WHERE id = ?", (job_id,))
        if row is None:
            raise HTTPException(404, "no such job")
        if not body.ok:
            db.update("handnote_jobs", job_id, error=body.error or "n8n could not upload the sheet",
                      updated_at=handnotes.now_iso_hn())
            return {"ok": True, "status": row["status"]}
        db.update("handnote_jobs", job_id, status="delivered", updated_at=handnotes.now_iso_hn())
        if row["run_id"]:
            db.add_event(row["run_id"], f"Updated factory sheet put back in Dropbox "
                                        f"({row['cells_changed']} cell(s) from handwritten notes)",
                         stage="review")
        return {"ok": True, "status": "delivered"}

    return router

