"""Periodic in-process maintenance (NDA retention).

Every PURGE_EVERY_S: local run folders (email, attachments, redaction/extraction downloads, the
factory files, stage JSON) of runs that finished more than RETENTION_DAYS ago are deleted.
The database row, stage summaries and events stay, so the console still lists the run.
Once per REDACTOR_PURGE_EVERY_S (full mode): POST /redactor/v2/purge, so failed or abandoned
redaction jobs do not keep client files on the server (nothing else calls it).
Every purge is recorded in the `purges` table and as a run event.
"""
from __future__ import annotations

import logging
import shutil
import threading
import time

from .clients.redactor import RedactorClient
from .config import Settings
from .db import TERMINAL_STATUSES, Database, dumps

log = logging.getLogger("rfq_console.maintenance")


def purge_runs(settings: Settings, db: Database, now: float | None = None) -> list[str]:
    now = now or time.time()
    cutoff = now - settings.retention_days * 86400
    rows = db.all(f"""SELECT id, finished_at FROM runs
                      WHERE status IN ({','.join('?' * len(TERMINAL_STATUSES))})
                        AND purged_at IS NULL AND finished_at IS NOT NULL AND finished_at < ?""",
                  (*TERMINAL_STATUSES, cutoff))
    purged = []
    for r in rows:
        run_dir = settings.runs_dir / r["id"]
        size = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file()) if run_dir.exists() else 0
        shutil.rmtree(run_dir, ignore_errors=True)
        ok = not run_dir.exists()
        detail = {"bytes": size, "retention_days": settings.retention_days, "finished_at": r["finished_at"]}
        db.execute("INSERT INTO purges (ts, kind, target, ok, detail) VALUES (?, 'run_files', ?, ?, ?)",
                   (now, r["id"], 1 if ok else 0, dumps(detail)))
        if ok:
            db.update_run(r["id"], purged_at=now)
            db.add_event(r["id"], f"Local files purged after {settings.retention_days:g} day(s) retention "
                         f"({size / 1024 / 1024:,.1f} MB)", stage="cleanup")
            purged.append(r["id"])
        else:
            db.add_event(r["id"], "Local file purge failed; will retry", stage="cleanup", level="warn")
    return purged


def last_redactor_purge(db: Database) -> float:
    row = db.one("SELECT MAX(ts) AS t FROM purges WHERE kind = 'redactor' AND ok = 1")
    return float(row["t"]) if row and row["t"] else 0.0


def purge_redactor(settings: Settings, db: Database, now: float | None = None, *, client: RedactorClient | None = None) -> dict:
    now = now or time.time()
    own = client is None
    rc = client or RedactorClient(settings.redactor_url)
    try:
        res = rc.purge()
        db.execute("INSERT INTO purges (ts, kind, target, ok, detail) VALUES (?, 'redactor', ?, 1, ?)",
                   (now, settings.redactor_url, dumps({"removed": res.get("removed", [])})))
        return res
    except Exception as exc:  # noqa: BLE001 - recorded, retried next cycle
        db.execute("INSERT INTO purges (ts, kind, target, ok, detail) VALUES (?, 'redactor', ?, 0, ?)",
                   (now, settings.redactor_url, dumps({"error": str(exc)[:300]})))
        return {"error": str(exc)}
    finally:
        if own:
            rc.close()


def run_once(settings: Settings, db: Database, now: float | None = None) -> dict:
    now = now or time.time()
    out = {"purged_runs": purge_runs(settings, db, now)}
    if settings.pipeline_mode == "full" and now - last_redactor_purge(db) >= settings.redactor_purge_every_s:
        out["redactor"] = purge_redactor(settings, db, now)
    return out


class Maintenance:
    def __init__(self, settings: Settings, db: Database):
        self.settings, self.db = settings, db
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                res = run_once(self.settings, self.db)
                if res.get("purged_runs"):
                    log.info("purged local files of %d run(s)", len(res["purged_runs"]))
            except Exception:
                log.exception("maintenance cycle failed")
            self._stop.wait(self.settings.purge_every_s)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="rfq-maintenance", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
