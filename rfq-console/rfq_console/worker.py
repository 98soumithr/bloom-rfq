"""The single background worker: one run at a time, one file at a time.

The queue is the `runs` table. Each stage persists its JSON output and a `stages` row;
a rerun starts at the first stage that is not finished, so completed work is reused.
"""
from __future__ import annotations

import logging
import shutil
import threading
import time
import traceback
from datetime import datetime, timezone
from typing import Callable

from . import automail
from .config import Settings
from .db import Database, dumps, loads
from .failures import CATEGORIES, StageFailure, WaitForDisk, WaitForService, categorize_exception
from .health import HealthMonitor
from .pipeline import body, classify, cleanup, combine, decide, deliver, extract, notify, preflight, redact, unpack, verify
from .pipeline.context import FULL_STAGES, STAGES, RunContext

log = logging.getLogger("rfq_console.worker")

STAGE_FUNCS: dict[str, Callable[[RunContext], dict]] = {
    "unpack": unpack.run,
    "preflight": preflight.run,
    "classify": classify.run,
    "analyze_body": body.run,
    "decide": decide.run,
    "redact": redact.run,
    "extract": extract.run,
    "combine": combine.run,
    "deliver": deliver.run,
    "verify": verify.run,
    "cleanup": cleanup.run,
}
SUMMARIES = {
    "unpack": unpack.summary_line,
    "preflight": preflight.summary_line,
    "classify": classify.summary_line,
    "analyze_body": body.summary_line,
    "decide": decide.summary_line,
    "redact": redact.summary_line,
    "extract": extract.summary_line,
    "combine": combine.summary_line,
    "deliver": deliver.summary_line,
    "verify": verify.summary_line,
    "cleanup": cleanup.summary_line,
}
DONE_STAGE_STATES = ("ok", "skipped")
# The service a full-mode stage needs; queued runs wait (not fail) while it is down.
STAGE_SERVICE = {"redact": "redaction", "extract": "extraction"}
# Job-level progress files (kept by "rerun from failed stage", wiped by "rerun from start").
PROGRESS_FILES = ("redact", "extract")
RUN_OUTPUT_DIRS = ("generated", "redaction", "extraction", "combined")


def _fmt_bytes(n: int) -> str:
    return f"{n / 1024 ** 3:,.1f} GB"


class Worker:
    def __init__(self, settings: Settings, db: Database, health: HealthMonitor | None = None):
        self.settings = settings
        self.db = db
        self.health = health or HealthMonitor(settings, db)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
        self._running: set[str] = set()
        self._running_lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle
    @property
    def current_run(self) -> str | None:
        """The first run in flight. Kept for the health endpoint and the console,
        which were written when only one run could be in flight at a time."""
        with self._running_lock:
            return next(iter(sorted(self._running)), None)

    @current_run.setter
    def current_run(self, value) -> None:
        # Older code assigns a run id then None. Treated as add / clear-this-one.
        with self._running_lock:
            if value is None:
                self._running.clear()
            else:
                self._running.add(value)

    @property
    def running_runs(self) -> list[str]:
        with self._running_lock:
            return sorted(self._running)

    def start(self) -> None:
        if self._threads:
            return
        n = max(1, int(getattr(self.settings, "worker_threads", 1) or 1))
        for i in range(n):
            t = threading.Thread(target=self._loop, name=f"rfq-worker-{i + 1}", daemon=True)
            t.start()
            self._threads.append(t)
        self._thread = self._threads[0]  # some callers still look at this
        log.info("worker started with %d thread(s)", n)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        for t in self._threads or ([self._thread] if self._thread else []):
            if t:
                t.join(timeout)

    def wake(self) -> None:
        self._wake.set()

    @property
    def alive(self) -> bool:
        return any(t.is_alive() for t in self._threads) if self._threads else bool(
            self._thread and self._thread.is_alive())

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                did = self.process_next()
            except Exception:  # never let the worker thread die
                log.exception("worker loop error")
                did = False
            if not did:
                self._wake.wait(2.0)
                self._wake.clear()

    # ------------------------------------------------------------ queue
    def claim_next(self) -> str | None:
        now = time.time()
        with self.db.tx() as conn:
            row = conn.execute(
                """SELECT id FROM runs
                   WHERE status = 'queued'
                      OR (status IN ('waiting_disk','waiting_service') AND COALESCE(next_attempt_at, 0) <= ?)
                   ORDER BY queued_at LIMIT 1""", (now,)).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE runs SET status = 'running', started_at = COALESCE(started_at, ?) WHERE id = ?",
                         (now, row["id"]))
            return row["id"]

    def process_next(self) -> bool:
        run_id = self.claim_next()
        if not run_id:
            return False
        with self._running_lock:
            self._running.add(run_id)
        try:
            self.run_pipeline(run_id)
        except Exception as exc:  # a bug outside stage handling must not leave the run 'running'
            log.exception("pipeline crashed for %s", run_id)
            run = self.db.get_run(run_id)
            if run and run["status"] == "running":
                stage = run["stage"] or "unpack"
                self.handle_failure(RunContext(self.settings, self.db, run_id), stage, categorize_exception(stage, exc))
        finally:
            with self._running_lock:
                self._running.discard(run_id)
        return True

    def drain(self, max_runs: int = 1000) -> int:
        """Process until the queue is empty (tests / CLI)."""
        n = 0
        while n < max_runs and self.process_next():
            n += 1
        return n

    # ------------------------------------------------------------ pipeline
    def run_pipeline(self, run_id: str) -> None:
        db, s = self.db, self.settings
        run = db.get_run(run_id)
        ctx = RunContext(s, db, run_id, safe_mode=bool(run["safe_mode"]),
                         budget_multiplier=run["budget_multiplier"],
                         shadow=bool(run["shadow"] if "shadow" in run.keys() else 0))
        rows = db.stage_rows(run_id)
        start = 0
        for i, st in enumerate(STAGES):
            if rows.get(st) and rows[st]["status"] in DONE_STAGE_STATES:
                start = i + 1
                continue
            start = i
            break
        for idx in range(start, len(STAGES)):
            stage = STAGES[idx]
            if stage == "receive":
                db.set_stage(run_id, stage, "ok", started=True, finished=True, summary="stored")
                continue
            if stage == "notify":
                self.finalize(ctx, None)
                return
            db.update_run(run_id, stage=stage, stage_index=idx + 1, status="running")
            decision = ctx.load_output("decide") or {}
            if stage in FULL_STAGES:
                if decision.get("decision") != "process":
                    db.set_stage(run_id, stage, "skipped", finished=True, summary="run skipped")
                    continue
                if s.pipeline_mode != "full":
                    db.set_stage(run_id, stage, "skipped", finished=True, summary="shadow mode")
                    continue
            db.set_stage(run_id, stage, "running", started=True)
            t0 = time.monotonic()
            try:
                svc = STAGE_SERVICE.get(stage)
                if svc and svc in s.required_services and not self.health.is_up(svc):
                    raise WaitForService(svc)
                out = STAGE_FUNCS[stage](ctx)
            except WaitForDisk as w:
                db.set_stage(run_id, stage, "waiting", summary="waiting for disk space")
                reason = (f"Waiting for disk space: needs {_fmt_bytes(w.needed)} free "
                          f"(3x unpacked size + reserve), {_fmt_bytes(w.free)} available.")
                db.update_run(run_id, status="waiting_disk", reason=reason,
                              next_attempt_at=time.time() + s.disk_retry_every_s)
                ctx.log(reason, stage=stage, level="warn")
                return
            except WaitForService as w:
                db.set_stage(run_id, stage, "waiting", summary=f"waiting for {w.service}")
                reason = f"Waiting for the {w.service} service to come back up (checked every {s.service_retry_every_s // 60} min)."
                db.update_run(run_id, status="waiting_service", reason=reason,
                              next_attempt_at=time.time() + s.service_retry_every_s)
                ctx.log(reason, stage=stage, level="warn")
                return
            except BaseException as exc:  # noqa: BLE001 — every failure gets a category
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                failure = categorize_exception(stage, exc)
                if not isinstance(exc, StageFailure):
                    log.error("stage %s crashed for %s:\n%s", stage, run_id, traceback.format_exc())
                db.set_stage(run_id, stage, "failed", finished=True,
                             summary=f"{CATEGORIES[failure.category]} ({failure.category})")
                self.handle_failure(ctx, stage, failure)
                return
            ctx.save_output(stage, out)
            if stage == "deliver" and out.get("pending"):
                db.set_stage(run_id, stage, "waiting", summary=f"{out['pending']} file(s) waiting for n8n upload")
                db.update_run(run_id, status="awaiting_delivery")
                ctx.log("Waiting for n8n to upload and confirm each file", stage=stage)
                return
            db.set_stage(run_id, stage, "ok", finished=True, summary=SUMMARIES[stage](out))
            ctx.log(f"{stage} finished", stage=stage, duration_ms=int((time.monotonic() - t0) * 1000))
            if stage == "decide":
                if out["decision"] != "process":
                    self._skip_rest(run_id, idx, "run skipped")
                    self.finalize(ctx, "skipped")
                    return
                if s.pipeline_mode != "full":
                    self._skip_rest(run_id, idx, "shadow mode")
                    self.finalize(ctx, "done")
                    return
        self.finalize(ctx, None)

    def _skip_rest(self, run_id: str, idx: int, why: str) -> None:
        for st in STAGES[idx + 1:-1]:
            self.db.set_stage(run_id, st, "skipped", finished=True, summary=why)

    # ------------------------------------------------------------ outcomes
    def handle_failure(self, ctx: RunContext, stage: str, f: StageFailure) -> None:
        db, s = self.db, self.settings
        run = db.get_run(ctx.run_id)
        retries = loads(run["auto_retries"], {})
        tried = loads(run["tried"], []) + [t for t in f.tried if t not in loads(run["tried"], [])]
        now = time.time()
        cat = f.category
        auto = None
        if cat == "service_down":
            since = run["waiting_since"] or now
            if now - since < s.service_retry_max_s:
                until = datetime.fromtimestamp(since + s.service_retry_max_s, timezone.utc).strftime("%H:%M UTC")
                note = f"Waiting and retrying every {s.service_retry_every_s // 60} min until {until}"
                if note not in tried:
                    tried.append(note)
                f.tried = tried
                db.update_run(ctx.run_id, status="waiting_service", waiting_since=since,
                              next_attempt_at=now + s.service_retry_every_s, tried=dumps(tried),
                              failure=dumps({**f.to_dict(stage), "auto_retrying": True}), failed_stage=stage,
                              reason=f"Waiting for a service: {f.cause}")
                ctx.log(f"service_down: {f.cause} — will retry", stage=stage, level="warn")
                return
            tried.append(f"Retried every {s.service_retry_every_s // 60} min for {s.service_retry_max_s // 60} min")
        elif cat == "out_of_memory" and not retries.get("oom"):
            auto = ("oom", "Retried automatically in safe mode", {"safe_mode": 1})
        elif cat == "timeout" and not retries.get("timeout"):
            auto = ("timeout", "Retried automatically with a doubled time budget",
                    {"budget_multiplier": max(run["budget_multiplier"], 1.0) * 2})
        if auto:
            key, note, fields = auto
            retries[key] = 1
            tried.append(note)
            f.tried = tried
            db.update_run(ctx.run_id, status="queued", auto_retries=dumps(retries), tried=dumps(tried),
                          failure=dumps({**f.to_dict(stage), "auto_retrying": True}), failed_stage=stage,
                          queued_at=now, **fields)
            ctx.log(f"{cat}: {f.cause} — {note.lower()}", stage=stage, level="warn")
            self.wake()
            return
        f.tried = tried
        db.update_run(ctx.run_id, tried=dumps(tried), failure=dumps(f.to_dict(stage)),
                      failed_stage=f.rerun_stage or stage, reason=f"{CATEGORIES[cat]}: {f.cause}")
        ctx.log(f"FAILED [{cat}] {f.cause}", stage=stage, file_id=f.file_id, level="error")
        self.finalize(ctx, "failed")

    def finalize(self, ctx: RunContext, status: str | None) -> None:
        """Set the terminal status and queue the alert (the notify stage)."""
        db = self.db
        run = db.get_run(ctx.run_id)
        notes: list[str] = []
        combined = bool(ctx.load_output("combine"))
        for st in ("decide",) + FULL_STAGES:
            out = ctx.load_output(st) or {}
            skip = set(out.get("item_notes") or []) if (st == "decide" and combined) else set()
            for n in out.get("review_notes", []) or []:
                if n in skip:
                    continue
                if n not in notes:
                    notes.append(n)
        if status is None:
            status = "done"
        fields: dict = {"finished_at": time.time(), "review_notes": dumps(notes), "next_attempt_at": None,
                        "waiting_since": None, "stage": "notify", "stage_index": len(STAGES)}
        dec = ctx.load_output("decide") or {}
        if status == "done":
            fields["failure"] = None
            fields["failed_stage"] = None
            if notes:
                status = "done_review"
            fields["reason"] = dec.get("reason") or run["reason"]
        elif status == "skipped":
            fields["failure"] = None
            fields["failed_stage"] = None
            fields["reason"] = dec.get("reason") or run["reason"]
        fields["needs_review"] = 1 if status == "done_review" else 0
        fields["status"] = status
        db.update_run(ctx.run_id, **fields)
        if run["auto_mail"]:  # auto-replies / bounces: analysed and listed, never alerted (alert loops)
            db.set_stage(ctx.run_id, "notify", "skipped", started=True, finished=True,
                         summary=f"no alert: the email is {automail.LABELS.get(run['auto_mail'], run['auto_mail'])}")
            return
        db.set_stage(ctx.run_id, "notify", "running", started=True)
        try:
            notify.enqueue_alert(self.settings, db, ctx.run_id)
            db.set_stage(ctx.run_id, "notify", "ok", finished=True, summary=f"alert queued to {self.settings.alert_email}")
        except Exception as exc:  # the alert must not turn a finished run into a failure
            log.exception("could not queue alert for %s", ctx.run_id)
            db.set_stage(ctx.run_id, "notify", "failed", finished=True, summary=f"alert not queued: {exc}"[:200])
            ctx.log(f"Could not queue the alert: {exc}", stage="notify", level="error")


# ---------------------------------------------------------------- recovery & actions
MAX_AUTO_RESUMES = 2
RESUMED_MSG = "Resumed automatically after a restart"


def _auto_resumes(db: Database, run_id: str) -> int:
    """How many times this run has already been picked back up.

    Counted from the event log rather than held in memory, so it survives the
    very restarts it is meant to guard against.
    """
    row = db.one("SELECT COUNT(*) AS c FROM events WHERE run_id = ? AND message LIKE ?",
                 (run_id, RESUMED_MSG + "%"))
    return int((row or {"c": 0})["c"])


def recover_on_startup(settings: Settings, db: Database) -> list[str]:
    """Pick up runs left 'running' by a crash or restart.

    Returns the ids that ended up failed; resumed ones continue on their own.
    """
    rows = db.all("SELECT id, stage FROM runs WHERE status = 'running'")
    w = Worker(settings, db)
    failed = []
    for r in rows:
        stage = r["stage"] or "unpack"
        seen = _auto_resumes(db, r["id"])
        if seen < MAX_AUTO_RESUMES:
            # park it in a rerunnable state, quietly, then continue where it stopped
            db.set_stage(r["id"], stage, "failed", finished=True,
                         summary="service restarted during job")
            db.update_run(r["id"], status="failed", failed_stage=stage)
            try:
                resumed = rerun_from_failed(settings, db, r["id"])
                db.add_event(r["id"],
                             f"{RESUMED_MSG} - continuing from the '{resumed}' stage "
                             f"(attempt {seen + 1} of {MAX_AUTO_RESUMES})",
                             stage=resumed)
                continue
            except ActionError as exc:
                db.add_event(r["id"], f"Could not resume after the restart: {exc}",
                             stage=stage, level="warn")

        cause = (f"The rfq-console service restarted while this run was in the "
                 f"{r['stage'] or 'first'} stage.")
        if seen >= MAX_AUTO_RESUMES:
            cause += (f" It was already picked back up {seen} time(s), so it has been left "
                      f"alone rather than restarted again.")
        f = StageFailure("service_restarted", cause, tried=[])
        db.set_stage(r["id"], stage, "failed", finished=True, summary="service restarted during job")
        db.update_run(r["id"], failure=dumps(f.to_dict(stage)), failed_stage=stage,
                      reason=f"{CATEGORIES['service_restarted']}: {f.cause}")
        db.add_event(r["id"], "Service restarted during job - marked failed (rerunnable)",
                     stage=stage, level="error")
        w.finalize(RunContext(settings, db, r["id"]), "failed")
        failed.append(r["id"])
    return failed


RERUNNABLE = ("done", "done_review", "skipped", "failed", "waiting_disk", "waiting_service", "awaiting_delivery")


class ActionError(Exception):
    pass


def reset_from(settings: Settings, db: Database, run_id: str, stage: str, *, wipe_process_progress: bool = False) -> None:
    run = db.get_run(run_id)
    if run is None:
        raise ActionError("run not found")
    if run["status"] not in RERUNNABLE:
        raise ActionError(f"run is {run['status']}; wait until it finishes")
    idx = STAGES.index(stage)
    ctx = RunContext(settings, db, run_id)
    for st in STAGES[idx:]:
        if st == "receive":
            continue
        db.execute("DELETE FROM stages WHERE run_id = ? AND stage = ?", (run_id, st))
        ctx.drop_output(st)
    if wipe_process_progress:
        for name in PROGRESS_FILES:
            ctx.clear_progress(name)
    else:  # a manual rerun gets a fresh restart allowance; known job ids are re-polled
        redact.reset_retries(ctx)
        extract.reset_retries(ctx)
    if idx <= STAGES.index("deliver"):
        db.execute("DELETE FROM deliveries WHERE run_id = ? AND status != 'delivered'", (run_id,))
    db.update_run(run_id, status="queued", queued_at=time.time(), failure=None, failed_stage=None,
                  finished_at=None, next_attempt_at=None, waiting_since=None, tried="[]", auto_retries="{}",
                  budget_multiplier=1.0, stage=None, pipeline_mode=settings.pipeline_mode)
    db.add_event(run_id, f"Rerun requested from stage '{stage}'", stage=stage)


def first_unfinished_stage(db: Database, run_id: str) -> str:
    run = db.get_run(run_id)
    if run["failed_stage"]:
        return run["failed_stage"]
    rows = db.stage_rows(run_id)
    for st in STAGES:
        if not rows.get(st) or rows[st]["status"] not in DONE_STAGE_STATES:
            return st
    return "notify"


def rerun_from_failed(settings: Settings, db: Database, run_id: str) -> str:
    stage = first_unfinished_stage(db, run_id)
    reset_from(settings, db, run_id, stage)
    return stage


def rerun_from_start(settings: Settings, db: Database, run_id: str) -> None:
    reset_from(settings, db, run_id, "unpack", wipe_process_progress=True)
    ctx = RunContext(settings, db, run_id)
    for d in (ctx.files_dir, ctx.text_dir, ctx.output_dir, *(ctx.run_dir / n for n in RUN_OUTPUT_DIRS)):
        shutil.rmtree(d, ignore_errors=True)
    db.execute("DELETE FROM files WHERE run_id = ?", (run_id,))
    db.update_run(run_id, decision=None, reason_code=None, reason=None, item_count=None, needs_review=0,
                  review_notes="[]", project_name=None, project_source=None, output_path=None)


def rerun_safe_mode(settings: Settings, db: Database, run_id: str) -> None:
    run = db.get_run(run_id)
    if run is None:
        raise ActionError("run not found")
    db.update_run(run_id, safe_mode=1)
    if run["status"] == "failed":
        rerun_from_failed(settings, db, run_id)
    else:
        rerun_from_start(settings, db, run_id)
    db.add_event(run_id, "Safe mode switched on for this run")


def change_label(settings: Settings, db: Database, run_id: str, file_id: int, label: str) -> None:
    if label not in classify.LABELS:
        raise ActionError(f"unknown label {label!r}")
    f = db.one("SELECT * FROM files WHERE id = ? AND run_id = ?", (file_id, run_id))
    if f is None:
        raise ActionError("file not found")
    run = db.get_run(run_id)
    if run["status"] not in RERUNNABLE:
        raise ActionError(f"run is {run['status']}; wait until it finishes")
    db.update("files", file_id, label_override=label, needs_review=0)
    db.add_event(run_id, f"Label of {f['name']!r} changed from {f['label']} to {label} by a user", stage="classify",
                 file_id=file_id)
    reset_from(settings, db, run_id, "decide", wipe_process_progress=True)


def mark_resolved(db: Database, run_id: str, user: str) -> None:
    db.update_run(run_id, resolved=1)
    db.add_event(run_id, f"Marked resolved by {user}")
