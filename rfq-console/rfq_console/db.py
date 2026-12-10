"""SQLite (WAL) storage. Plain sqlite3; one short-lived connection per unit of work.

The run queue lives here, so it survives restarts.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    pw_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'viewer' CHECK (role IN ('admin','viewer')),
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS login_failures (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_login_failures_key ON login_failures(key, ts);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL UNIQUE,
    received_at TEXT NOT NULL,
    subject TEXT,
    from_addr TEXT,
    to_addr TEXT,
    email_date TEXT,
    eml_bytes INTEGER,
    eml_sha256 TEXT,
    project_name TEXT,
    project_source TEXT,
    status TEXT NOT NULL,
    stage TEXT,
    stage_index INTEGER DEFAULT 0,
    decision TEXT,
    reason_code TEXT,
    reason TEXT,
    item_count INTEGER,
    needs_review INTEGER NOT NULL DEFAULT 0,
    review_notes TEXT NOT NULL DEFAULT '[]',
    safe_mode INTEGER NOT NULL DEFAULT 0,
    budget_multiplier REAL NOT NULL DEFAULT 1.0,
    auto_retries TEXT NOT NULL DEFAULT '{}',
    tried TEXT NOT NULL DEFAULT '[]',
    failure TEXT,
    failed_stage TEXT,
    resolved INTEGER NOT NULL DEFAULT 0,
    waiting_since REAL,
    next_attempt_at REAL,
    queued_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    output_path TEXT,
    pipeline_mode TEXT,
    purged_at REAL,
    gmail_id TEXT,               -- from n8n intake (form field), for tracing back to Gmail
    gmail_label_ids TEXT,        -- comma-separated Gmail label ids at intake
    auto_mail TEXT               -- own_alert | auto_reply | bounce: machine mail (no alert is queued)
);
CREATE INDEX IF NOT EXISTS ix_runs_status ON runs(status, queued_at);
CREATE INDEX IF NOT EXISTS ix_runs_received ON runs(received_at);

CREATE TABLE IF NOT EXISTS stages (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at REAL,
    finished_at REAL,
    summary TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    UNIQUE(run_id, stage)
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    stage TEXT,
    file_id INTEGER,
    level TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL,
    duration_ms INTEGER
);
CREATE INDEX IF NOT EXISTS ix_events_run ON events(run_id, ts);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    parent_id INTEGER,
    seq INTEGER NOT NULL,
    name TEXT NOT NULL,
    container_path TEXT,
    rel_path TEXT,
    kind TEXT NOT NULL,
    mime TEXT,
    size INTEGER,
    sha256 TEXT,
    inline INTEGER NOT NULL DEFAULT 0,
    content_id TEXT,
    width INTEGER,
    height INTEGER,
    pages INTEGER,
    max_mp REAL,
    preflight TEXT,
    label TEXT,
    confidence REAL,
    method TEXT,
    evidence TEXT,
    item_codes TEXT,
    label_override TEXT,
    needs_review INTEGER NOT NULL DEFAULT 0,
    safe_mode INTEGER NOT NULL DEFAULT 0,
    held INTEGER NOT NULL DEFAULT 0,
    action TEXT,
    note TEXT
);
CREATE INDEX IF NOT EXISTS ix_files_run ON files(run_id, seq);

CREATE TABLE IF NOT EXISTS deliveries (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    local_path TEXT NOT NULL,
    dropbox_path TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    next_attempt_at REAL,
    delivered_at REAL,
    oversize INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT,           -- Dropbox content_hash of the local file (4 MB block sha256)
    dropbox_meta TEXT            -- what n8n reported from Dropbox on confirmation (JSON)
);
CREATE INDEX IF NOT EXISTS ix_deliveries_status ON deliveries(status, next_attempt_at);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    to_addr TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    channel TEXT,
    sent_at REAL,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,   -- failed sends reported by n8n (ok:false)
    handouts INTEGER NOT NULL DEFAULT 0,   -- times returned by /notifications/pending
    html TEXT                              -- HTML version of body (optional for the sender)
);
CREATE INDEX IF NOT EXISTS ix_notifications_status ON notifications(status);

-- Master Quote Sheet rows to add, one record per run (n8n downloads the sheet, the console edits it, n8n uploads it
-- with the downloaded rev). 7 Oct 2026.
CREATE TABLE IF NOT EXISTS master_log (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE REFERENCES runs(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',   -- pending | done | failed
    payload TEXT NOT NULL,                    -- JSON: master_sheet.plan()
    result TEXT,                              -- JSON: rows written (order numbers), rep, client
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    next_attempt_at REAL,
    done_at REAL
);
CREATE INDEX IF NOT EXISTS ix_master_log_status ON master_log(status, next_attempt_at);

-- Retention purges (local run files) and redactor purge calls, for the record.
CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY,
    run_id TEXT,
    component TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'normal' CHECK (severity IN ('blocking','normal','minor')),
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','ack','fixed','wontfix')),
    reporter TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    resolution TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_issues_status ON issues(status, created_at);
CREATE INDEX IF NOT EXISTS ix_issues_run ON issues(run_id);

CREATE TABLE IF NOT EXISTS issue_files (
    id INTEGER PRIMARY KEY,
    issue_id INTEGER NOT NULL REFERENCES issues(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    content_type TEXT,
    bytes INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_issue_files ON issue_files(issue_id);

CREATE TABLE IF NOT EXISTS issue_notes (
    id INTEGER PRIMARY KEY,
    issue_id INTEGER NOT NULL REFERENCES issues(id) ON DELETE CASCADE,
    author TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'human',
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_issue_notes ON issue_notes(issue_id, id);

CREATE TABLE IF NOT EXISTS issue_fixes (
    id INTEGER PRIMARY KEY,
    issue_id INTEGER NOT NULL REFERENCES issues(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'working'
        CHECK (status IN ('working','ready','error')),
    requested_by TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    took_s REAL,
    shots_read INTEGER NOT NULL DEFAULT 0,
    files_read TEXT NOT NULL DEFAULT '[]',
    understood TEXT NOT NULL DEFAULT '',
    diagnosis TEXT NOT NULL DEFAULT '',
    confidence TEXT NOT NULL DEFAULT '',
    needs_more TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    risk TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '[]',
    changes TEXT NOT NULL DEFAULT '[]',
    checks TEXT NOT NULL DEFAULT '[]',
    appliable INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    trace TEXT
);
CREATE INDEX IF NOT EXISTS ix_issue_fixes ON issue_fixes(issue_id, id);

CREATE TABLE IF NOT EXISTS handnote_jobs (
    id INTEGER PRIMARY KEY,
    run_id TEXT,
    project TEXT NOT NULL DEFAULT '',
    scan_name TEXT NOT NULL,
    scan_sha256 TEXT NOT NULL,
    sheet_name TEXT NOT NULL DEFAULT '',
    dropbox_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'working'
        CHECK (status IN ('working','ready','nothing','error','delivered')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    took_s REAL,
    pages INTEGER NOT NULL DEFAULT 0,
    fixtures INTEGER NOT NULL DEFAULT 0,
    cells_changed INTEGER NOT NULL DEFAULT 0,
    result TEXT NOT NULL DEFAULT '{}',
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_handnote_jobs ON handnote_jobs(status, id);
CREATE INDEX IF NOT EXISTS ix_handnote_scan ON handnote_jobs(scan_sha256, project);

CREATE TABLE IF NOT EXISTS purges (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,          -- 'run_files' | 'redactor'
    target TEXT,                 -- run id, or the redactor URL
    ok INTEGER NOT NULL DEFAULT 1,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS ix_purges_kind ON purges(kind, ts);
"""

# Columns added after the first release: (table, column, DDL). Applied idempotently on open.
MIGRATIONS = [
    ("runs", "purged_at", "ALTER TABLE runs ADD COLUMN purged_at REAL"),
    ("deliveries", "content_hash", "ALTER TABLE deliveries ADD COLUMN content_hash TEXT"),
    ("deliveries", "dropbox_meta", "ALTER TABLE deliveries ADD COLUMN dropbox_meta TEXT"),
    ("runs", "gmail_id", "ALTER TABLE runs ADD COLUMN gmail_id TEXT"),
    ("runs", "gmail_label_ids", "ALTER TABLE runs ADD COLUMN gmail_label_ids TEXT"),
    ("runs", "auto_mail", "ALTER TABLE runs ADD COLUMN auto_mail TEXT"),
    ("notifications", "attempts", "ALTER TABLE notifications ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"),
    ("notifications", "handouts", "ALTER TABLE notifications ADD COLUMN handouts INTEGER NOT NULL DEFAULT 0"),
    ("notifications", "html", "ALTER TABLE notifications ADD COLUMN html TEXT"),
    ("issues", "subject_text", "ALTER TABLE issues ADD COLUMN subject_text TEXT"),
    ("runs", "shadow", "ALTER TABLE runs ADD COLUMN shadow INTEGER NOT NULL DEFAULT 0"),
]

ACTIVE_STATUSES = ("queued", "running", "waiting_disk", "waiting_service")
TERMINAL_STATUSES = ("done", "done_review", "skipped", "failed")
# Our own alert emails coming back through intake: recorded, never processed, never alerted.
IGNORED_STATUS = "ignored"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def loads(raw: str | None, default: Any = None) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            for table, column, ddl in MIGRATIONS:
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if column not in cols:
                    conn.execute(ddl)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    # ---------- generic helpers ----------
    def one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute(sql, params).fetchone()

    def all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute(sql, params).fetchall()

    def execute(self, sql: str, params: tuple = ()) -> int:
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            return cur.lastrowid or cur.rowcount

    def update(self, table: str, row_id: Any, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self.connect() as conn:
            conn.execute(f"UPDATE {table} SET {cols} WHERE id = ?", (*fields.values(), row_id))

    # ---------- runs ----------
    def get_run(self, run_id: str) -> sqlite3.Row | None:
        return self.one("SELECT * FROM runs WHERE id = ?", (run_id,))

    def update_run(self, run_id: str, **fields: Any) -> None:
        self.update("runs", run_id, **fields)

    def add_event(self, run_id: str, message: str, *, stage: str | None = None, file_id: int | None = None,
                  level: str = "info", duration_ms: int | None = None) -> None:
        self.execute(
            "INSERT INTO events (run_id, ts, stage, file_id, level, message, duration_ms) VALUES (?,?,?,?,?,?,?)",
            (run_id, time.time(), stage, file_id, level, message, duration_ms),
        )

    def run_files(self, run_id: str) -> list[sqlite3.Row]:
        return self.all("SELECT * FROM files WHERE run_id = ? ORDER BY seq", (run_id,))

    def stage_rows(self, run_id: str) -> dict[str, sqlite3.Row]:
        return {r["stage"]: r for r in self.all("SELECT * FROM stages WHERE run_id = ?", (run_id,))}

    def set_stage(self, run_id: str, stage: str, status: str, *, summary: str | None = None,
                  started: bool = False, finished: bool = False) -> None:
        now = time.time()
        with self.connect() as conn:
            row = conn.execute("SELECT id, attempts FROM stages WHERE run_id=? AND stage=?", (run_id, stage)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT OR IGNORE INTO stages (run_id, stage, status, started_at, finished_at, summary, attempts) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (run_id, stage, status, now if started else None, now if finished else None, summary,
                     1 if started else 0),
                )
            else:
                sets, params = ["status = ?"], [status]
                if started:
                    sets += ["started_at = ?", "finished_at = NULL", "attempts = attempts + 1"]
                    params += [now]
                if finished:
                    sets.append("finished_at = ?")
                    params.append(now)
                if summary is not None:
                    sets.append("summary = ?")
                    params.append(summary)
                conn.execute(f"UPDATE stages SET {', '.join(sets)} WHERE id = ?", (*params, row["id"]))

    def queue_length(self) -> int:
        row = self.one("SELECT COUNT(*) AS n FROM runs WHERE status IN ('queued','waiting_disk','waiting_service')")
        return int(row["n"]) if row else 0
