"""The maintainer's issue log.

Six moving parts, one report. A maintainer who does not know what a stage is
picks the part that got it wrong, says what he expected, and attaches the
evidence -- a screenshot of the wrong Dropbox folder, or a voice note.

Nothing in here fixes anything. Its whole job is to capture the report with
the run's own context stapled to it, so whoever picks it up next -- a person,
or an agent reading export() -- does not have to go back and ask what
happened.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

# The six parts the maintainer actually watches. These are deliberately named
# after what he sees, not after a pipeline stage: "Production output" is the
# redact/combine/deliver chain, but he only ever sees what the factory got.
COMPONENTS: dict[str, tuple[str, str]] = {
    "intake": ("Email intake",
               "Reading the RFQ inbox and pulling the email in with its attachments"),
    "subfolder": ("Subfolder creation",
                  "The project folder in Dropbox, and one subfolder per item"),
    "sheet": ("Sheet extraction",
              "The line-item sheet built for the factory"),
    "production": ("Production output",
                   "What the factory actually receives: redacted PDFs, product photos, drawings"),
    "handnotes": ("Handwritten notes back in",
                  "Notes Jenny or Chris put in the folder, which should load back into the sheet"),
    "master": ("Master quote sheet",
               "The row written into the Bloom master quote sheet"),
}

SEVERITIES: dict[str, str] = {
    "blocking": "Blocking — the factory cannot use this",
    "normal": "Wrong — needs fixing",
    "minor": "Minor — worth noting",
}

STATUSES: dict[str, str] = {
    "open": "Open",
    "ack": "Looked at",
    "fixed": "Fixed",
    "wontfix": "Not a problem",
}

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_FILES = 10

# Served back to the browser with this exact type and nothing else. A report is
# evidence, so it has to render in place; anything not on this list downloads.
INLINE_TYPES = {
    "image/png", "image/jpeg", "image/gif", "image/webp",
    "audio/webm", "audio/ogg", "audio/mpeg", "audio/mp4", "audio/wav", "audio/x-wav",
    "video/webm", "application/pdf", "text/plain",
}

_EXT = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
    "audio/webm": ".webm", "video/webm": ".webm", "audio/ogg": ".ogg", "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a", "audio/wav": ".wav", "audio/x-wav": ".wav",
    "application/pdf": ".pdf", "text/plain": ".txt",
}

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(name, fallback: str = "file") -> str:
    """A filename that cannot escape the issue's own directory."""
    base = Path(str(name or "")).name
    base = _SAFE.sub("_", base).strip("._-")
    return (base or fallback)[:80]


def ext_for(content_type) -> str:
    return _EXT.get((content_type or "").lower(), ".bin")


def kind_of(content_type, filename="") -> str:
    ct = (content_type or "").lower()
    if ct.startswith("image/"):
        return "screenshot"
    if ct.startswith("audio/") or ct == "video/webm":
        return "voice"
    return "file"


def issues_root(settings) -> Path:
    return Path(settings.data_dir) / "issues"


def issue_dir(settings, issue_id: int) -> Path:
    return issues_root(settings) / str(int(issue_id))


# ------------------------------------------------------------------- writing
def create(db, *, body: str, subject_text: str = "", component: str = "",
           severity: str = "normal", reporter: str = "", title: str = "",
           run_id=None) -> int:
    """File a report.

    The maintainer gives three things: the email subject, what went wrong, and
    screenshots. `component` and `severity` start blank on purpose -- asking a
    non-programmer to classify a fault he has only just noticed gets a wrong
    answer and slows him down. The assistant fills both in when it reads the
    report.
    """
    if component and component not in COMPONENTS:
        raise ValueError(f"unknown component {component!r}")
    if severity not in SEVERITIES:
        severity = "normal"
    ts = now_iso()
    return db.execute(
        "INSERT INTO issues (run_id, component, title, body, severity, status, reporter,"
        " subject_text, created_at, updated_at) VALUES (?,?,?,?,?,'open',?,?,?,?)",
        (run_id or None, component, str(title or "").strip()[:200], str(body or "").strip(),
         severity, reporter or "", str(subject_text or "").strip()[:300], ts, ts),
    )


def attach(db, settings, issue_id: int, *, filename, content_type, data: bytes) -> dict:
    """Store one piece of evidence. Returns {"ok": bool, ...} -- a rejected
    attachment never fails the report it belongs to."""
    if not data:
        return {"ok": False, "why": f"{safe_name(filename)}: empty file, skipped"}
    if len(data) > MAX_FILE_BYTES:
        mb = MAX_FILE_BYTES // (1024 * 1024)
        return {"ok": False, "why": f"{safe_name(filename)}: bigger than {mb} MB, skipped"}
    row = db.one("SELECT COUNT(*) AS c FROM issue_files WHERE issue_id = ?", (issue_id,))
    have = int(row["c"]) if row else 0
    if have >= MAX_FILES:
        return {"ok": False, "why": f"at most {MAX_FILES} attachments per report"}
    kind = kind_of(content_type, filename)
    seq = have + 1
    name = safe_name(filename, f"{kind}-{seq}")
    if "." not in name:
        name += ext_for(content_type)
    d = issue_dir(settings, issue_id)
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"{seq:02d}-{name}"
    dest.write_bytes(data)
    db.execute(
        "INSERT INTO issue_files (issue_id, kind, filename, path, content_type, bytes, created_at)"
        " VALUES (?,?,?,?,?,?,?)",
        (issue_id, kind, name, str(dest.relative_to(issues_root(settings))),
         str(content_type or "application/octet-stream")[:100], len(data), now_iso()),
    )
    return {"ok": True, "kind": kind, "name": name, "bytes": len(data)}


def add_note(db, issue_id: int, *, author: str, body: str, role: str = "human") -> int:
    body = str(body or "").strip()
    if not body:
        raise ValueError("empty note")
    nid = db.execute(
        "INSERT INTO issue_notes (issue_id, author, role, body, created_at) VALUES (?,?,?,?,?)",
        (issue_id, author or "", role, body, now_iso()),
    )
    db.execute("UPDATE issues SET updated_at = ? WHERE id = ?", (now_iso(), issue_id))
    return nid


def set_status(db, issue_id: int, status: str, *, resolution=None) -> None:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    fields = {"status": status, "updated_at": now_iso()}
    if resolution is not None:
        fields["resolution"] = str(resolution).strip()
    db.update("issues", issue_id, **fields)


# ------------------------------------------------------------------- reading
def get(db, issue_id) -> dict | None:
    row = db.one("SELECT * FROM issues WHERE id = ?", (issue_id,))
    if row is None:
        return None
    d = dict(row)
    d["files"] = [dict(r) for r in db.all(
        "SELECT * FROM issue_files WHERE issue_id = ? ORDER BY id", (issue_id,))]
    d["notes"] = [dict(r) for r in db.all(
        "SELECT * FROM issue_notes WHERE issue_id = ? ORDER BY id", (issue_id,))]
    d["component_name"] = COMPONENTS.get(d["component"], ("Not yet classified", ""))[0]
    return d


def file_row(db, issue_id, file_id) -> dict | None:
    r = db.one("SELECT * FROM issue_files WHERE id = ? AND issue_id = ?", (file_id, issue_id))
    return dict(r) if r else None


def resolve_path(settings, row: dict) -> Path | None:
    """The stored path, re-checked against the issues root. A row is data, so
    it is never trusted to stay inside where it was written."""
    root = issues_root(settings).resolve()
    try:
        p = (root / str(row.get("path") or "")).resolve()
    except OSError:
        return None
    if root not in p.parents or not p.is_file():
        return None
    return p


def listing(db, *, status: str = "", component: str = "", run_id=None,
            limit: int = 200, offset: int = 0) -> list[dict]:
    where, params = [], []
    if status in STATUSES:
        where.append("i.status = ?")
        params.append(status)
    elif status == "live":
        where.append("i.status IN ('open','ack')")
    if component in COMPONENTS:
        where.append("i.component = ?")
        params.append(component)
    if run_id:
        where.append("i.run_id = ?")
        params.append(run_id)
    sql = ("SELECT i.*, r.project_name, r.subject,"
           " (SELECT COUNT(*) FROM issue_files f WHERE f.issue_id = i.id) AS n_files,"
           " (SELECT COUNT(*) FROM issue_notes n WHERE n.issue_id = i.id) AS n_notes"
           " FROM issues i LEFT JOIN runs r ON r.id = i.run_id")
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += (" ORDER BY CASE i.status WHEN 'open' THEN 0 WHEN 'ack' THEN 1 ELSE 2 END,"
            " CASE i.severity WHEN 'blocking' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END,"
            " i.id DESC LIMIT ? OFFSET ?")
    out = []
    for r in db.all(sql, (*params, limit, offset)):
        d = dict(r)
        label, covers = COMPONENTS.get(d["component"], ("Not yet classified", ""))
        d["component_name"] = label
        d["component_covers"] = covers
        out.append(d)
    return out


def counts(db) -> dict:
    out = {k: 0 for k in STATUSES}
    for r in db.all("SELECT status, COUNT(*) AS c FROM issues GROUP BY status"):
        if r["status"] in out:
            out[r["status"]] = int(r["c"])
    out["live"] = out["open"] + out["ack"]
    out["total"] = sum(out[k] for k in STATUSES)
    return out


def by_component(db) -> dict:
    out = {k: 0 for k in COMPONENTS}
    for r in db.all("SELECT component, COUNT(*) AS c FROM issues"
                    " WHERE status IN ('open','ack') GROUP BY component"):
        if r["component"] in out:
            out[r["component"]] = int(r["c"])
    return out


# ------------------------------------------------- what an agent reads instead
def run_context(db, run_id) -> dict:
    """The run, as evidence. Everything the pipeline already decided and wrote
    down about this email, so a report never arrives without its own facts."""
    r = db.get_run(run_id)
    if r is None:
        return {"id": run_id, "missing": True}
    keys = set(r.keys())
    try:
        notes = json.loads(r["review_notes"] or "[]")
    except (TypeError, ValueError):
        notes = []
    warn = db.all("SELECT stage, level, message FROM events WHERE run_id = ?"
                  " AND level IN ('warn','error') ORDER BY id DESC LIMIT 60", (run_id,))
    out = {
        "id": r["id"],
        "project": r["project_name"],
        "subject": r["subject"],
        "from": r["from_addr"],
        "received_at": r["received_at"],
        "status": r["status"],
        "stage_reached": r["stage"],
        "items": r["item_count"],
        "pipeline_flagged_for_review": bool(r["needs_review"]),
        "pipeline_review_notes": notes,
        "failure": r["failure"] if "failure" in keys else None,
        "output_path": r["output_path"] if "output_path" in keys else None,
        "warnings": [{"stage": e["stage"], "level": e["level"], "message": e["message"]} for e in warn],
    }
    rows = db.all("SELECT * FROM deliveries WHERE run_id = ? ORDER BY id", (run_id,))
    if rows:
        dk = set(rows[0].keys())
        out["delivered"] = [{k: d[k] for k in ("kind", "name", "status", "remote_path") if k in dk}
                            for d in rows]
    return out


def export(db, *, status: str = "live", limit: int = 100) -> dict:
    """Every open report with its evidence and its run, in one object.

    This is the bridge to the console's maintenance chat: one GET and an agent
    has the maintainer's words, the screenshots, the voice notes, and what the
    pipeline itself said about the same run -- without being handed the DB.
    """
    out = []
    for r in listing(db, status=status, limit=limit):
        full = get(db, r["id"]) or {}
        entry = {
            "issue": r["id"],
            "component": r["component"],
            "component_name": r["component_name"],
            "component_covers": r["component_covers"],
            "severity": r["severity"],
            "severity_means": SEVERITIES.get(r["severity"], ""),
            "status": r["status"],
            "reported_by": r["reporter"] or None,
            "reported_at": r["created_at"],
            "title": r["title"] or None,
            "email_subject_as_typed": (r["subject_text"] if "subject_text" in r.keys()
                                       else None),
            "maintainer_said": r["body"],
            "attachments": [
                {"kind": f["kind"], "name": f["filename"], "bytes": f["bytes"],
                 "content_type": f["content_type"],
                 "fetch": f"/console/issues/{r['id']}/files/{f['id']}"}
                for f in full.get("files", [])
            ],
            "discussion": [
                {"by": n["author"], "role": n["role"], "at": n["created_at"], "said": n["body"]}
                for n in full.get("notes", [])
            ],
            "resolution": r["resolution"] or None,
        }
        if r["run_id"]:
            entry["run"] = run_context(db, r["run_id"])
        out.append(entry)
    return {
        "generated_at": now_iso(),
        "components": {k: {"name": v[0], "covers": v[1]} for k, v in COMPONENTS.items()},
        "severities": SEVERITIES,
        "count": len(out),
        "issues": out,
    }
