"""Stage 10 — deliver: build the Dropbox manifest (A2 layout); n8n uploads and confirms each file.

Under DROPBOX_ROOT (default /DEMO):
<Project>/Design Intent Specs Cut Sheet/<stem> ORIGINAL.pdf      our own copy of each processed spec PDF
<Project>/Design Intent Specs Cut Sheet/<email subject>.eml
<Project>/Design Intent Specs Cut Sheet/<CODE>/<CODE>.pdf|.jpg (+ <CODE> DRAWING n.jpg)   item folders, next to Factory/
<Project>/Design Intent Specs Cut Sheet/<Project> Factory Sheet.xlsx          the cost sheet (Oct 6 deltas: out of Factory/)
<Project>/Design Intent Specs Cut Sheet/Factory/<Project> REDACTED.pdf        the AI-redacted PDF, and nothing else of ours

Factory/ is where the team saves its own "FINAL FACTORY" copy (with Chris' notes) next to ours, so nothing we
deliver there ever overwrites or deletes a file: a re-run whose redacted PDF differs gets "REDACTED v2.pdf",
"v3"..., and the earlier versions stay in Dropbox.
<Project>/_INTERNAL - do not send/_REDACTION_REVIEW (INTERNAL ONLY).pdf
<Project>/_INTERNAL - do not send/_REDACTION_REPORT.csv
<Project>/_INTERNAL - do not send/_EXTRACTION_REVIEW - <stem>.json

Every folder and file name goes through the one Dropbox rule (project_name.dropbox_safe).
Ignored attachments (forms, schedules, support docs) are not delivered; they stay in the .eml.
"""
from __future__ import annotations

import time
from pathlib import Path, PurePosixPath

from ..db import Database
from .context import RunContext
from .project_name import dropbox_safe, safe_file_name

DROPBOX_BLOCK = 4 * 1024 * 1024


def file_hashes(path: Path) -> tuple[str, str]:
    """(sha256, Dropbox content_hash) in one streaming pass."""
    import hashlib

    whole = hashlib.sha256()
    blocks = []
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(DROPBOX_BLOCK)
            if not chunk:
                break
            whole.update(chunk)
            blocks.append(hashlib.sha256(chunk).digest())
    return whole.hexdigest(), hashlib.sha256(b"".join(blocks)).hexdigest()

SUBFOLDER = "DESIGN INTENT SPECS CUT SHEET"
INTERNAL = "_INTERNAL - do not send"
HANDNOTES_FOLDER = "HANDWRITTEN NOTES"
HANDNOTES_README = "HOW TO USE THIS FOLDER.txt"
HANDNOTES_TEXT = """HANDWRITTEN NOTES
=================

Put your marked-up scans in this folder.

What happens then
-----------------
Anything you drop in here is read automatically, and whatever you have
written by hand is added to the factory sheet for this project. You do not
need to tell anyone or send the file anywhere. You will get an email saying
exactly what was read and which cells it went into.

Nothing you write replaces what is already in the sheet. It is added to it,
so the original value and your note both stay there.

How to mark up a page
---------------------
1. Write in RED or BLUE pen. Black ink is read as printed text and ignored,
   so a note in black pen will not come through.

2. Write your note next to the item code already printed on the page --
   LT-04, GR-501, OPTION-2 and so on. You do not need to write the code
   yourself; it is read off the page. What matters is that the note sits
   beside the item it is about, so it can be matched to the right row.

   If a page covers several fixtures, keep each note close to its own one.
   A note floating in a margin with no item near it cannot be placed, so it
   gets sent to the team to sort out by hand instead.

3. Keep notes short -- a few words. "ANTIQUE BRASS", "QTY-4", "PLEASE
   CONFIRM". Long sentences look like printed text and get dropped.

4. To correct something, cross out the printed value and write the new one
   beside it in colour. Both end up in the sheet, yours underneath.

5. Scan it as a PDF and drop it in here. Several pages in one PDF is fine.
   Several PDFs is fine too.

If you upload the same scan twice nothing is duplicated.
"""
INTERNAL_KINDS = {"redaction_review", "redaction_report", "extraction_review"}
# Kept on the server, not uploaded: a JPEG of a whole page the item's own PDF
# already contains. Everything else combine.py plans is delivered -- the
# cropped product photo (item_image), the reference photos (item_ref_image),
# the email images placed on an item by OCR (item_spec_image), and the whole
# page of an engineering drawing (item_drawing), which is the one page that is
# only useful entire, because cropping it loses the dimension strings.
SKIP_UPLOAD_KINDS = {"item_page_image"}
NO_OVERWRITE_KINDS = {"factory_pdf", "handnotes_readme"}
SHADOW_FOLDER = "SHADOW"


def output_root(ctx: RunContext) -> str:
    """Where this run's folders go.

    A shadow run is a comparison against what the live pipeline already
    delivered, so it is kept in its own tree. Same project name, same
    structure underneath, one level deeper -- which makes the two directly
    comparable folder by folder.
    """
    root = ctx.settings.dropbox_root
    return f"{root}/{SHADOW_FOLDER}" if getattr(ctx, "shadow", False) else root  # uploaded with Dropbox mode "add": never replaces a file in Factory/
FACTORY_HISTORY = "deliver/factory_history.json"  # every Factory/ path this run ever planned, with its sha256


def project_folder(ctx: RunContext) -> str:
    """The run's own project folder under DROPBOX_ROOT.

    Two different emails can carry the same project name (a small follow-up and the big spec package for
    "Intercontinental Times Square"). They must never share a folder: the second upload would overwrite the
    first one's FACTORY.pdf and Factory Sheet. The earliest run keeps the plain name; any other run gets
    "<name> (2)", "(3)"… A rerun of a run keeps the folder it already has."""
    s = ctx.settings
    name = (ctx.load_output("decide") or {})["project"]["folder"]
    for n in range(1, 50):
        folder = name if n == 1 else f"{name} ({n})"
        prefix = f"{output_root(ctx)}/{folder}/".lower()
        owners = {r["run_id"] for r in ctx.db.all(
            "SELECT DISTINCT run_id FROM deliveries WHERE lower(substr(dropbox_path, 1, ?)) = ?",
            (len(prefix), prefix))} - {ctx.run_id}
        if not owners or ctx.run_id < min(owners) and ctx.db.one(
                "SELECT 1 FROM deliveries WHERE run_id = ? AND lower(substr(dropbox_path, 1, ?)) = ?",
                (ctx.run_id, len(prefix), prefix)):
            return folder
    return f"{name} ({ctx.run_id[-6:]})"


def redacted_path(ctx: RunContext, stem: str, local: Path) -> str:
    """Dropbox path for this run's redacted PDF in Factory/ -- never the path of a different earlier version.

    The same bytes keep the name they were delivered under; different bytes get the next free "vN"."""
    import re

    sha, _ = file_hashes(local)
    pat = re.compile(re.escape(stem.lower()) + r"(?: v(\d+))?\.pdf$")
    newest = 0
    known = [(r["dropbox_path"], r["sha256"]) for r in ctx.db.all(
        "SELECT dropbox_path, sha256 FROM deliveries WHERE run_id = ?", (ctx.run_id,))]
    known += [(p, h) for p, h in _factory_history(ctx).items()]
    for path, h in known:
        m = pat.match(path.lower())
        if not m:
            continue
        if h == sha:
            return path
        newest = max(newest, int(m.group(1) or 1))
    return f"{stem}.pdf" if newest == 0 else f"{stem} v{newest + 1}.pdf"


def _factory_history(ctx: RunContext) -> dict[str, str]:
    """{dropbox_path: sha256} of every Factory/ file this run has planned. A rerun drops the delivery rows of
    paths it no longer uses, and a reset drops undelivered ones; without this record a later rerun could hand the
    first name back to different bytes."""
    import json

    path = ctx.run_dir / FACTORY_HISTORY
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def _remember_factory(ctx: RunContext, entries: list[dict]) -> None:
    import json

    hist = _factory_history(ctx)
    for e in entries:
        if e["kind"] in NO_OVERWRITE_KINDS:
            hist.setdefault(e["dropbox_path"], e["sha256"])
    path = ctx.run_dir / FACTORY_HISTORY
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hist, indent=1), encoding="utf-8")


def build_entries(ctx: RunContext, project: str | None = None) -> list[dict]:
    s = ctx.settings
    decision = ctx.load_output("decide") or {}
    redact_out = ctx.load_output("redact") or {}
    extract_out = ctx.load_output("extract") or {}
    combine_out = ctx.load_output("combine") or {}
    unpack = ctx.load_output("unpack") or {}
    project = project or project_folder(ctx)
    root = f"{output_root(ctx)}/{project}"
    base = f"{root}/{SUBFOLDER}"
    entries: list[dict] = []

    def add(kind: str, local: Path, dropbox_path: str) -> None:
        # 11 Oct 2026: internal review artifacts stay on the server -- they are
        # what every diagnosis is done from -- but are no longer uploaded. They
        # were 55 MB of 139 MB, 40% of all Dropbox write volume, which is what
        # the recurring 429 "too_many_write_operations" is about.
        if kind in INTERNAL_KINDS:
            return
        if local.exists():
            entries.append({"kind": kind, "local": local, "dropbox_path": dropbox_path})

    # The folder the team drops marked-up scans into. It is created by putting
    # the instructions in it: Dropbox makes the parent folder on upload, and
    # "add" mode means a copy the team has edited is never overwritten.
    try:
        readme = ctx.run_dir / "deliver" / HANDNOTES_README
        readme.parent.mkdir(parents=True, exist_ok=True)
        readme.write_text(HANDNOTES_TEXT)
        add("handnotes_readme", readme, f"{root}/{HANDNOTES_FOLDER}/{HANDNOTES_README}")
    except OSError as exc:  # noqa: BLE001 - never fail a delivery over the readme
        ctx.log(f"could not plan the handwritten-notes folder ({exc})", stage="deliver", level="warn")

    # our own copy of every processed (and readable) spec PDF — never the server's
    for d in redact_out.get("docs", []):
        if d["source"] == "attachment" and d["readable"]:
            stem = dropbox_safe(PurePosixPath(d["name"]).stem, "spec")
            add("original", ctx.run_dir / d["path"], f"{base}/{stem} ORIGINAL.pdf")
    subject = unpack.get("top", {}).get("subject") or ""
    add("email", ctx.eml_path, f"{base}/{dropbox_safe(subject, project)}.eml")
    for it in combine_out.get("item_files", []):
        for f in it["files"]:
            # 10 Oct 2026 (Cleveland Clinic): skip cropped product images and page images —
            # only deliver item_pdf and item_drawing (the technical drawings).
            if f["kind"] in SKIP_UPLOAD_KINDS:
                continue
            folder = it["folder"] if it["folder"].strip().upper() != "FACTORY" else f"{it['folder']} (item)"
            add(f["kind"], ctx.run_dir / f["local"], f"{base}/{folder}/{safe_file_name(f['name'])}")
    rfiles = redact_out.get("files") or {}
    if rfiles.get("factory"):
        local = ctx.run_dir / rfiles["factory"]["path"]
        if local.exists():
            add("factory_pdf", local, redacted_path(ctx, f"{base}/FACTORY/{project} REDACTED", local))
    if combine_out.get("sheet"):
        add("factory_sheet", ctx.run_dir / combine_out["sheet"]["path"], f"{base}/{project} FACTORY SHEET.xlsx")
    if rfiles.get("review"):
        add("redaction_review", ctx.run_dir / rfiles["review"]["path"],
            f"{root}/{INTERNAL}/_REDACTION_REVIEW (INTERNAL ONLY).pdf")
    if rfiles.get("report"):
        add("redaction_report", ctx.run_dir / rfiles["report"]["path"], f"{root}/{INTERNAL}/_REDACTION_REPORT.csv")
    for key in extract_out.get("order") or []:
        d = (extract_out.get("docs") or {}).get(key) or {}
        if d.get("review_json"):
            stem = dropbox_safe(PurePosixPath(d["name"]).stem, "spec")
            add("extraction_review", ctx.run_dir / d["review_json"], f"{root}/{INTERNAL}/_EXTRACTION_REVIEW - {stem}.json")

    seen: dict[str, int] = {}
    for e in entries:  # never let two files land on the same Dropbox path (Dropbox is case-insensitive)
        p = e["dropbox_path"]
        k = p.lower()
        if k in seen:
            seen[k] += 1
            stem, dot, ext = p.rpartition(".")
            e["dropbox_path"] = f"{stem} ({seen[k]}).{ext}" if dot else f"{p} ({seen[k]})"
        else:
            seen[k] = 1
    return entries


def queue_master_rows(ctx: RunContext) -> dict | None:
    """Queue this run's Master Quote Sheet rows for n8n (see master_sheet.py). A run whose rows are already on the
    sheet is left alone; a rerun before that refreshes the plan. Never fails the delivery."""
    import json

    from .. import master_sheet

    s = ctx.settings
    if getattr(ctx, "shadow", False):
        ctx.log("Shadow run: no row written to the Master Quote Sheet", stage="deliver")
        return {"status": "skipped", "reason": "shadow run"}
    if not getattr(s, "master_sheet_enabled", False):
        return None
    try:
        payload = master_sheet.plan(ctx)
    except Exception as exc:  # noqa: BLE001 - the sheet is a log; the RFQ output still goes out
        ctx.log(f"Master Quote Sheet rows could not be planned ({exc}); add them by hand", stage="deliver", level="warn")
        return {"status": "error", "error": str(exc)[:300]}
    row = ctx.db.one("SELECT * FROM master_log WHERE run_id = ?", (ctx.run_id,))
    if row and row["status"] == "done":
        return {"status": "done", "result": json.loads(row["result"] or "null")}
    if row:
        ctx.db.update("master_log", row["id"], payload=json.dumps(payload), status="pending", attempts=0,
                      last_error=None, next_attempt_at=time.time())
    else:
        ctx.db.execute("INSERT INTO master_log (run_id, created_at, status, payload, next_attempt_at) "
                       "VALUES (?, ?, 'pending', ?, ?)", (ctx.run_id, time.time(), json.dumps(payload), time.time()))
    names = ", ".join(f"{payload['project'].upper()} {r['suffix']}" for r in payload["rows"])
    who = payload.get("contact_name") or "no contact name found"
    ctx.log(f"Master Quote Sheet: queued {names} (contact {who}"
            + (f", {payload['contact_email']}" if payload.get("contact_email") else "") + ")",
            stage="deliver", level="info" if payload.get("contact_name") else "warn")
    return {"status": "pending", "rows": names, "contact": payload.get("contact_name"),
            "contact_email": payload.get("contact_email")}


def run(ctx: RunContext) -> dict:
    s = ctx.settings
    db: Database = ctx.db
    project = project_folder(ctx)
    entries = build_entries(ctx, project)
    existing = {r["dropbox_path"]: r for r in db.all("SELECT * FROM deliveries WHERE run_id = ?", (ctx.run_id,))}
    keep_paths = set()
    oversize = []
    for e in entries:
        local: Path = e["local"]
        size = local.stat().st_size
        sha, chash = file_hashes(local)
        e["sha256"] = sha
        prev = existing.get(e["dropbox_path"])
        keep_paths.add(e["dropbox_path"])
        if prev and prev["status"] == "delivered" and prev["sha256"] == sha:
            # 5 Oct 2026 (Houston full rerun): the same bytes can come from a different local file on a rerun
            # (the extractor named the item folder ENTRY-CEILING-LIGHT-FIXTURE-LT-01 this time). Keep the record
            # pointing at the file this run produced, or Verify re-hashes a stale path -- which this run had
            # reused for another item -- and fails a delivery that is correct.
            rel = str(local.relative_to(ctx.run_dir))
            if prev["local_path"] != rel:
                db.update("deliveries", prev["id"], local_path=rel)
            continue  # already confirmed in an earlier attempt
        over = size > s.output_flag_bytes
        if over:
            oversize.append(e["dropbox_path"])
        rel = str(local.relative_to(ctx.run_dir))
        if prev:
            db.update("deliveries", prev["id"], local_path=rel, bytes=size, sha256=sha, status="pending", attempts=0,
                      last_error=None, next_attempt_at=time.time(), kind=e["kind"], oversize=1 if over else 0,
                      content_hash=chash, dropbox_meta=None)
        else:
            db.execute("""INSERT INTO deliveries (run_id, kind, local_path, dropbox_path, bytes, sha256, status,
                          next_attempt_at, oversize, content_hash) VALUES (?,?,?,?,?,?, 'pending', ?, ?, ?)""",
                       (ctx.run_id, e["kind"], rel, e["dropbox_path"], size, sha, time.time(), 1 if over else 0, chash))
    _remember_factory(ctx, entries)
    for path, row in existing.items():
        if path not in keep_paths:
            db.execute("DELETE FROM deliveries WHERE id = ?", (row["id"],))
    rows = db.all("SELECT * FROM deliveries WHERE run_id = ?", (ctx.run_id,))
    pending = [r for r in rows if r["status"] != "delivered"]
    folder = f"{output_root(ctx)}/{project}/{SUBFOLDER}"
    db.update_run(ctx.run_id, output_path=folder)
    master = queue_master_rows(ctx)
    ctx.log(f"Delivery manifest: {len(rows)} file(s), {len(pending)} waiting for n8n upload"
            + (f" (folder '{project}': another email already uses the plain project name)"
               if project != (ctx.load_output("decide") or {})["project"]["folder"] else "")
            + (f"; {len(oversize)} over {s.output_flag_bytes // (1024 * 1024)} MB" if oversize else ""), stage="deliver",
            level="warn" if oversize else "info")
    return {"folder": folder, "files": len(rows), "pending": len(pending), "oversize": oversize,
            "paths": [e["dropbox_path"] for e in entries], "master_sheet": master,
            "review_notes": [f"Output over {s.output_flag_bytes // (1024 * 1024)} MB: {p}" for p in oversize]}


def summary_line(out: dict) -> str:
    return f"{out.get('files', 0)} file(s) for {out.get('folder', '')}"
