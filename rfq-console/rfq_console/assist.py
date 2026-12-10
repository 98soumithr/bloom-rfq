"""The console's own maintainer.

A maintainer types the email subject, says what came out wrong, and attaches
screenshots. This module does the rest: finds the run, collects what the
pipeline itself recorded about it, puts the likely source files and the
screenshots in front of Claude, and gets back a diagnosis with an exact
proposed change.

It never writes to /app. The web process runs as uid 10001 and the source tree
is read-only to it, which is the right way round: this module can read the
code, prove a patch would apply and compile, and queue it -- but applying it to
production is a separate, human step: `as_patch_text` renders the proposal for
a developer to review and apply.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from . import issues
from .pipeline import llm

# Only these may ever be proposed for change, and only .py files inside them.
# redactor2 and extraction_rev2 live in the OCR container and are not mounted
# here, so a redaction fix can be diagnosed but never auto-applied.
WRITABLE_ROOTS = ("/app/rfq_console",)
READABLE_ROOTS = ("/app/rfq_console",)

MIN_FIND_CHARS = 30          # a shorter anchor is too easy to match by accident
MAX_SOURCE_CHARS = 150_000   # across all files handed to the model
MAX_FILES = 5
MAX_SHOTS = 6
MAX_CONCURRENT = 2

_running = threading.Semaphore(MAX_CONCURRENT)

# What the report sounds like -> which files to put in front of the model.
ROUTES: list[tuple[str, list[str]]] = [
    (r"sub ?folder|folder structure|folder name|no folder|empty folder|item folder",
     ["pipeline/combine.py", "pipeline/deliver.py"]),
    (r"photo|image|picture|crop|cut ?out|thumbnail|jpg|jpeg",
     ["pipeline/crops.py", "pipeline/combine.py"]),
    (r"drawing|elevation|cad|dimension|title block",
     ["pipeline/crops.py", "pipeline/combine.py"]),
    (r"sheet|line item|column|lamping|qty|quantity|finish|socket",
     ["pipeline/combine.py", "pipeline/reconcile.py", "sheetbuild.py"]),
    (r"redact|black(?:ed)? out|client name|designer|leak|logo|wordmark",
     ["pipeline/redact.py", "pipeline/verify.py"]),
    (r"master|quote sheet", ["master_sheet.py"]),
    (r"item code|wrong item|missing item|extra item|duplicate",
     ["pipeline/combine.py", "pipeline/items.py"]),
    (r"email|inbox|intake|attachment|not picked|skipped|zip",
     ["pipeline/classify.py", "pipeline/decide.py", "pipeline/unpack.py"]),
    (r"body|description|spec|fixture",
     ["pipeline/body.py", "pipeline/decide.py"]),
    (r"alert|notif|did not email|no email",
     ["pipeline/notify.py"]),
]
DEFAULT_FILES = ["pipeline/combine.py", "pipeline/deliver.py"]

SYSTEM = """You maintain the Bloom RFQ pipeline: an email arrives with a lighting \
request-for-quote, and 13 stages turn it into a redacted package a factory can \
work from -- a line-item sheet, one Dropbox subfolder per item with its PDF, \
product photo and engineering drawing, plus a row on a master quote sheet.

You are being shown a problem report from a maintenance person who is NOT a \
programmer, together with what the pipeline itself recorded about that run and \
the source of the files most likely responsible.

Your job is to work out what actually went wrong and propose one exact change.

Rules you must follow:

* Diagnose from the evidence in front of you. The run's own review notes and \
warnings are usually the fastest route to the cause -- read them first.
* If the evidence does not support a confident diagnosis, say so and set \
confidence to "low". A wrong fix to this pipeline sends a client's name to a \
factory or strips every product photo from every job. Saying "I need to see X" \
is a good answer.
* Every change must be an EXACT string replacement. `find` must be copied \
character for character from the source you were given, including indentation, \
and must appear exactly once in that file. Include enough surrounding lines to \
be unambiguous -- at least 30 characters, and prefer a whole function or block.
* `replace` must be complete, valid Python that compiles in place of `find`. \
Keep the file's existing style. Add a short comment naming the date and the \
symptom, as the rest of this codebase does.
* Never propose a change to a file you were not shown.
* Prefer the narrowest change that fixes the reported symptom. Do not \
refactor, do not rename, do not tidy.
* If the right fix is in the redactor or the extraction service, say so in \
`fix.summary` and return an empty `changes` list -- those run in a different \
container and cannot be patched from here.

Reply with ONLY a JSON object, no prose around it:

{
  "understood": "what the maintainer is reporting, in one or two plain sentences",
  "component": one of "intake" | "subfolder" | "sheet" | "production" | "handnotes" | "master",
  "severity": one of "blocking" | "normal" | "minor",
  "diagnosis": "what is actually going wrong, and why, in plain English a non-programmer can follow",
  "evidence": ["each thing you relied on, naming its source"],
  "confidence": one of "high" | "medium" | "low",
  "needs_more": "what you would need in order to be sure (empty string if confidence is high)",
  "fix": {
    "summary": "one line: what the change does",
    "risk": "what else this could affect, and what would prove it worked",
    "changes": [
      {"file": "pipeline/combine.py",
       "find": "exact text from the file",
       "replace": "exact replacement text",
       "why": "one line"}
    ]
  }
}"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------ finding the run
_WORD = re.compile(r"[A-Za-z0-9]{3,}")
_NOISE = {"the", "and", "for", "rfq", "quote", "request", "fwd", "re", "lighting",
          "project", "new", "please", "hotel", "from", "with", "your"}


def match_runs(db, subject: str, limit: int = 6) -> list[dict]:
    """Runs whose subject or project name looks like what was typed.

    Exact-ish first (a LIKE on the whole string), then word overlap, because a
    maintainer types what he remembers, not what the mail header said.
    """
    s = (subject or "").strip()
    if not s:
        return []
    rows = db.all(
        "SELECT id, subject, project_name, received_at, status, item_count, output_path"
        " FROM runs WHERE status != 'ignored' AND (subject LIKE ? OR project_name LIKE ?)"
        " ORDER BY received_at DESC LIMIT ?", (f"%{s}%", f"%{s}%", limit))
    if rows:
        return [dict(r) for r in rows]

    want = {w.lower() for w in _WORD.findall(s)} - _NOISE
    if not want:
        return []
    scored = []
    for r in db.all(
            "SELECT id, subject, project_name, received_at, status, item_count, output_path"
            " FROM runs WHERE status != 'ignored' ORDER BY received_at DESC LIMIT 400"):
        hay = {w.lower() for w in _WORD.findall(f"{r['subject'] or ''} {r['project_name'] or ''}")}
        hit = len(want & hay)
        if hit:
            scored.append((hit / len(want), hit, dict(r)))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    return [d for score, _, d in scored[:limit] if score >= 0.34]


# ------------------------------------------------------- what we hand the model
def pick_files(text: str) -> list[str]:
    t = (text or "").lower()
    out: list[str] = []
    for pattern, files in ROUTES:
        if re.search(pattern, t):
            for f in files:
                if f not in out:
                    out.append(f)
    for f in DEFAULT_FILES:
        if f not in out:
            out.append(f)
    return out[:MAX_FILES]


def read_sources(rel_paths: list[str]) -> dict[str, str]:
    """Read the named console source files. Paths are relative to the package."""
    base = Path("/app/rfq_console").resolve()
    out: dict[str, str] = {}
    budget = MAX_SOURCE_CHARS
    for rel in rel_paths:
        if budget <= 0:
            break
        try:
            p = (base / rel).resolve()
        except OSError:
            continue
        if base not in p.parents or p.suffix != ".py" or not p.is_file():
            continue
        try:
            text = p.read_text()
        except OSError:
            continue
        if len(text) > budget:
            text = text[:budget] + "\n\n# ... truncated for length ...\n"
        out[rel] = text
        budget -= len(text)
    return out


def gather_context(db, settings, run_id: str) -> dict:
    """What the pipeline already decided about this email."""
    ctx = issues.run_context(db, run_id)
    try:
        from .pipeline.context import RunContext, STAGES
        rc = RunContext(settings, db, run_id)
        outs = {}
        for stage in ("decide", "combine", "redact", "verify"):
            o = rc.load_output(stage)
            if o:
                outs[stage] = o
        combine = outs.get("combine") or {}
        items = combine.get("items") or (outs.get("decide") or {}).get("items") or []
        ctx["items_as_built"] = [
            {k: it.get(k) for k in ("code", "qty", "image", "cropped", "drawings",
                                    "from", "pages", "item_pdf", "source_key")
             if k in it}
            for it in items[:60]
        ]
        ctx["combine_notes"] = (combine.get("notes") or [])[:40]
        ctx["verify"] = {k: v for k, v in (outs.get("verify") or {}).items()
                         if k in ("ok", "flags", "severity", "checked")}
        rd = outs.get("redact") or {}
        ctx["redaction_flags"] = (rd.get("flags") or [])[:40]
    except Exception as exc:  # noqa: BLE001 - context is best effort
        ctx["context_note"] = f"could not read stage outputs: {type(exc).__name__}: {exc}"
    return ctx


def shots_as_jpeg(settings, issue_id: int, db) -> list[bytes]:
    """The report's screenshots, as JPEG, because llm.ask_json sends image/jpeg."""
    from PIL import Image

    out: list[bytes] = []
    rows = db.all("SELECT * FROM issue_files WHERE issue_id = ? AND kind = 'screenshot'"
                  " ORDER BY id LIMIT ?", (issue_id, MAX_SHOTS))
    for r in rows:
        p = issues.resolve_path(settings, dict(r))
        if p is None:
            continue
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((1600, 1600))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=82, optimize=True)
                out.append(buf.getvalue())
        except Exception:  # noqa: BLE001 - a broken screenshot is not fatal
            continue
    return out


def build_prompt(issue: dict, context: dict | None, sources: dict[str, str],
                 n_shots: int) -> str:
    parts = ["## The maintainer's report\n",
             f"Email subject as typed: {issue.get('subject_text') or '(not given)'}\n",
             f"Reported by: {issue.get('reporter') or 'unknown'}\n",
             f"\nWhat they said went wrong:\n\n{issue.get('body') or '(nothing typed)'}\n"]
    if n_shots:
        parts.append(f"\n{n_shots} screenshot(s) are attached to this message, in order.\n")
    if context:
        parts.append("\n## What the pipeline itself recorded about this run\n\n")
        parts.append("```json\n" + json.dumps(context, indent=1, default=str)[:60_000] + "\n```\n")
    else:
        parts.append("\n## No run matched\n\nThe subject did not match any email in the console, "
                     "so there is no run context. Diagnose from the description and screenshots, "
                     "and say in `needs_more` which email you would need.\n")
    parts.append("\n## Source of the files most likely responsible\n")
    for rel, text in sources.items():
        parts.append(f"\n### {rel}\n\n```python\n{text}\n```\n")
    parts.append("\nNow reply with the JSON object described in the system prompt, and nothing else.")
    return "".join(parts)


def _ask(settings, system: str, text: str, images: list[bytes], max_tokens: int) -> dict:
    """Same credential and the same JSON parser the pipeline uses, with a model
    that can be pointed somewhere stronger than the page classifier."""
    import base64

    import anthropic

    if not settings.anthropic_api_key:
        raise llm.LLMError("ANTHROPIC_API_KEY is not set in this container")
    content: list[dict] = []
    for img in images:
        content.append({"type": "image", "source": {"type": "base64",
                                                    "media_type": "image/jpeg",
                                                    "data": base64.b64encode(img).decode()}})
    content.append({"type": "text", "text": text})
    model = getattr(settings, "assist_model", None) or settings.classifier_model
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key,
                                 timeout=max(settings.llm_timeout_s, 180), max_retries=1)
    try:
        resp = client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                      messages=[{"role": "user", "content": content}])
    except Exception as exc:
        raise llm.LLMError(f"{type(exc).__name__}: {exc}") from exc
    reply = "".join(getattr(b, "text", "") for b in resp.content)
    data = llm.extract_json(reply)
    data["_model"] = model
    return data


# ---------------------------------------------------------- validating a patch
def validate_changes(changes) -> list[dict]:
    """Can each change actually be applied, and does the result compile?

    Done by reading the file and applying the edit in memory. Nothing is
    written. A change that fails here can never be queued.
    """
    base = Path("/app/rfq_console").resolve()
    out: list[dict] = []
    by_file: dict[str, str] = {}
    for i, ch in enumerate(list(changes or []), 1):
        rel = str((ch or {}).get("file") or "").strip().lstrip("/")
        rel = rel.replace("app/rfq_console/", "", 1)
        find = (ch or {}).get("find") or ""
        repl = (ch or {}).get("replace") or ""
        res = {"n": i, "file": rel, "why": (ch or {}).get("why") or "", "ok": False,
               "find": find, "replace": repl}
        try:
            p = (base / rel).resolve()
        except OSError:
            res["problem"] = "that path is not usable"
            out.append(res)
            continue
        if base not in p.parents or p.suffix != ".py" or not p.is_file():
            res["problem"] = f"{rel} is not a console source file this can change"
            out.append(res)
            continue
        if not any(str(p).startswith(r) for r in WRITABLE_ROOTS):
            res["problem"] = f"{rel} is outside the part of the system this can change"
            out.append(res)
            continue
        if len(find) < MIN_FIND_CHARS:
            res["problem"] = (f"the text to find is only {len(find)} characters -- too short to be "
                              f"sure it matches the right place")
            out.append(res)
            continue
        if find == repl:
            res["problem"] = "the replacement is identical to the original"
            out.append(res)
            continue
        current = by_file.get(rel)
        if current is None:
            try:
                current = p.read_text()
            except OSError as exc:
                res["problem"] = f"cannot read {rel}: {exc}"
                out.append(res)
                continue
        hits = current.count(find)
        if hits != 1:
            res["problem"] = (f"the text to find appears {hits} times in {rel} -- it must appear "
                              f"exactly once")
            out.append(res)
            continue
        updated = current.replace(find, repl, 1)
        try:
            compile(updated, str(p), "exec")
        except SyntaxError as exc:
            res["problem"] = f"the result would not compile: line {exc.lineno}: {exc.msg}"
            out.append(res)
            continue
        by_file[rel] = updated
        res["ok"] = True
        res["lines"] = f"{len(find.splitlines())} line(s) -> {len(repl.splitlines())} line(s)"
        out.append(res)
    return out


# --------------------------------------------------------------- the DB record
def start(db, settings, issue_id: int, *, requested_by: str) -> int:
    """Open a fix record and diagnose in the background."""
    fix_id = db.execute(
        "INSERT INTO issue_fixes (issue_id, status, requested_by, created_at, updated_at)"
        " VALUES (?,'working',?,?,?)", (issue_id, requested_by, now_iso(), now_iso()))
    t = threading.Thread(target=_work, args=(db, settings, issue_id, fix_id),
                         name=f"assist-{fix_id}", daemon=True)
    t.start()
    return fix_id


def _work(db, settings, issue_id: int, fix_id: int) -> None:
    if not _running.acquire(timeout=600):
        db.update("issue_fixes", fix_id, status="error", updated_at=now_iso(),
                  error="too many diagnoses running at once; try again in a minute")
        return
    t0 = time.time()
    try:
        issue = issues.get(db, issue_id) or {}
        run_id = issue.get("run_id")
        context = gather_context(db, settings, run_id) if run_id else None
        shots = shots_as_jpeg(settings, issue_id, db)
        files = pick_files(f"{issue.get('body') or ''} {issue.get('subject_text') or ''}")
        sources = read_sources(files)
        prompt = build_prompt(issue, context, sources, len(shots))
        data = _ask(settings, SYSTEM, prompt, shots, max_tokens=12_000)

        fix = data.get("fix") or {}
        checks = validate_changes(fix.get("changes"))
        appliable = bool(checks) and all(c["ok"] for c in checks)
        db.update("issue_fixes", fix_id,
                  status="ready", updated_at=now_iso(),
                  model=data.get("_model") or "",
                  took_s=round(time.time() - t0, 1),
                  understood=str(data.get("understood") or ""),
                  diagnosis=str(data.get("diagnosis") or ""),
                  confidence=str(data.get("confidence") or ""),
                  needs_more=str(data.get("needs_more") or ""),
                  summary=str(fix.get("summary") or ""),
                  risk=str(fix.get("risk") or ""),
                  evidence=json.dumps(data.get("evidence") or []),
                  changes=json.dumps(fix.get("changes") or []),
                  checks=json.dumps(checks),
                  appliable=1 if appliable else 0,
                  files_read=json.dumps(list(sources)),
                  shots_read=len(shots))
        # Claude's own classification, so the human never had to pick one.
        comp = str(data.get("component") or "")
        sev = str(data.get("severity") or "")
        fields = {}
        if comp in issues.COMPONENTS:
            fields["component"] = comp
        if sev in issues.SEVERITIES:
            fields["severity"] = sev
        if fields:
            db.update("issues", issue_id, **fields)
    except Exception as exc:  # noqa: BLE001 - the report must survive a bad diagnosis
        db.update("issue_fixes", fix_id, status="error", updated_at=now_iso(),
                  took_s=round(time.time() - t0, 1),
                  error=f"{type(exc).__name__}: {exc}",
                  trace=traceback.format_exc()[-4000:])
    finally:
        _running.release()


def get_fix(db, fix_id: int) -> dict | None:
    r = db.one("SELECT * FROM issue_fixes WHERE id = ?", (fix_id,))
    if r is None:
        return None
    d = dict(r)
    for k in ("evidence", "changes", "checks"):
        try:
            d[k] = json.loads(d.get(k) or "[]")
        except (TypeError, ValueError):
            d[k] = []
    try:
        d["files_read"] = json.loads(d.get("files_read") or "[]")
    except (TypeError, ValueError):
        d["files_read"] = []
    return d


def fixes_for(db, issue_id: int) -> list[dict]:
    return [get_fix(db, r["id"]) or {} for r in db.all(
        "SELECT id FROM issue_fixes WHERE issue_id = ? ORDER BY id DESC", (issue_id,))]


# ----------------------------------------------------- handing it to a person
def as_patch_text(fix: dict) -> str:
    """The proposal as something a developer can read, review and apply by hand.

    Deliberately not machine-applied. Validation proves a change APPLIES and
    COMPILES; it cannot prove the change is RIGHT. On 11 Oct a patch of mine
    did both and still sent one item's elevation drawing to another item's
    folder -- only a re-run found it. So the last step stays human.
    """
    out = [f"# proposal {fix.get('id')} for report {fix.get('issue_id')}",
           f"# {fix.get('summary') or '(no summary)'}",
           f"# confidence: {fix.get('confidence') or 'unknown'} | model: {fix.get('model') or '?'}",
           f"# risk: {fix.get('risk') or '-'}", ""]
    for c in fix.get("checks") or []:
        state = "verified: applies once and compiles" if c.get("ok") else f"PROBLEM: {c.get('problem')}"
        out += [f"# ---- {c.get('file')} -- {state}",
                f"# why: {c.get('why') or '-'}", "",
                "# FIND:", c.get("find") or "", "", "# REPLACE WITH:", c.get("replace") or "", ""]
    return "\n".join(out)
