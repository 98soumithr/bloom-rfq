"""Stage 9 — notify: every terminal state queues an alert to ALERT_EMAIL.

n8n fetches pending alerts and sends them with its Gmail credential; when SMTP_* is
configured the service sends directly instead (and falls back to n8n on SMTP errors).
"""
from __future__ import annotations

import html
import smtplib
import time
from email.message import EmailMessage

from ..config import Settings
from ..db import Database, loads

STATUS_WORDS = {
    "done": "Done",
    "done_review": "Done — needs review",
    "skipped": "Skipped",
    "failed": "Failed",
}


# How long a file-share link usually lasts. Only providers with a published,
# predictable window belong here; anything else gets the generic warning instead
# of a date we would be guessing at.
LINK_EXPIRY_DAYS = {"WeTransfer": 7, "Hightail": 14}


def recipients(settings: Settings) -> str:
    """Everyone on the trigger list, as one To: header.

    Falls back to ALERT_EMAIL only when the list is empty, so a misconfiguration
    is visible rather than silently sending to nobody.
    """
    addrs = [a for a in (settings.alert_recipients or []) if a and "@" in a]
    return ", ".join(dict.fromkeys(addrs)) or settings.alert_email


def cc_recipients(settings: Settings) -> str:
    """Everyone to CC on the completion alert (e.g. Jordan), as one Cc: header."""
    addrs = [a for a in (getattr(settings, "alert_cc", None) or []) if a and "@" in a]
    return ", ".join(dict.fromkeys(addrs))


def _clean_url(url: str) -> str:
    # Body text often ends a URL with markdown or sentence punctuation; a stray
    # trailing * would hand Bloom a broken link.
    return str(url or "").rstrip("*.,;:)]}'\"")


def _tidy_urls(text: str) -> str:
    """Strip markdown/sentence punctuation off URLs inside a sentence.

    The stored reason is built from body text, where a URL often ends up with a
    trailing * or ) attached. Harmless in a log, but this sentence goes to Bloom
    and they will click it.
    """
    import re
    # Only the markdown asterisk. Stripping brackets or full stops as well ate
    # the sentence's own punctuation and broke the line.
    return re.sub(r"(https?://[^\s)\]]*?)\*+", r"\1", str(text or ""))


def _expiry_note(received_at, days: int) -> str:
    if not days or not received_at:
        return ""
    from datetime import datetime, timedelta
    try:
        base = datetime.fromisoformat(str(received_at).replace("Z", "+00:00"))
    except ValueError:
        return ""
    gone = (base + timedelta(days=days)).strftime("%d %b %Y")
    return ("  Note: links like these usually stop working about %d days after the "
            "email was sent - for this one, around %s. Worth collecting early."
            % (days, gone))


def action_lines(settings: Settings, db: Database, run_id: str) -> list[str]:
    """For a skipped RFQ: what to do, which links to collect, and how long they last.

    Built only from what analyze_body already captured. The expiry is the
    provider's usual window applied to this email's own date, and is worded as
    approximate: a provider can change it and a sender can delete files early.
    """
    from .context import RunContext

    run = db.get_run(run_id)
    if run is None or run["status"] != "skipped":
        return []
    body = (RunContext(settings, db, run_id).load_output("analyze_body") or {})
    shares, seen = [], set()
    for link in body.get("links") or []:
        if not link.get("file_share"):
            continue
        url = _clean_url(link.get("url"))
        if not url or url in seen:
            continue
        seen.add(url)
        shares.append((url, link.get("provider") or "File share"))
    if not shares:
        return []
    lines = ["What to do:",
             "  Download the files from the link(s) below and forward them to this",
             "  mailbox as attachments. The RFQ is then processed automatically.",
             "",
             "Spec links:"]
    for url, prov in shares[:6]:
        lines.append("  - %s: %s" % (prov, url))
    days = max((LINK_EXPIRY_DAYS.get(p, 0) for _u, p in shares), default=0)
    note = _expiry_note(run["received_at"], days)
    lines += ["", note or ("  Note: these links stop working once the sender removes "
                           "the files, so it is worth collecting them promptly."), ""]
    return lines


def console_url(settings: Settings, run_id: str) -> str:
    return f"{settings.console_base_url}{settings.root_path}/console/runs/{run_id}"


def build_alert(settings: Settings, db: Database, run_id: str) -> tuple[str, str]:
    run = db.get_run(run_id)
    status = STATUS_WORDS.get(run["status"], run["status"])
    project = run["project_name"] or "(no project name)"
    shadow = run["pipeline_mode"] == "shadow"
    tag = "[RFQ shadow]" if shadow else "[RFQ]"
    failure = loads(run["failure"], None)
    if run["status"] == "failed" and failure:
        subject = f"{tag} Failed — {project}: {failure.get('title', failure.get('category'))}"
    elif run["status"] == "skipped":
        subject = f"{tag} Skipped — {project}: {run['reason_code'] or 'not an RFQ'}"
    else:
        items = f" ({run['item_count']} item{'s' if run['item_count'] != 1 else ''})" if run["item_count"] else ""
        subject = f"{tag} {status} — {project}{items}"
    lines = [
        f"Status: {status}" + (" (shadow mode: nothing was processed or uploaded)" if shadow and run['status'] != 'failed' else ""),
        f"Project: {project}" + (f"  [{run['project_source']}]" if run["project_source"] and run["project_source"] != "subject" else ""),
        f"From: {run['from_addr']}",
        f"Subject: {run['subject']}",
        f"Received: {run['received_at']}",
        "",
    ]
    # Rolled-up headline (Working Doc): fixtures, documents, and any flag counts.
    try:
        from .context import RunContext as _RC
        _ctx = _RC(settings, db, run_id)
        _com = _ctx.load_output("combine") or {}
        _ext = _ctx.load_output("extract") or {}
        _red = _ctx.load_output("redact") or {}
        _n_items = len(_com.get("items", []) or [])
        _docs = (_ext.get("docs") or {}) if isinstance(_ext, dict) else {}
        _n_docs = len(_docs)
        _n_fix = sum(int(d.get("fixture_count", 0) or 0) for d in _docs.values()) or _n_items
        _notes = loads(run["review_notes"], []) or []
        _red_flags = len([f for f in (_red.get("flags") or []) if f.get("severity") != "info"])
        if _n_fix or _n_docs or _n_items:
            _head = f"Summary: {_n_fix} fixture(s)"
            if _n_docs:
                _head += f" from {_n_docs} document(s)"
            if _n_items:
                _head += f"; {_n_items} row(s) on the factory sheet"
            _extra = []
            if _notes:
                _extra.append(f"{len(_notes)} review flag(s)")
            if _red_flags:
                _extra.append(f"{_red_flags} redaction flag(s)")
            if _extra:
                _head += " (" + ", ".join(_extra) + ")"
            lines += [_head, ""]
    except Exception:
        pass
    if run["reason"]:
        lines += ["What happened:", f"  {_tidy_urls(run['reason'])}", ""]
    lines += action_lines(settings, db, run_id)
    if failure:
        lines += [
            f"Problem ({failure.get('category')}): {failure.get('cause')}",
            "Already tried: " + ("; ".join(failure.get("tried") or []) or "nothing automatic"),
            f"Suggested action: {failure.get('suggestion')}",
            "",
        ]
    notes = loads(run["review_notes"], [])
    if notes:
        lines += ["Needs review:"] + [f"  - {n}" for n in notes] + [""]
    lines += pipeline_lines(settings, db, run_id)
    files = db.run_files(run_id)
    docs = [f for f in files if f["kind"] not in ("email", "zip") and (f["label_override"] or f["label"]) != "noise"]
    if docs:
        lines.append("Attachments:")
        for f in docs[:25]:
            lab = f["label_override"] or f["label"] or "-"
            lines.append(f"  - {f['name']}: {lab} -> {f['action'] or '-'}")
        noise = len([f for f in files if (f["label_override"] or f["label"]) == "noise"])
        if noise:
            lines.append(f"  (+{noise} signature/logo image(s) ignored)")
        lines.append("")
    if run["output_path"] and run["status"] in ("done", "done_review"):
        lines += [f"Dropbox folder: {run['output_path']}", ""]
    # Deliberately no console link: these emails must stand on their own for
    # Bloom's team, who must not depend on our console in production.
    return subject, "\n".join(lines)


def pipeline_lines(settings: Settings, db: Database, run_id: str) -> list[str]:
    """Full-mode summary: items, sheet, redaction scorecard/flags (informational), scrubs, jobs."""
    from .context import RunContext

    ctx = RunContext(settings, db, run_id)
    red = ctx.load_output("redact") or {}
    ext = ctx.load_output("extract") or {}
    com = ctx.load_output("combine") or {}
    dlv = ctx.load_output("deliver") or {}
    if not (red or ext or com):
        return []
    lines = ["Full pipeline:"]
    if com:
        sheet = com.get("sheet") or {}
        mr = com.get("model_room") or {}
        lines.append(f"  Items: {len(com.get('items', []))} row(s) on {sheet.get('name', 'the factory sheet')}"
                     f" ({sheet.get('images', 0)} image(s)); MODEL ROOM COST (Q): {'Yes' if mr.get('q_yes') else 'blank'}")
        for i in com.get("items", [])[:30]:
            q = i.get("qty")
            src = f" [{i['qty_source']}]" if i.get("qty_source") else ""
            over = f" (document said {i['qty_doc']})" if i.get("body_overrode") else ""
            lines.append(f"    - {i['code']}: {str(i.get('name') or '')[:60]} — qty {q if q is not None else '—'}{src}{over}")
        if com.get("scrubbed"):
            n = sum(len(x["names"]) for x in com["scrubbed"])
            lines.append(f"  Names scrubbed from the sheet: {n} in {len(com['scrubbed'])} cell(s) "
                         f"({', '.join(sorted({nm for x in com['scrubbed'] for nm in x['names']}))[:200]})")
        else:
            lines.append("  Names scrubbed from the sheet: none")
    if ext and not ext.get("skipped"):
        for d in (ext.get("docs") or {}).values():
            lines.append(f"  Extraction {d['name']}: {d.get('fixture_count', 0)} fixture(s), {d.get('images', 0)} image(s)"
                         + (f"; flags: {'; '.join(d['flags'][:3])}" if d.get("flags") else ""))
    if red:
        sc, fc = red.get("scorecard") or {}, red.get("flag_counts") or {}
        lines.append(f"  Redaction (informational — delivered automatically): pages {red.get('pages_out')}/{red.get('pages_in')}"
                     f", removals {red.get('boxes') or 0}, leaks {sc.get('leaks', 0)}, wrongly removed "
                     f"{sc.get('wrongly_removed', 0)}, flags " + ", ".join(f"{k} {v}" for k, v in fc.items() if v and k != "info")
                     + (f", dropped pages {len(red.get('pages_dropped'))}" if red.get("pages_dropped") else "")
                     + (", OVER SIZE CAP" if red.get("over_cap") else ""))
        for f in [f for f in red.get("flags") or [] if f.get("severity") != "info"][:6]:
            lines.append(f"    - [{f.get('severity')}] {f.get('where')}: {str(f.get('detail'))[:160]}")
        for d in red.get("downgraded") or []:
            lines.append(f"    - {d}")
    if dlv.get("files"):
        lines.append(f"  Delivered files: {dlv['files']}")
    return lines + [""]


def send_smtp(settings: Settings, to_addr: str, subject: str, body: str, html_body: str | None = None, cc_addr: str = "") -> None:
    msg = EmailMessage()
    msg["From"] = settings.smtp_from or settings.smtp_user
    msg["To"] = to_addr
    if cc_addr:
        msg["Cc"] = cc_addr
    msg["Subject"] = subject
    msg["Auto-Submitted"] = "auto-generated"   # RFC 3834; also how intake recognises it if it comes back
    msg["X-RFQ-Console"] = "alert"
    msg.set_content(body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30) as smtp:
        if settings.smtp_starttls:
            smtp.starttls()
        if settings.smtp_user:
            smtp.login(settings.smtp_user, settings.smtp_password)
        smtp.send_message(msg)


def enqueue_alert(settings: Settings, db: Database, run_id: str) -> int:
    run = db.get_run(run_id)
    if run is not None and "shadow" in run.keys() and run["shadow"]:
        # A comparison run never emails anyone.
        return 0
    subject, body = build_alert(settings, db, run_id)
    html_body = body_html(subject, body, console_url(settings, run_id), STATUS_WORDS.get(run["status"], run["status"]))
    to = recipients(settings)
    cc = cc_recipients(settings)
    nid = db.execute(
        "INSERT INTO notifications (run_id, created_at, to_addr, cc_addr, subject, body, status, html) "
        "VALUES (?,?,?,?,?,?, 'pending', ?)",
        (run_id, time.time(), to, cc, subject, body, html_body),
    )
    if settings.smtp_enabled:
        try:
            send_smtp(settings, to, subject, body, html_body, cc_addr=cc)
            db.update("notifications", nid, status="sent", channel="smtp", sent_at=time.time())
        except Exception as exc:  # leave it pending so n8n can still deliver it
            db.update("notifications", nid, error=f"SMTP failed: {exc}"[:500])
    db.add_event(run_id, f"Alert queued to {to}" + (f" cc {cc}" if cc else "") + f": {subject}", stage="notify")
    return nid


def pending(db: Database, limit: int = 50, settings: Settings | None = None) -> list[dict]:
    """Pending alerts, each counted as handed out. An alert handed out NOTIFY_MAX_HANDOUTS times with
    no answer at all (n8n never acks nor reports a failure) is marked failed instead of looping forever."""
    rows = db.all("SELECT * FROM notifications WHERE status = 'pending' ORDER BY created_at LIMIT ?", (limit,))
    out = []
    cap = settings.notify_max_handouts if settings else 0
    for r in rows:
        handouts = (r["handouts"] or 0) + 1
        if cap and handouts > cap:
            err = r["error"] or f"handed to n8n {cap} times without a confirmation"
            db.update("notifications", r["id"], status="failed", error=err[:500])
            db.add_event(r["run_id"], f"Alert given up: {err}", stage="notify", level="error")
            continue
        db.update("notifications", r["id"], handouts=handouts)
        out.append(dict(r))
    return out


def to_json(settings: Settings, row: dict) -> dict:
    return {"id": row["id"], "run_id": row["run_id"], "to": row["to_addr"],
            "cc": (row["cc_addr"] if "cc_addr" in row.keys() else None) or None, "subject": row["subject"],
            "body": row["body"], "html": row.get("html") or None, "console_url": console_url(settings, row["run_id"])}


def body_html(subject: str, body: str, url: str, status: str) -> str:
    """A simple, readable HTML rendering of the plain-text alert (same content)."""
    colour = {"Done": "#1d7a3e", "Skipped": "#4a4f78", "Failed": "#b42318"}.get(status.split(" ")[0], "#8a5a00")
    out = [f'<div style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;font-size:14px;color:#1c2330;'
           f'line-height:1.45;max-width:760px">',
           f'<div style="border-left:4px solid {colour};padding:4px 0 4px 12px;margin-bottom:12px">'
           f'<div style="font-size:16px;font-weight:600">{html.escape(subject)}</div></div>']
    in_list = False
    for line in body.splitlines():
        stripped = line.strip()
        if line.startswith("Console: "):
            continue
        is_item = stripped.startswith("- ")
        if in_list and not is_item:
            out.append("</ul>")
            in_list = False
        if not stripped:
            out.append('<div style="height:6px"></div>')
        elif is_item:
            if not in_list:
                out.append('<ul style="margin:2px 0 6px;padding-left:20px">')
                in_list = True
            out.append(f"<li>{html.escape(stripped[2:])}</li>")
        elif not line.startswith(" ") and stripped.endswith(":"):
            out.append(f'<div style="font-weight:600;margin-top:8px">{html.escape(stripped)}</div>')
        elif not line.startswith(" ") and ": " in stripped:
            k, v = stripped.split(": ", 1)
            out.append(f'<div><span style="color:#5d6878">{html.escape(k)}:</span> {html.escape(v)}</div>')
        else:
            out.append(f'<div style="padding-left:{12 if line.startswith(" ") else 0}px">{html.escape(stripped)}</div>')
    if in_list:
        out.append("</ul>")
    out.append("</div>")      # no console button, for the same reason
    return "\n".join(out)

