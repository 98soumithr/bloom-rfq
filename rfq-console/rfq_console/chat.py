"""Reviewer chatbot for the console dashboard.

A non-technical reviewer types a plain question ("why did Joe's Seafood fail?",
"rerun it") and gets a SHORT plain-English answer. It can look up any run and,
when asked, rerun one. No code is ever changed here (that is assist.py's job);
this only reads run state and triggers reruns through the normal worker path.
"""
from __future__ import annotations

import re
import threading
import time

from .pipeline import llm
from .failures import CATEGORIES, DEFAULT_SUGGESTION

# Per-review-token chat history, in memory. Small and ephemeral by design.
_HISTORY: dict[str, list[dict]] = {}
# A rerun the reviewer has been OFFERED but not yet confirmed. One per token.
# Nothing reruns until confirm() is called (the "Yes, rerun" button).
_PENDING: dict[str, dict] = {}
_LOCK = threading.Lock()
_MAX_TURNS = 12

SYSTEM = """You are the help assistant inside the Bloom RFQ console, talking to a non-technical reviewer (not an engineer).

Rules for your reply:
- Be SHORT. 1-3 sentences, plain English. No jargon, no stack traces, no code, no file paths.
- Say what happened and what they can do about it. If a rerun would likely fix it, say so and offer to rerun.
- If they ask you to rerun a run, confirm which run in one line and set the action.
- If you are not sure which run they mean, ask one short question.
- Never invent a run. Only talk about runs in the data you are given.

You are given RUN DATA (the runs that match what they asked, with status and any failure). Use only that.

Reply ONLY as JSON:
{"reply": "<your short message to the reviewer>",
 "action": {"kind": "rerun"|"none", "run_id": "<id or empty>", "mode": "start"|"failed"}}
Use action.kind "rerun" ONLY when they clearly asked to rerun / retry / run it again / try again. Otherwise "none".
When rerunning, default mode to "failed" (resume from where it broke) unless they say start over / from scratch (then "start")."""


def _run_brief(db, run_id: str) -> dict | None:
    r = db.get_run(run_id)
    if r is None:
        return None
    status = r["status"]
    fail = r["failure"] if "failure" in r.keys() else None
    reason = (r["reason"] or "") if "reason" in r.keys() else ""
    code = (r["reason_code"] or "") if "reason_code" in r.keys() else ""
    plain = CATEGORIES.get(code, "") if code else ""
    fix = DEFAULT_SUGGESTION.get(code, "") if code else ""
    return {
        "run_id": r["id"],
        "project": r["project_name"] or r["subject"] or "(unnamed)",
        "subject": r["subject"] or "",
        "status": status,
        "failed": status == "failed",
        "what_went_wrong_plain": plain,
        "suggested_fix_plain": fix,
        "detail": reason[:300],
        "can_rerun": status in ("failed", "done", "done_review"),
    }


def _find_runs(db, text: str) -> list[dict]:
    """Runs that plausibly match the reviewer's words, newest first, plus the latest failed one."""
    rows = db.all("SELECT id, project_name, subject, status FROM runs ORDER BY id DESC LIMIT 60")
    words = [w for w in re.findall(r"[A-Za-z0-9']{3,}", text.lower())
             if w not in {"the", "run", "rerun", "retry", "again", "why", "did", "fail", "failed",
                          "what", "happened", "with", "and", "for", "can", "you", "please", "it"}]
    out, seen = [], set()
    # name/subject match
    for r in rows:
        hay = f"{r['project_name'] or ''} {r['subject'] or ''}".lower()
        if words and any(w in hay for w in words):
            b = _run_brief(db, r["id"])
            if b and b["run_id"] not in seen:
                out.append(b); seen.add(b["run_id"])
    # always include the most recent failed run as context
    for r in rows:
        if r["status"] == "failed" and r["id"] not in seen:
            b = _run_brief(db, r["id"])
            if b:
                out.append(b); seen.add(b["run_id"]); break
    return out[:6]


def history(rtok: str) -> list[dict]:
    with _LOCK:
        return list(_HISTORY.get(rtok, []))


def _append(rtok: str, role: str, text: str) -> None:
    with _LOCK:
        h = _HISTORY.setdefault(rtok, [])
        h.append({"role": role, "text": text, "t": time.time()})
        del h[:-_MAX_TURNS]


def clear(rtok: str) -> None:
    with _LOCK:
        _HISTORY.pop(rtok, None)
        _PENDING.pop(rtok, None)


def ask(settings, db, rtok: str, message: str) -> dict:
    """Handle one reviewer message. Returns {"reply", "did_rerun", "rerun_run"}."""
    message = (message or "").strip()[:500]
    if not message:
        return {"reply": "Ask me anything about a run — or say 'rerun Joe's Seafood'.", "did_rerun": False}
    _append(rtok, "user", message)

    matches = _find_runs(db, message)
    convo = history(rtok)[-6:]
    import json as _json
    payload = {
        "conversation_so_far": [{"who": m["role"], "said": m["text"]} for m in convo],
        "runs_that_match": matches,
    }
    prompt = ("REVIEWER JUST SAID:\n" + message + "\n\nRUN DATA:\n"
              + _json.dumps(payload, indent=1)[:6000])
    try:
        data = llm.ask_json(settings, SYSTEM, prompt, max_tokens=500)
    except Exception:
        reply = "Sorry — I couldn't reach the assistant just now. Try again in a moment."
        _append(rtok, "assistant", reply)
        return {"reply": reply, "did_rerun": False}

    reply = str(data.get("reply") or "").strip() or "Okay."
    action = data.get("action") or {}
    did_rerun = False
    rerun_run = None

    pending = None
    if isinstance(action, dict) and action.get("kind") == "rerun":
        rid = str(action.get("run_id") or "").strip()
        valid = {m["run_id"] for m in matches}
        if rid in valid:
            # TWO-STEP: do NOT rerun yet. Offer it, and wait for the reviewer to
            # press the "Yes, rerun" button (which calls confirm()).
            mode = action.get("mode") or "failed"
            nm = next((m["project"] for m in matches if m["run_id"] == rid), rid)
            where = "from the beginning" if mode == "start" else "from where it stopped"
            pending = {"run_id": rid, "mode": mode, "name": nm, "where": where}
            with _LOCK:
                _PENDING[rtok] = pending
            reply = (str(data.get("reply") or "").strip()
                     or f"I'll rerun {nm} {where}.") + "  Press \u201cYes, rerun\u201d below to start it."
        else:
            # not sure which run -- clear any stale pending, keep the model's question
            with _LOCK:
                _PENDING.pop(rtok, None)
    else:
        with _LOCK:
            _PENDING.pop(rtok, None)

    _append(rtok, "assistant", reply)
    return {"reply": reply, "did_rerun": False, "rerun_run": None, "pending": pending}


def pending(rtok: str) -> dict | None:
    """The rerun awaiting the reviewer's confirmation, if any."""
    with _LOCK:
        p = _PENDING.get(rtok)
        return dict(p) if p else None


def cancel(rtok: str) -> None:
    with _LOCK:
        p = _PENDING.pop(rtok, None)
    if p:
        _append(rtok, "assistant", f"Okay, I won\u2019t rerun {p['name']}.")


def confirm(settings, db, rtok: str) -> dict:
    """Actually run the pending rerun, now that the reviewer pressed the button."""
    with _LOCK:
        p = _PENDING.pop(rtok, None)
    if not p:
        return {"did_rerun": False, "reply": "There's nothing waiting to rerun."}
    rid, mode, nm = p["run_id"], p["mode"], p["name"]
    try:
        from .worker import rerun_from_failed, rerun_from_start
        if mode == "start":
            rerun_from_start(settings, db, rid)
            stage = "the beginning"
        else:
            stage = rerun_from_failed(settings, db, rid) or "where it stopped"
        reply = f"Reran {nm} from {stage}. It's processing now \u2014 check back in a few minutes."
        _append(rtok, "assistant", reply)
        return {"did_rerun": True, "rerun_run": rid, "reply": reply}
    except Exception as exc:
        reply = f"I tried to rerun {nm} but hit a snag: {str(exc)[:120]}. A developer may need to look."
        _append(rtok, "assistant", reply)
        return {"did_rerun": False, "reply": reply}
