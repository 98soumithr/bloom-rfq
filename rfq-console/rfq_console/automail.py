"""Recognise machine-generated mail at ingest.

* own_alert  — one of OUR alert emails coming back through intake (the testing inbox is also
               ALERT_EMAIL). Header `X-RFQ-Console` (n8n Alerts/Intake send `alert` / `intake-alert`),
               or `Auto-Submitted` other than "no" from the alert sender. Recorded as "ignored":
               no pipeline, no alert — otherwise every alert would create a run and another alert.
* bounce     — mailer-daemon / postmaster, or a multipart/report delivery-status message.
* auto_reply — `Auto-Submitted` other than "no", `Precedence: bulk|auto_reply|junk`, `X-Autoreply`,
               `X-Autorespond`. Bounces and auto-replies are still analysed and listed, but never alerted.
"""
from __future__ import annotations

from email.message import Message
from email.utils import parseaddr

LABELS = {"own_alert": "our own alert email", "auto_reply": "an automatic reply", "bounce": "a bounce / delivery report"}


def _h(headers: Message, name: str) -> str:
    try:
        return str(headers.get(name, "") or "").strip()
    except Exception:  # malformed header
        return ""


def classify(headers: Message, alert_from: str) -> str | None:
    if headers.get("X-RFQ-Console") is not None:
        return "own_alert"
    auto = _h(headers, "Auto-Submitted").lower()
    sender = parseaddr(_h(headers, "From"))[1].lower()
    is_auto = bool(auto) and auto != "no"
    if is_auto and alert_from and sender == alert_from.lower():
        return "own_alert"
    local = sender.split("@", 1)[0]
    ctype = _h(headers, "Content-Type").lower()
    if local in ("mailer-daemon", "postmaster") or "mailer-daemon" in sender or \
            ("multipart/report" in ctype and "delivery-status" in ctype):
        return "bounce"
    if is_auto or _h(headers, "Precedence").lower() in ("bulk", "auto_reply", "junk") \
            or headers.get("X-Autoreply") is not None or headers.get("X-Autorespond") is not None:
        return "auto_reply"
    return None
