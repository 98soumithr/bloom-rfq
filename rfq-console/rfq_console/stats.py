"""Dashboard and activity numbers, computed from the runs table.

Days are bucketed in the VIEWER's timezone: the browser stores its UTC offset in the `rfq_tzo` cookie
(app.js), so "today" and "Monday" mean the same thing on the page as on the viewer's clock.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from .failures import CATEGORIES
from .pipeline.context import STAGE_TITLES

ACTIVE = ("queued", "running", "waiting_disk", "waiting_service", "awaiting_delivery")
# Outcome of an email, in the order the charts stack them (bottom -> top) and the legend lists them.
OUTCOMES = ("delivered", "review", "skipped", "failed", "active")
OUTCOME_TITLES = {"delivered": "Delivered", "review": "Delivered, needs review", "skipped": "Skipped",
                  "failed": "Failed", "active": "In progress"}
SKIP_TITLES = {
    "nothing_rfq": "Not an RFQ (newsletter, reply, no specs)",
    "link_only": "Specs only behind a link",
    "form_and_link": "Procurement form + link only",
    "procurement_form_only": "Procurement form only",
    "ffe_package": "Mixed FF&E package",
    "schedules_only": "Fixture schedules only",
    "support_docs_only": "Support documents only",
    "photos_only": "Photos only, no fixture details",
}
PROCESS_TITLES = {"specs": "Spec documents", "specs_and_body": "Spec documents + email text",
                  "body_only": "Fixture details in the email text"}


def outcome(status: str) -> str | None:
    if status == "done":
        return "delivered"
    if status == "done_review":
        return "review"
    if status == "skipped":
        return "skipped"
    if status == "failed":
        return "failed"
    if status in ACTIVE:
        return "active"
    return None  # ignored (our own alerts)


def viewer_tz(cookie: str | None) -> timezone:
    """`rfq_tzo` = JavaScript getTimezoneOffset() in minutes (IST = -330)."""
    try:
        minutes = -int(cookie or 0)
    except ValueError:
        minutes = 0
    minutes = max(-14 * 60, min(14 * 60, minutes))
    return timezone(timedelta(minutes=minutes))


def tz_label(tz: timezone) -> str:
    off = tz.utcoffset(None) or timedelta(0)
    mins = int(off.total_seconds() // 60)
    if mins == 0:
        return "UTC"
    sign = "+" if mins > 0 else "-"
    return f"UTC{sign}{abs(mins) // 60:d}:{abs(mins) % 60:02d}"


def received_dt(run) -> datetime | None:
    raw = run["received_at"]
    if not raw:
        return datetime.fromtimestamp(run["queued_at"], timezone.utc) if run["queued_at"] else None
    try:
        dt = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def local_day(run, tz: timezone) -> date | None:
    dt = received_dt(run)
    return dt.astimezone(tz).date() if dt else None


@dataclass
class Summary:
    total: int = 0
    by_outcome: Counter = field(default_factory=Counter)
    items: int = 0
    avg_process_s: float | None = None
    skip_reasons: list = field(default_factory=list)     # [(title, n)]
    process_kinds: list = field(default_factory=list)    # [(title, n)]
    failures: list = field(default_factory=list)         # [(title, n)]

    @property
    def processed(self) -> int:
        return self.by_outcome["delivered"] + self.by_outcome["review"]

    @property
    def success_rate(self) -> int | None:
        done = self.processed + self.by_outcome["failed"]
        return round(100 * self.processed / done) if done else None


def summarize(runs: list) -> Summary:
    s = Summary()
    durations = []
    skips, kinds, fails = Counter(), Counter(), Counter()
    for r in runs:
        o = outcome(r["status"])
        if o is None:
            continue
        s.total += 1
        s.by_outcome[o] += 1
        if o in ("delivered", "review"):
            s.items += r["item_count"] or 0
            if r["started_at"] and r["finished_at"]:
                durations.append(r["finished_at"] - r["started_at"])
            kinds[PROCESS_TITLES.get(r["reason_code"] or "", r["reason_code"] or "Other")] += 1
        elif o == "skipped":
            skips[SKIP_TITLES.get(r["reason_code"] or "", (r["reason_code"] or "Other").replace("_", " "))] += 1
        elif o == "failed":
            fails[failure_title(r)] += 1
    s.avg_process_s = sum(durations) / len(durations) if durations else None
    s.skip_reasons = skips.most_common()
    s.process_kinds = kinds.most_common()
    s.failures = fails.most_common()
    return s


def failure_title(run) -> str:
    try:
        f = json.loads(run["failure"] or "{}")
    except ValueError:
        f = {}
    cat = f.get("category")
    if cat in CATEGORIES:
        return CATEGORIES[cat]
    stage = run["failed_stage"]
    return f"Failed at {STAGE_TITLES.get(stage, stage)}" if stage else "Failed"


def daily(runs: list, tz: timezone, start: date, days: int) -> list[dict]:
    """One entry per day from `start`: {date, total, <outcome>: n}."""
    buckets = {start + timedelta(days=i): Counter() for i in range(days)}
    for r in runs:
        o = outcome(r["status"])
        d = local_day(r, tz)
        if o and d in buckets:
            buckets[d][o] += 1
    return [{"date": d, "total": sum(c.values()), **{o: c[o] for o in OUTCOMES}} for d, c in buckets.items()]


def week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())  # Monday


def in_range(runs: list, tz: timezone, first: date, last: date) -> list:
    return [r for r in runs if (d := local_day(r, tz)) and first <= d <= last]
