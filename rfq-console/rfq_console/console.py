"""Tracking console (server-rendered, htmx for auto-refresh)."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from datetime import date, timedelta

from . import assist, auth, charts, issues, stats
from .db import loads
from .failures import CATEGORIES
from .pipeline.classify import LABEL_TITLES, LABELS
from .pipeline.context import STAGE_TITLES, STAGES, RunContext
from .worker import ActionError, change_label, mark_resolved, rerun_from_failed, rerun_from_start, rerun_safe_mode

TEMPLATES_DIR = Path(__file__).parent / "templates"

STATUS_FILTERS = {
    "": ("All", None),
    "active": ("In progress", ("queued", "running", "waiting_disk", "waiting_service", "awaiting_delivery")),
    "done": ("Done", ("done",)),
    "done_review": ("Needs a look", ("done_review",)),
    "skipped": ("Not an RFQ", ("skipped",)),
    "failed": ("Stopped", ("failed",)),
    "waiting": ("Paused", ("waiting_disk", "waiting_service")),
    "ignored": ("Our own alerts", ("ignored",)),
}

# The thirteen stages, named for what a maintainer would say is happening.
# STAGE_TITLES stays as it is: the engineering view still wants "analyze_body".
STAGE_PLAIN = {
    "receive": "taking the email in",
    "unpack": "opening the attachments",
    "preflight": "checking the files",
    "classify": "working out what each file is",
    "analyze_body": "reading the email itself",
    "decide": "deciding what to quote",
    "redact": "removing the client and designer names",
    "extract": "pulling out the line items",
    "combine": "building the item folders",
    "deliver": "uploading to Dropbox",
    "verify": "checking what was delivered",
    "cleanup": "tidying up",
    "notify": "sending the alert",
}


# ---------------------------------------------------------------- formatting helpers
def fmt_time(value) -> str:
    if value in (None, ""):
        return "—"
    if isinstance(value, (int, float)):
        dt = datetime.fromtimestamp(value, timezone.utc)
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except ValueError:
            return str(value)
    return dt.astimezone(timezone.utc).strftime("%b %d, %H:%M UTC")


def iso(value) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec="seconds")
    return str(value)


def fmt_duration(seconds) -> str:
    if seconds is None:
        return "—"
    seconds = max(0, float(seconds))
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{int(seconds // 60)} min {int(seconds % 60)} s"
    return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60)} min"


def fmt_bytes(n) -> str:
    if n is None:
        return "—"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit in ("B", "KB") else f"{n:,.1f} {unit}"
        n /= 1024
    return str(n)


def status_badge(run, deliveries: tuple[int, int] | None = None) -> dict:
    """How far along, in plain words.

    Returns text (what to call it), pct (0-100), bar (whether a bar makes
    sense at all) and detail (what is happening right now). A run that never
    started has no percentage worth drawing, which is why "Not an RFQ" and
    our own alerts carry bar=False rather than a 0% bar that reads as stuck.
    """
    st = run["status"]
    total = len(STAGES) or 1
    idx = run["stage_index"] or 0
    pct = max(0, min(100, round(idx * 100 / total)))
    stage = run["stage"] or ""
    plain = STAGE_PLAIN.get(stage) or (STAGE_TITLES.get(stage, stage) or "").lower()

    if st == "running":
        # 0% on a run that is visibly moving reads as stuck, so floor it at 1.
        return {"text": "Running", "cls": "running", "pct": max(pct, 1), "bar": True,
                "detail": plain}
    if st == "queued":
        return {"text": "Pending", "cls": "queued", "pct": 0, "bar": True,
                "detail": "waiting its turn"}
    if st in ("waiting_disk", "waiting_service"):
        why = ("paused for disk space" if st == "waiting_disk"
               else "paused until a service comes back")
        return {"text": "Paused", "cls": "waiting", "pct": pct, "bar": True, "detail": why}
    if st == "awaiting_delivery":
        detail = (f"{deliveries[0]} of {deliveries[1]} files uploaded" if deliveries
                  else "uploading to Dropbox")
        return {"text": "Uploading", "cls": "running", "pct": max(pct, 80), "bar": True,
                "detail": detail}
    if st == "done":
        return {"text": "Done", "cls": "done", "pct": 100, "bar": True, "detail": ""}
    if st == "done_review":
        return {"text": "Done - needs a look", "cls": "review", "pct": 100, "bar": True,
                "detail": "delivered, but something is worth checking"}
    if st == "failed":
        if run["resolved"]:
            return {"text": "Stopped - sorted out", "cls": "resolved", "pct": pct, "bar": True,
                    "detail": plain}
        return {"text": f"Stopped at {pct}%", "cls": "failed", "pct": pct, "bar": True,
                "detail": (f"while {plain}" if plain else "")}
    if st == "skipped":
        return {"text": "Not an RFQ", "cls": "skipped", "pct": 0, "bar": False,
                "detail": "nothing to process"}
    if st == "ignored":
        return {"text": "Ignored", "cls": "skipped", "pct": 0, "bar": False,
                "detail": "one of our own alerts"}
    return {"text": st, "cls": "queued", "pct": pct, "bar": False, "detail": ""}


def display_name(addr: str | None) -> str:
    if not addr:
        return "—"
    from email.utils import parseaddr

    name, email = parseaddr(addr)
    return name or email or addr


def run_duration(run) -> float | None:
    if not run["started_at"]:
        return None
    end = run["finished_at"] or time.time()
    return end - run["started_at"]


def build_templates() -> Jinja2Templates:
    t = Jinja2Templates(directory=str(TEMPLATES_DIR))
    t.env.filters.update(fmt_time=fmt_time, fmt_duration=fmt_duration, fmt_bytes=fmt_bytes, iso=iso,
                         display_name=display_name, loads=lambda s, d=None: loads(s, d),
                         label_title=lambda l: LABEL_TITLES.get(l, l or "—"), urlquote=lambda s: quote(str(s)))
    t.env.globals.update(STAGES=STAGES, STAGE_TITLES=STAGE_TITLES, LABELS=LABELS, LABEL_TITLES=LABEL_TITLES,
                         CATEGORIES=CATEGORIES)
    return t


# ---------------------------------------------------------------- router
def build_router(app_state) -> APIRouter:
    settings = app_state.settings
    db = app_state.db
    sessions: auth.Sessions = app_state.sessions
    limiter = auth.LoginLimiter(settings, db)
    templates = build_templates()
    root = settings.root_path
    router = APIRouter(prefix=root)

    def session_of(request: Request) -> dict | None:
        return sessions.load(request.cookies.get(auth.COOKIE))

    def current_user(request: Request) -> tuple[auth.User | None, dict | None]:
        sess = session_of(request)
        user = auth.get_user(db, sess.get("uid")) if sess else None
        # OPEN_ACCESS (temporary, client meeting): no login required. Any visitor
        # is treated as admin. Revert by restoring /data/pre_openaccess_console.py.
        if user is None:
            user = auth.User(id=0, email="open-access@local", role="admin")
            sess = sess or {"csrf": ""}
        return user, sess

    def need_login(request: Request) -> Response:
        if request.headers.get("hx-request"):
            return Response(status_code=401, headers={"HX-Redirect": f"{root}/console/login"})
        nxt = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(f"{root}/console/login?next={quote(nxt)}", status_code=303)

    def live_issue_count() -> int:
        """For the sidebar badge. Never worth a 500."""
        try:
            return issues.counts(db).get("live", 0)
        except Exception:  # noqa: BLE001
            return 0

    def render(request: Request, name: str, ctx: dict, *, user=None, sess=None, status_code: int = 200) -> HTMLResponse:
        base = {"request": request, "root": root, "user": user, "csrf": (sess or {}).get("csrf", ""),
                "issue_live": live_issue_count(), "COMPONENTS": issues.COMPONENTS,
                "SEVERITIES": issues.SEVERITIES, "STATUSES": issues.STATUSES,
                "health": app_state.health.snapshot(), "mode": settings.pipeline_mode,
                "retention_days": settings.retention_days,
                "now": time.time()}
        base.update(ctx)
        return templates.TemplateResponse(request, name, base, status_code=status_code)

    def check_admin_post(request: Request, csrf_token: str) -> tuple[auth.User | None, Response | None]:
        user, sess = current_user(request)
        if not user:
            return None, need_login(request)
        if not auth.csrf_ok(sess, csrf_token):
            return None, HTMLResponse("CSRF check failed. Reload the page and try again.", status_code=403)
        if not user.is_admin:
            return None, HTMLResponse("Only admins can do this.", status_code=403)
        return user, None

    # ------------------------------------------------------------ login
    @router.get("/", include_in_schema=False)
    def home():
        return RedirectResponse(f"{root}/console", status_code=303)

    @router.get("/console/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = ""):
        user, sess = current_user(request)
        if user:
            return RedirectResponse(f"{root}/console", status_code=303)
        sess = sess if sess and sess.get("csrf") else sessions.new()
        resp = render(request, "login.html", {"next": next, "error": None, "email": ""}, sess=sess)
        resp.set_cookie(value=sessions.dump(sess), **sessions.cookie_kwargs())
        return resp

    @router.post("/console/login", response_class=HTMLResponse)
    def login_submit(request: Request, email: str = Form(...), password: str = Form(...),
                     csrf_token: str = Form(""), next: str = Form("")):
        sess = session_of(request)
        ip = request.client.host if request.client else "?"
        if not auth.csrf_ok(sess, csrf_token):
            sess = sessions.new()
            resp = render(request, "login.html", {"next": next, "email": email,
                                                  "error": "Your session expired. Please try again."},
                          sess=sess, status_code=403)
            resp.set_cookie(value=sessions.dump(sess), **sessions.cookie_kwargs())
            return resp
        wait = limiter.blocked_for(ip, email)
        if wait:
            return render(request, "login.html", {
                "next": next, "email": email,
                "error": f"Too many failed attempts. Try again in {max(1, wait // 60)} minute(s)."},
                sess=sess, status_code=429)
        user = auth.authenticate(db, email, password)
        if not user:
            limiter.fail(ip, email)
            return render(request, "login.html", {"next": next, "email": email,
                                                  "error": "Wrong email or password."}, sess=sess, status_code=401)
        limiter.success(ip, email)
        new_sess = sessions.new(user.id)  # rotate the session + CSRF token on login
        target = next if next.startswith(f"{root}/console") else f"{root}/console"
        resp = RedirectResponse(target, status_code=303)
        resp.set_cookie(value=sessions.dump(new_sess), **sessions.cookie_kwargs())
        return resp

    @router.post("/console/logout")
    def logout(request: Request, csrf_token: str = Form("")):
        sess = session_of(request)
        if not auth.csrf_ok(sess, csrf_token):
            return HTMLResponse("CSRF check failed.", status_code=403)
        resp = RedirectResponse(f"{root}/console/login", status_code=303)
        resp.delete_cookie(auth.COOKIE, path=root or "/")
        return resp

    # ------------------------------------------------------------ runs list
    def query_runs(status: str, q: str, limit: int = 100, offset: int = 0):
        where, params = [], []
        _, statuses = STATUS_FILTERS.get(status, ("", None))
        if statuses:
            where.append(f"status IN ({','.join('?' * len(statuses))})")
            params += list(statuses)
        else:  # our own alert emails that came back through intake are only shown under their filter
            where.append("status != 'ignored'")
        if q:
            where.append("(project_name LIKE ? OR from_addr LIKE ? OR subject LIKE ? OR id LIKE ?)")
            params += [f"%{q}%"] * 4
        sql = "SELECT * FROM runs" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY received_at DESC, queued_at DESC LIMIT ? OFFSET ?"
        rows = db.all(sql, (*params, limit + 1, offset))
        return rows[:limit], len(rows) > limit

    def delivery_counts(run_ids: list[str]) -> dict[str, tuple[int, int]]:
        if not run_ids:
            return {}
        rows = db.all(f"""SELECT run_id, SUM(status='delivered') AS ok, COUNT(*) AS n FROM deliveries
                          WHERE run_id IN ({','.join('?' * len(run_ids))}) GROUP BY run_id""", tuple(run_ids))
        return {r["run_id"]: (r["ok"] or 0, r["n"]) for r in rows}

    def runs_context(status: str, q: str, offset: int) -> dict:
        rows, more = query_runs(status, q, offset=offset)
        dcount = delivery_counts([r["id"] for r in rows])
        runs = [{"row": r, "badge": status_badge(r, dcount.get(r["id"])), "duration": run_duration(r)} for r in rows]
        counts = {r["status"]: r["n"] for r in db.all("SELECT status, COUNT(*) AS n FROM runs GROUP BY status")}
        params = urlencode({k: v for k, v in (("status", status), ("q", q)) if v})
        return {"runs": runs, "more": more, "status": status, "q": q, "offset": offset, "filters": STATUS_FILTERS,
                "counts": counts, "params": params,
                "total": sum(n for st, n in counts.items() if st != "ignored")}

    # ------------------------------------------------------------ dashboard / activity
    RUN_COLS = ("id, status, received_at, queued_at, started_at, finished_at, reason_code, reason, item_count, failure, "
                "failed_stage, project_name, project_source, from_addr, subject, stage, stage_index, resolved, "
                "output_path, pipeline_mode, decision")

    def all_runs() -> list:
        return db.all(f"SELECT {RUN_COLS} FROM runs WHERE status != 'ignored' ORDER BY received_at DESC, queued_at DESC")

    def tz_of(request: Request):
        return stats.viewer_tz(request.cookies.get("rfq_tzo"))

    def listed(rows) -> list[dict]:
        dcount = delivery_counts([r["id"] for r in rows])
        return [{"row": r, "badge": status_badge(r, dcount.get(r["id"])), "duration": run_duration(r),
                 "outcome": stats.outcome(r["status"])} for r in rows]

    def live_context() -> dict:
        rows = db.all(f"SELECT {RUN_COLS} FROM runs WHERE status IN ({','.join('?' * len(stats.ACTIVE))}) "
                      "ORDER BY queued_at", stats.ACTIVE)
        live = listed(rows)
        for it in live:
            idx = it["row"]["stage_index"] or 0
            it["pct"] = int(100 * idx / len(STAGES)) if it["row"]["status"] == "running" else (
                95 if it["row"]["status"] == "awaiting_delivery" else 0)
        return {"live": live}

    RANGES = {"today": ("Today", 1), "7d": ("Last 7 days", 7), "30d": ("Last 30 days", 30), "all": ("All time", None)}

    @router.get("/console", response_class=HTMLResponse)
    def dashboard(request: Request, range: str = "7d", status: str = "", q: str = "", offset: int = 0):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        if status or q or offset:  # old bookmarks of the runs list
            params = urlencode({k: v for k, v in (("status", status), ("q", q), ("offset", offset)) if v})
            return RedirectResponse(f"{root}/console/runs?{params}", status_code=303)
        rng = range if range in RANGES else "7d"
        tz = tz_of(request)
        today = datetime.now(tz).date()
        runs = all_runs()
        span = RANGES[rng][1]
        if span:
            first = today - timedelta(days=span - 1)
            cur = stats.in_range(runs, tz, first, today)
            prev = stats.in_range(runs, tz, first - timedelta(days=span), first - timedelta(days=1))
        else:
            cur, prev = [r for r in runs if stats.outcome(r["status"])], None
        summary = stats.summarize(cur)
        prev_summary = stats.summarize(prev) if prev is not None else None
        chart_days = 14 if (span or 30) <= 7 else 30
        series = stats.daily(runs, tz, today - timedelta(days=chart_days - 1), chart_days)
        delivered_files = db.one("SELECT COUNT(*) AS n FROM deliveries WHERE status = 'delivered'")["n"]
        ctx = {"active_nav": "dashboard", "range": rng, "ranges": RANGES, "summary": summary, "prev": prev_summary,
               "chart": charts.daily_columns(series, href=lambda d: f"{root}/console/activity?view=day&date={d.isoformat()}"),
               "legend": charts.legend(), "series": series, "chart_days": chart_days, "tz_label": stats.tz_label(tz),
               "recent": listed(runs[:8]), "delivered_files": delivered_files, "today": today,
               "outcome_titles": stats.OUTCOME_TITLES, **live_context()}
        return render(request, "dashboard.html", ctx, user=user, sess=sess)

    @router.get("/console/live", response_class=HTMLResponse)
    def live_partial(request: Request):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        return render(request, "_live_now.html", live_context(), user=user, sess=sess)

    @router.get("/console/activity", response_class=HTMLResponse)
    def activity(request: Request, view: str = "day"):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        view = view if view in ("day", "week") else "day"
        tz = tz_of(request)
        today = datetime.now(tz).date()
        raw = request.query_params.get("date", "")
        try:
            day = date.fromisoformat(raw) if raw else today
        except ValueError:
            day = today
        runs = all_runs()
        if view == "week":
            first = stats.week_start(day)
            last = first + timedelta(days=6)
            prev_d, next_d = first - timedelta(days=7), first + timedelta(days=7)
        else:
            first = last = day
            prev_d, next_d = day - timedelta(days=1), day + timedelta(days=1)
        period = stats.in_range(runs, tz, first, last)
        week_series = stats.daily(runs, tz, stats.week_start(day), 7)
        groups = []
        for d in (week_series if view == "week" else [x for x in week_series if x["date"] == day]):
            rows = [r for r in period if stats.local_day(r, tz) == d["date"]]
            groups.append({"day": d, "runs": listed(rows), "mini": charts.mini_stack(d)})
        if view == "week":
            groups = [g for g in groups if g["runs"]]
        ctx = {"active_nav": "activity", "view": view, "day": day, "first": first, "last": last, "today": today,
               "prev_d": prev_d, "next_d": next_d, "summary": stats.summarize(period), "groups": groups,
               "week": [{"d": d, "mini": charts.mini_stack(d)} for d in week_series], "tz_label": stats.tz_label(tz),
               "outcome_titles": stats.OUTCOME_TITLES, "legend": charts.legend()}
        return render(request, "activity.html", ctx, user=user, sess=sess)

    @router.get("/console/runs", response_class=HTMLResponse)
    def runs_page(request: Request, status: str = "", q: str = "", offset: int = 0):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        ctx = runs_context(status, q.strip(), max(offset, 0))
        ctx["active_nav"] = "runs"
        return render(request, "runs.html", ctx, user=user, sess=sess)

    @router.get("/console/runs/table", response_class=HTMLResponse)
    def runs_table(request: Request, status: str = "", q: str = "", offset: int = 0):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        return render(request, "_runs_table.html", runs_context(status, q.strip(), max(offset, 0)), user=user, sess=sess)

    @router.get("/console/health", response_class=HTMLResponse)
    def health_partial(request: Request):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        return render(request, "_health.html", {}, user=user, sess=sess)

    # ------------------------------------------------------------ run detail
    def detail_context(run_id: str) -> dict:
        run = db.get_run(run_id)
        if not run:
            raise HTTPException(404, "run not found")
        ctx = RunContext(settings, db, run_id)
        outputs = {st: ctx.load_output(st) for st in STAGES}
        files = [dict(f) for f in db.run_files(run_id)]
        for f in files:
            f["evidence_list"] = loads(f["evidence"], [])
            f["preflight_d"] = loads(f["preflight"], {})
            f["effective_label"] = f["label_override"] or f["label"]
            f["depth"] = 0
        by_id = {f["id"]: f for f in files}
        for f in files:
            d, p = 0, f["parent_id"]
            while p and p in by_id and d < 6:
                d, p = d + 1, by_id[p]["parent_id"]
            f["depth"] = d
        noise = [f for f in files if f["effective_label"] == "noise"]
        stage_rows = db.stage_rows(run_id)
        events = [dict(e) for e in db.all("SELECT * FROM events WHERE run_id = ? ORDER BY ts, id", (run_id,))]
        per_stage: dict[str, list] = {}
        for e in events:
            per_stage.setdefault(e["stage"] or "", []).append(e)
        deliveries = [dict(d) for d in db.all("SELECT * FROM deliveries WHERE run_id = ? ORDER BY id", (run_id,))]
        dcount = (sum(1 for d in deliveries if d["status"] == "delivered"), len(deliveries)) if deliveries else None
        alerts = [dict(a) for a in db.all("SELECT * FROM notifications WHERE run_id = ? ORDER BY created_at DESC", (run_id,))]
        decision = outputs.get("decide") or {}
        combine_out = outputs.get("combine") or {}
        items = combine_out.get("items") if combine_out else decision.get("items", [])
        unassigned = (combine_out.get("unassigned_quantities") if combine_out
                      else decision.get("unassigned_quantities", [])) or []
        sheet_delivery = next((d for d in deliveries if d["kind"] == "factory_sheet"), None)
        body = outputs.get("analyze_body") or {}
        unpack_out = outputs.get("unpack") or {}
        return {
            "run": run, "badge": status_badge(run, dcount), "duration": run_duration(run), "files": files,
            "noise_count": len(noise), "stage_rows": stage_rows, "per_stage": per_stage, "events": events,
            "deliveries": deliveries, "alerts": alerts, "decision": decision, "items": items or [],
            "unassigned": unassigned, "body": body, "unpack": unpack_out, "failure": loads(run["failure"], None),
            "tried": loads(run["tried"], []), "review_notes": loads(run["review_notes"], []),
            "project": decision.get("project") or body.get("project") or {},
            "model_room": body.get("model_room") or decision.get("model_room") or {},
            "redact_out": outputs.get("redact") or {}, "extract_out": outputs.get("extract") or {},
            "combine_out": combine_out, "cleanup_out": outputs.get("cleanup") or {}, "sheet_delivery": sheet_delivery,
            "items_from_sheet": bool(combine_out),
            "purge_after": ((run["finished_at"] + settings.retention_days * 86400)
                            if run["finished_at"] and not run["purged_at"] else None),
            "is_active": run["status"] in ("queued", "running", "waiting_disk", "waiting_service", "awaiting_delivery"),
            "dropbox_url": (settings.dropbox_web_base + quote(run["output_path"])) if run["output_path"] else None,
            "issue_rows": issues.listing(db, status="", run_id=run_id, limit=50),
        }

    @router.get("/console/runs/{run_id}", response_class=HTMLResponse)
    def run_page(request: Request, run_id: str, msg: str = ""):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        ctx = detail_context(run_id)
        ctx["flash"] = msg
        return render(request, "run_detail.html", ctx, user=user, sess=sess)

    @router.get("/console/runs/{run_id}/peek", response_class=HTMLResponse)
    def run_peek(request: Request, run_id: str):
        """The side panel opened by clicking a run anywhere in the console; refreshes itself while active."""
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        return render(request, "_peek.html", detail_context(run_id), user=user, sess=sess)

    @router.get("/console/runs/{run_id}/live", response_class=HTMLResponse)
    def run_live(request: Request, run_id: str):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        ctx = detail_context(run_id)
        resp = render(request, "_run_live.html", ctx, user=user, sess=sess)
        if not ctx["is_active"]:
            resp.headers["HX-Refresh"] = "true"  # finished: reload once to show the full result
        return resp

    def _serve(path: Path, name: str) -> FileResponse:
        return FileResponse(path, filename=name, media_type="application/octet-stream",
                            content_disposition_type="attachment")

    @router.get("/console/runs/{run_id}/files/{file_id}/download")
    def download_original(request: Request, run_id: str, file_id: int):
        user, _ = current_user(request)
        if not user:
            return need_login(request)
        f = db.one("SELECT * FROM files WHERE id = ? AND run_id = ?", (file_id, run_id))
        if not f or not f["rel_path"]:
            raise HTTPException(404, "file not found")
        path = (settings.runs_dir / run_id / f["rel_path"]).resolve()
        if not str(path).startswith(str((settings.runs_dir / run_id).resolve())) or not path.exists():
            raise HTTPException(404, "file missing on disk")
        return _serve(path, f["name"])

    @router.get("/console/runs/{run_id}/outputs/{delivery_id}")
    def download_output(request: Request, run_id: str, delivery_id: int):
        """Any produced file (factory sheet / PDF, items, internal review files) for signed-in users."""
        user, _ = current_user(request)
        if not user:
            return need_login(request)
        d = db.one("SELECT * FROM deliveries WHERE id = ? AND run_id = ?", (delivery_id, run_id))
        if not d:
            raise HTTPException(404, "file not found")
        path = (settings.runs_dir / run_id / d["local_path"]).resolve()
        if not str(path).startswith(str((settings.runs_dir / run_id).resolve())) or not path.exists():
            raise HTTPException(404, "file missing on disk (purged after the retention period?)")
        return _serve(path, Path(d["dropbox_path"]).name)

    @router.get("/console/runs/{run_id}/eml")
    def download_eml(request: Request, run_id: str):
        user, _ = current_user(request)
        if not user:
            return need_login(request)
        path = settings.runs_dir / run_id / "email.eml"
        if not db.get_run(run_id) or not path.exists():
            raise HTTPException(404, "email not found")
        return _serve(path, f"{run_id}.eml")

    # ------------------------------------------------------------ actions (admin, POST + CSRF)
    def _after_action(run_id: str, message: str) -> RedirectResponse:
        if app_state.worker:
            app_state.worker.wake()
        return RedirectResponse(f"{root}/console/runs/{run_id}?msg={quote(message)}", status_code=303)

    @router.post("/console/runs/{run_id}/rerun")
    def rerun(request: Request, run_id: str, mode: str = Form(...), csrf_token: str = Form("")):
        user, err = check_admin_post(request, csrf_token)
        if err:
            return err
        try:
            if mode == "failed":
                stage = rerun_from_failed(settings, db, run_id)
                msg = f"Rerun queued from the {STAGE_TITLES.get(stage, stage)} stage."
            elif mode == "start":
                rerun_from_start(settings, db, run_id)
                msg = "Rerun queued from the start."
            elif mode == "safe":
                rerun_safe_mode(settings, db, run_id)
                msg = "Rerun queued in safe mode."
            else:
                raise ActionError("unknown rerun mode")
        except ActionError as exc:
            return _after_action(run_id, f"Not possible: {exc}")
        db.add_event(run_id, f"{msg} (by {user.email})")
        return _after_action(run_id, msg)

    @router.post("/console/runs/{run_id}/files/{file_id}/label")
    def relabel(request: Request, run_id: str, file_id: int, label: str = Form(...), csrf_token: str = Form("")):
        user, err = check_admin_post(request, csrf_token)
        if err:
            return err
        try:
            change_label(settings, db, run_id, file_id, label)
        except ActionError as exc:
            return _after_action(run_id, f"Not possible: {exc}")
        return _after_action(run_id, f"Label changed to {LABEL_TITLES.get(label, label)}; rerun queued from Decide.")

    @router.post("/console/runs/{run_id}/resolve")
    def resolve(request: Request, run_id: str, csrf_token: str = Form("")):
        user, err = check_admin_post(request, csrf_token)
        if err:
            return err
        if not db.get_run(run_id):
            raise HTTPException(404, "run not found")
        mark_resolved(db, run_id, user.email)
        return _after_action(run_id, "Marked resolved.")

    # -------------------------------------------- the maintainer's issue log
    # Anyone signed in may file a report -- the person who notices the problem
    # is rarely the person with admin. Changing its state stays with admins.
    def check_post(request: Request, csrf_token: str) -> tuple[auth.User | None, Response | None]:
        user, sess = current_user(request)
        if not user:
            return None, need_login(request)
        if not auth.csrf_ok(sess, csrf_token):
            return None, HTMLResponse("CSRF check failed. Reload the page and try again.", status_code=403)
        return user, None

    @router.get("/console/issues/export.json", include_in_schema=False)
    def issues_export(request: Request, status: str = "live"):
        """Every open report, its evidence and its run, in one object.

        Declared before /console/issues/{issue_id} so the path matches here.
        """
        user, _ = current_user(request)
        if not user:
            return need_login(request)
        if not user.is_admin:
            return JSONResponse({"error": "admins only"}, status_code=403)
        return JSONResponse(issues.export(db, status=status))

    @router.get("/console/issues", response_class=HTMLResponse)
    def issues_page(request: Request, status: str = "", component: str = ""):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        return render(request, "issues.html", {
            "active_nav": "issues",
            "rows": issues.listing(db, status=status or "live", component=component),
            "counts": issues.counts(db), "per_component": issues.by_component(db),
            "status": status or "live", "component": component,
            "runs_recent": [{"id": r["id"], "project": r["project_name"], "subject": r["subject"],
                             "received_at": r["received_at"]}
                            for r in db.all("SELECT id, project_name, subject, received_at FROM runs"
                                            " WHERE status NOT IN ('ignored') ORDER BY received_at DESC LIMIT 60")],
        }, user=user, sess=sess)

    @router.get("/console/issues/{issue_id}", response_class=HTMLResponse)
    def issue_page(request: Request, issue_id: int, msg: str = ""):
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        row = issues.get(db, issue_id)
        if not row:
            raise HTTPException(404, "report not found")
        run = db.get_run(row["run_id"]) if row["run_id"] else None
        return render(request, "issue_detail.html", {
            "active_nav": "issues", "issue": row, "run": run, "flash": msg,
            "fixes": assist.fixes_for(db, issue_id),
            "llm_on": settings.llm_enabled,
            "runs_recent": [{"id": r["id"], "project": r["project_name"], "subject": r["subject"],
                             "received_at": r["received_at"]}
                            for r in db.all("SELECT id, project_name, subject, received_at FROM runs"
                                            " WHERE status != 'ignored'"
                                            " ORDER BY received_at DESC LIMIT 60")],
            "run_context": issues.run_context(db, row["run_id"]) if row["run_id"] else None,
            "dropbox_url": ((settings.dropbox_web_base + quote(run["output_path"]))
                            if run is not None and run["output_path"] else None),
        }, user=user, sess=sess)

    @router.post("/console/issues/new")
    async def issue_new(request: Request, body: str = Form(""), subject: str = Form(""),
                        run_id: str = Form(""), csrf_token: str = Form(""),
                        shots: list[UploadFile] | None = File(None)):
        """Three fields. The subject finds the email; the assistant does the rest.

        No component picker and no severity picker: a maintainer who has just
        seen something wrong should not have to classify it first. The
        assistant fills both in while it reads the report.
        """
        user, err = check_post(request, csrf_token)
        if err:
            return err
        uploads = [u for u in list(shots or []) if u is not None and u.filename]
        if not body.strip() and not uploads:
            return HTMLResponse("Say what went wrong, or attach a screenshot.", status_code=400)

        run_id = (run_id or "").strip() or None
        others: list[dict] = []
        if run_id and not db.get_run(run_id):
            return HTMLResponse("That email is not in the console.", status_code=400)
        if not run_id and subject.strip():
            found = assist.match_runs(db, subject)
            if found:
                run_id = found[0]["id"]
                others = found[1:]

        issue_id = issues.create(db, body=body, subject_text=subject,
                                 reporter=user.email, run_id=run_id)
        rejected = []
        for up in uploads[:issues.MAX_FILES]:
            res = issues.attach(db, settings, issue_id, filename=up.filename,
                                content_type=up.content_type, data=await up.read())
            if not res.get("ok"):
                rejected.append(res.get("why", "an attachment was not saved"))
        if others:
            issues.add_note(db, issue_id, author="console", role="status",
                            body="The subject also looked like: "
                                 + "; ".join(f"{o['project_name'] or o['id']}" for o in others[:4])
                                 + ". If the wrong one was picked, change it above.")
        if run_id:
            db.add_event(run_id, f"A problem was reported on this email (report #{issue_id})",
                         stage="review", level="warn")

        msg = "Report filed."
        if settings.llm_enabled:
            assist.start(db, settings, issue_id, requested_by=user.email)
            msg += " Reading it now."
        else:
            msg += " The assistant is off (no API key in this container), so it is waiting for a person."
        if rejected:
            msg += " " + " ".join(rejected)
        return RedirectResponse(f"{root}/console/issues/{issue_id}?msg={quote(msg)}", status_code=303)

    @router.post("/console/issues/{issue_id}/relink")
    def issue_relink(request: Request, issue_id: int, run_id: str = Form(""),
                     csrf_token: str = Form("")):
        """The subject matched the wrong email. Point it at the right one."""
        user, err = check_post(request, csrf_token)
        if err:
            return err
        if not issues.get(db, issue_id):
            raise HTTPException(404, "report not found")
        run_id = (run_id or "").strip()
        if run_id and not db.get_run(run_id):
            return HTMLResponse("That email is not in the console.", status_code=400)
        db.update("issues", issue_id, run_id=run_id or None, updated_at=issues.now_iso())
        issues.add_note(db, issue_id, author=user.email, role="status",
                        body=f"Pointed this report at {run_id or 'no particular email'}.")
        return RedirectResponse(f"{root}/console/issues/{issue_id}?msg={quote('Email changed.')}",
                                status_code=303)

    @router.post("/console/issues/{issue_id}/diagnose")
    def issue_diagnose(request: Request, issue_id: int, csrf_token: str = Form("")):
        """Read it again -- after the email was corrected, or more screenshots added."""
        user, err = check_post(request, csrf_token)
        if err:
            return err
        if not issues.get(db, issue_id):
            raise HTTPException(404, "report not found")
        if not settings.llm_enabled:
            return HTMLResponse("The assistant is off: this container has no API key set.",
                                status_code=503)
        assist.start(db, settings, issue_id, requested_by=user.email)
        return RedirectResponse(f"{root}/console/issues/{issue_id}?msg={quote('Reading it now.')}",
                                status_code=303)

    @router.get("/console/issues/{issue_id}/fix/{fix_id}", response_class=HTMLResponse)
    def issue_fix_partial(request: Request, issue_id: int, fix_id: int):
        """The proposal on its own, so the page can refresh just this while it thinks."""
        user, sess = current_user(request)
        if not user:
            return need_login(request)
        fix = assist.get_fix(db, fix_id)
        if not fix or fix["issue_id"] != issue_id:
            raise HTTPException(404, "proposal not found")
        return render(request, "_issue_fix.html", {"fix": fix, "issue_id": issue_id},
                      user=user, sess=sess)

    @router.get("/console/issues/{issue_id}/fix/{fix_id}/patch.txt")
    def issue_fix_patch(request: Request, issue_id: int, fix_id: int):
        """The proposed change as text, for whoever is going to apply it."""
        user, _ = current_user(request)
        if not user:
            return need_login(request)
        fix = assist.get_fix(db, fix_id)
        if not fix or fix["issue_id"] != issue_id:
            raise HTTPException(404, "proposal not found")
        return Response(assist.as_patch_text(fix), media_type="text/plain; charset=utf-8")

    @router.post("/console/issues/{issue_id}/note")
    def issue_note(request: Request, issue_id: int, body: str = Form(""), csrf_token: str = Form("")):
        user, err = check_post(request, csrf_token)
        if err:
            return err
        if not issues.get(db, issue_id):
            raise HTTPException(404, "report not found")
        if not body.strip():
            return RedirectResponse(f"{root}/console/issues/{issue_id}", status_code=303)
        issues.add_note(db, issue_id, author=user.email, body=body)
        return RedirectResponse(f"{root}/console/issues/{issue_id}?msg={quote('Added.')}", status_code=303)

    @router.post("/console/issues/{issue_id}/attach")
    async def issue_attach(request: Request, issue_id: int, csrf_token: str = Form(""),
                           shots: list[UploadFile] | None = File(None),
                           voice: UploadFile | None = File(None)):
        user, err = check_post(request, csrf_token)
        if err:
            return err
        if not issues.get(db, issue_id):
            raise HTTPException(404, "report not found")
        uploads = [u for u in list(shots or []) if u is not None and u.filename]
        if voice is not None and voice.filename:
            uploads.append(voice)
        said = []
        for up in uploads[:issues.MAX_FILES]:
            res = issues.attach(db, settings, issue_id, filename=up.filename,
                                content_type=up.content_type, data=await up.read())
            said.append(f"Added {res['name']}." if res.get("ok") else res.get("why", "not saved"))
        return RedirectResponse(f"{root}/console/issues/{issue_id}?msg={quote(' '.join(said) or 'Nothing to add.')}",
                                status_code=303)

    @router.post("/console/issues/{issue_id}/status")
    def issue_status(request: Request, issue_id: int, status: str = Form(...),
                     resolution: str = Form(""), csrf_token: str = Form("")):
        user, err = check_admin_post(request, csrf_token)
        if err:
            return err
        if not issues.get(db, issue_id):
            raise HTTPException(404, "report not found")
        if status not in issues.STATUSES:
            return HTMLResponse("Unknown status.", status_code=400)
        issues.set_status(db, issue_id, status, resolution=resolution)
        issues.add_note(db, issue_id, author=user.email, role="status",
                        body=f"Marked \u201c{issues.STATUSES[status]}\u201d."
                             + (f" {resolution.strip()}" if resolution.strip() else ""))
        return RedirectResponse(f"{root}/console/issues/{issue_id}?msg={quote('Updated.')}", status_code=303)

    @router.get("/console/issues/{issue_id}/files/{file_id}")
    def issue_file(request: Request, issue_id: int, file_id: int):
        user, _ = current_user(request)
        if not user:
            return need_login(request)
        row = issues.file_row(db, issue_id, file_id)
        if not row:
            raise HTTPException(404, "attachment not found")
        p = issues.resolve_path(settings, row)
        if p is None:
            raise HTTPException(404, "that attachment is no longer on disk")
        ct = (row["content_type"] or "").lower()
        if ct in issues.INLINE_TYPES:
            return FileResponse(p, media_type=ct, content_disposition_type="inline")
        return FileResponse(p, filename=row["filename"], media_type="application/octet-stream",
                            content_disposition_type="attachment")

    return router

