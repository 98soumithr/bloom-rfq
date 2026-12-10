"""The RFQ list -- a CRM-shaped view of every RFQ, reached by a secret link.

    GET <root>/s/<token>            the list: filters, counts, one row per RFQ
    GET <root>/s/<token>/<run_id>   one RFQ: the five components in detail

No login, so anyone Sunny forwards the link to just opens it. Because of that
these pages carry NOTHING but status: no file download, no .eml, no issue log,
no POST of any kind. If the link gets out there is nothing on it to take and
nothing on it to break. Everything that serves a client document or changes a
run stays behind the login in console.py, untouched.

The token lives in <data_dir>/simple_token.txt (mode 600), made on first use.
Delete that file and reload to mint a new link -- that is how one is revoked.

18 Oct 2026 (Sunny): "very simple, just focusing on the important factors",
then "it should look like a CRM". So: a dense list with counts and filters,
and a row that opens into the detail -- not a stack of cards. The important
factors are his five components, in his words: redaction, subfolder creation,
the item factory sheet, handwritten notes, the model room costing sheet.
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import (FileResponse, HTMLResponse, RedirectResponse,
                               Response)

from .console import build_templates
from .pipeline.extract import code_key

TOKEN_FILE = "simple_token.txt"
REVIEW_TOKEN_FILE = "simple_review_token.txt"
MANUAL_DIR = "manual"
MANUAL_MAX_MB = 60
LIMIT = 200
IST = timedelta(hours=5, minutes=30)

# status in the DB -> (what it reads as, tone). Same vocabulary as the console's
# plain-language pass on 12 Oct, deliberately: one system, one set of words.
STATE_WORDS = {
    "done": ("Done", "ok"),
    "done_review": ("Done", "ok"),
    "failed": ("Stopped", "bad"),
    "skipped": ("Not an RFQ", "muted"),
    "ignored": ("Ignored", "muted"),
}
QUIET = ("skipped", "ignored")

# A skip is not one thing. Most skipped mail genuinely is not an RFQ, but some
# of it IS an RFQ whose specs sat behind a download link instead of being
# attached. Those need a person to go and fetch the files, so they are shown
# as themselves and queued for review rather than filed away as noise.
NEEDS_FILES = ("link_only", "form_and_link")

# The time axis. Everything is reckoned in IST because that is the clock the
# person reading this page is on; the stored timestamps are UTC.
RANGES = [("today", "Today"), ("week", "This week"), ("all", "All time")]


def _ist_date(received_at):
    try:
        return (datetime.fromisoformat(received_at).replace(tzinfo=None) + IST).date()
    except (TypeError, ValueError):
        return None


def _in_range(received_at, rng: str) -> bool:
    if rng == "all":
        return True
    d = _ist_date(received_at)
    if d is None:
        return False
    today = (datetime.utcnow() + IST).date()
    if rng == "today":
        return d == today
    return (today - d).days <= 6

# filter slug -> (label, which DB statuses it keeps). None keeps everything.
FILTERS = [
    ("all", "All", None),
    ("review", "Review", ("done_review",)),
    ("done", "Done", ("done",)),
    ("stopped", "Stopped", ("failed",)),
    ("running", "In progress", ("queued", "running", "waiting_service",
                                "waiting_disk", "awaiting_delivery")),
    ("notrfq", "Not an RFQ", ("skipped", "ignored")),
]


def token_path(settings) -> Path:
    return Path(settings.data_dir) / TOKEN_FILE


def read_token(settings) -> str:
    """The shared secret in the URL. Made once, then stable across restarts.

    It lives in the /data volume rather than the environment on purpose: the
    console's env cannot be changed without recreating the container, and
    recreating it would lose every patch in the writable layer.
    """
    p = token_path(settings)
    try:
        existing = p.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    fresh = secrets.token_urlsafe(24)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(fresh + "\n", encoding="utf-8")
        p.chmod(0o600)
    except OSError:
        pass
    return fresh


def review_token_path(settings) -> Path:
    return Path(settings.data_dir) / REVIEW_TOKEN_FILE


def read_review_token(settings) -> str:
    """The reviewer link's secret. Separate from the /s/ token on purpose.

    The /s/ link shows status and nothing else, so it can be forwarded freely.
    This one serves pages of the client's drawings and can release a factory
    PDF, so it is its own secret and is handed only to people allowed to
    approve. Delete the file and reload to mint a new one.
    """
    p = review_token_path(settings)
    try:
        existing = p.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    fresh = secrets.token_urlsafe(24)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(fresh, encoding="utf-8")
        p.chmod(0o600)
    except OSError:
        pass
    return fresh


def run_dir_of(settings, run_id: str) -> Path:
    return Path(settings.data_dir) / "runs" / run_id


PICTURE_RE = re.compile(r"a \d+% box over picture content", re.I)


def _halt(d: dict) -> tuple[str, str]:
    """(long, short) plain-English reason a run stopped on redaction, or ("","")."""
    raw = d.get("failure")
    if not raw:
        return "", ""
    try:
        f = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return "", ""
    if (f or {}).get("category") != "redaction_flagged":
        return "", ""
    return (f.get("cause") or f.get("title") or "Redaction needs a human check",
            f.get("title") or "Redaction needs a human check")


def _findings(rd: Path, lr: dict | None) -> list[dict]:
    """One row per thing that needs a decision, however many pages it spans.

    A name readable on twelve pages is one finding, not twelve. Showing it
    twelve times was what made a two-in-seven queue look like everything.
    """
    out: list[dict] = []
    try:
        j = json.loads((rd / "redaction" / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        j = {}
    pic = [f for f in (j.get("flags") or [])
           if isinstance(f, dict) and f.get("severity") == "over_redaction"
           and PICTURE_RE.search(str(f.get("detail", "")))]
    if pic:
        pages = sorted({f.get("page") for f in pic if isinstance(f.get("page"), int)})
        out.append({
            "kind": "stop",
            "title": "A black box is covering the product",
            "detail": "The factory copy would show a black rectangle where the product "
                      "should be. Nothing was delivered.",
            "pages": pages})
    by_name: dict[str, list[int]] = {}
    for r in ((lr or {}).get("leaks") or []):
        nm = r.get("text") or ""
        p = r.get("page")
        if nm and isinstance(p, int) and p not in by_name.setdefault(nm, []):
            by_name[nm].append(p)
    for nm, pages in sorted(by_name.items(), key=lambda kv: -len(kv[1])):
        out.append({
            "kind": "leak",
            "title": "\u201c%s\u201d can still be read" % nm,
            "detail": "This name is readable on the copy meant for the factory.",
            "pages": sorted(pages)})
    return out


def _leak_review(rd: Path) -> dict | None:
    """What the leak check recorded for this run, if anything."""
    try:
        d = json.loads((rd / "review" / "leak_review.json").read_text(encoding="utf-8"))
        return d if (d.get("leaks") or d.get("pages")) else None
    except (OSError, ValueError):
        return None


def _review_pages(rd: Path, extra: list[int] | None = None) -> list[dict]:
    """Pages a human has to look at, worst first.

    Pages carrying a picture-box finding come first -- those are the ones that
    stopped the run. Every other flag on those same pages rides along, so the
    reviewer sees the whole story for a page rather than one line of it.
    """
    try:
        j = json.loads((rd / "redaction" / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    flags = [f for f in (j.get("flags") or []) if isinstance(f, dict)]
    picture = {f.get("page") for f in flags
               if f.get("severity") == "over_redaction"
               and PICTURE_RE.search(str(f.get("detail", "")))}
    if not picture:
        picture = {f.get("page") for f in flags if f.get("severity") == "over_redaction"}
    crit = {p for p in picture if isinstance(p, int)}
    wanted = set(crit) | {p for p in (extra or []) if isinstance(p, int)}
    out = []
    for n in sorted(wanted):
        mine = [f for f in flags if f.get("page") == n
                and f.get("severity") in ("over_redaction", "leak", "review")]
        hard = [f for f in mine if PICTURE_RE.search(str(f.get("detail", "")))]
        out.append({
            "n": n,
            "critical": n in crit,
            "summary": (hard[0].get("detail") if hard else
                        "%s finding(s) on this page" % len(mine)),
            "flags": [("%s: %s" % (f.get("severity"), f.get("detail")))[:300] for f in mine[:12]],
        })
    return out


IDENTITY_SOURCES = {"register", "label_value", "region", "repetition"}


def _boxes(rd: Path) -> dict[int, list[dict]]:
    """Every box the redactor painted, by page, ready to position on the image.

    Geometry comes from final_boxes.json, which the service writes from the
    same set that produced both the factory PDF and the review PDF -- so a box
    drawn here is a box that is really on the page. Runs redacted before the
    service emitted that file simply have none, and the page says so rather
    than drawing boxes that might be wrong.
    """
    try:
        j = json.loads((rd / "redaction" / "final_boxes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[int, list[dict]] = {}
    for b in j.get("boxes") or []:
        nx = b.get("nx")
        if not nx or len(nx) != 4:
            continue
        x0, y0, x1, y1 = nx
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
        if w <= 0 or h <= 0:
            continue
        src_ = b.get("source") or ""
        txt = (b.get("text") or "").strip()
        out.setdefault(int(b.get("page") or 0), []).append({
            "id": b.get("id"),
            "l": round(x0 * 100, 4), "t": round(y0 * 100, 4),
            "w": round(w * 100, 4), "h": round(h * 100, 4),
            "picture": bool(b.get("picture")),
            "identity": src_ in IDENTITY_SOURCES,
            "label": (txt[:60] or src_)[:60],
            "nx": nx, "page": int(b.get("page") or 0),
        })
    return out


def manual_root(settings) -> Path:
    return Path(settings.data_dir) / MANUAL_DIR


def manual_meta(settings, jid: str) -> dict | None:
    """One upload's record, or None. jid is checked, never trusted as a path."""
    if not re.fullmatch(r"[0-9a-f]{12}", jid or ""):
        return None
    try:
        d = json.loads((manual_root(settings) / jid / "meta.json").read_text(encoding="utf-8"))
        d["id"] = jid
        return d
    except (OSError, ValueError):
        return None


def manual_list(settings) -> list[dict]:
    root = manual_root(settings)
    out = []
    if not root.exists():
        return out
    for p in sorted(root.iterdir(), reverse=True):
        m = manual_meta(settings, p.name)
        if m:
            m["when"] = _when(m.get("at"))
            out.append(m)
    return out[:60]


def manual_page_png(settings, jid: str, n: int) -> Path | None:
    """One page of the uploaded PDF, rendered on demand and cached."""
    import fitz

    base = manual_root(settings) / jid
    src = base / "input.pdf"
    if not src.exists():
        return None
    out = base / "pages" / ("%04d.png" % n)
    if out.exists():
        return out
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(src))
        if n < 1 or n > doc.page_count:
            return None
        doc.load_page(n - 1).get_pixmap(dpi=110).save(str(out))
        doc.close()
        return out if out.exists() else None
    except Exception:
        return None


def manual_apply(settings, jid: str, regions: list[dict]) -> tuple[int, str]:
    """Delete the drawn areas from the PDF. Returns (count, error).

    apply_redactions removes the content inside each rectangle; it does not
    draw over it. The text under a redaction is gone from the output file.
    """
    import fitz

    base = manual_root(settings) / jid
    src = base / "input.pdf"
    if not src.exists():
        return 0, "the uploaded file is no longer on the server"
    try:
        doc = fitz.open(str(src))
        n = 0
        by_page: dict[int, list[dict]] = {}
        for r in regions:
            try:
                by_page.setdefault(int(r.get("page", 0)), []).append(r)
            except (TypeError, ValueError):
                continue
        for pno, rs in by_page.items():
            if pno < 1 or pno > doc.page_count:
                continue
            page = doc.load_page(pno - 1)
            rect = page.rect
            for r in rs:
                try:
                    x0, y0, x1, y1 = (float(r["x0"]), float(r["y0"]),
                                      float(r["x1"]), float(r["y1"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if not all(0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
                    continue
                box = fitz.Rect(rect.x0 + x0 * rect.width, rect.y0 + y0 * rect.height,
                                rect.x0 + x1 * rect.width, rect.y0 + y1 * rect.height)
                if box.is_empty:
                    continue
                page.add_redact_annot(box, fill=(0.784, 0.784, 0.784))  # light-medium gray #C8C8C8 (was black)
                n += 1
            page.apply_redactions()
        if not n:
            return 0, "none of those areas could be placed on the document"
        doc.save(str(base / "output.pdf"), garbage=3, deflate=True)
        doc.close()
        return n, ""
    except Exception as exc:
        return 0, "%s: %s" % (type(exc).__name__, str(exc)[:160])


def asset_version(settings) -> str:
    """A cache key for review.js: its modification time.

    Without it a browser keeps the copy it already has, and a deployed fix
    silently does nothing on the one machine that matters.
    """
    try:
        p = Path(__file__).parent / "static" / "review.js"
        return str(int(p.stat().st_mtime))
    except OSError:
        return "0"


def _page_dims(rd: Path) -> dict[int, dict]:
    """Each page's pixel size, so the picture can hold its shape while it loads."""
    try:
        j = json.loads((rd / "redaction" / "final_boxes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for k, v in (j.get("pages") or {}).items():
        try:
            out[int(k)] = {"w": int(v.get("w") or 0), "h": int(v.get("h") or 0)}
        except (TypeError, ValueError):
            continue
    return out


def render_page(rd: Path, which: str, n: int) -> Path | None:
    """One page of review.pdf or factory.pdf as a PNG, cached beside the run.

    Rendered on demand rather than up front: most runs are never reviewed, and
    a 26-page spread would cost more to store than it saves.
    """
    import fitz

    src_pdf = rd / "redaction" / ("review.pdf" if which == "review" else "factory.pdf")
    if not src_pdf.exists():
        return None
    cache = rd / "review" / "pages"
    out = cache / ("%s-%04d.png" % (which, n))
    if out.exists():
        return out
    try:
        cache.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(src_pdf))
        if n < 1 or n > doc.page_count:
            return None
        pix = doc.load_page(n - 1).get_pixmap(dpi=110)
        pix.save(str(out))
        doc.close()
        return out if out.exists() else None
    except Exception:
        return None


def _n(count, singular: str, plural: str | None = None) -> str:
    """"1 row" / "15 rows". These pages are read by people, not a log parser."""
    return f"{count} {singular}" if count == 1 else f"{count} {plural or singular + 's'}"


def _stage(rd: Path, name: str) -> dict:
    try:
        return json.loads((rd / "stages" / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _when(received_at: str | None, short: bool = False) -> str:
    if not received_at:
        return ""
    try:
        dt = datetime.fromisoformat(received_at)
    except (TypeError, ValueError):
        return str(received_at)[:16]
    local = dt.replace(tzinfo=None) + IST
    return local.strftime("%d %b %H:%M") if short else local.strftime("%d %b %Y, %H:%M") + " IST"


# ------------------------------------------------------------ the five components

def _redaction(rd: Path) -> tuple[str, str]:
    j = _stage(rd, "redact")
    if not j:
        return "none", "not reached"
    pages = j.get("factory_pages") or j.get("pages_out") or 0
    boxes = j.get("boxes") or 0
    # Deliberately NOT redact.needs_review: it is true on 24 of 24 runs in the
    # live data, so showing it here would mark every row and say nothing. The
    # status column carries review state. Only a real error warns.
    errs = j.get("errors") or []
    if errs:
        return "warn", f"{_n(pages, 'page')} cleaned, {_n(len(errs), 'problem')} along the way"
    if not boxes:
        return "ok", f"{_n(pages, 'page')} cleaned, nothing needed covering"
    return "ok", f"{_n(pages, 'page')} cleaned, {_n(boxes, 'name or mark', 'names and marks')} covered"


def _fold_counts(cb: dict, ex: dict) -> tuple[int, int, list[str]]:
    items = cb.get("items") or []
    expected = [e.get("code") for e in (ex.get("expected_codes") or []) if e.get("code")]
    built = {code_key(i.get("code")) for i in items}
    return len(items), len(expected), [e for e in expected if code_key(e) not in built]


def _subfolders(cb: dict, ex: dict) -> tuple[str, str]:
    if not cb:
        return "none", "not reached"
    built, total, missing = _fold_counts(cb, ex)
    if not total:
        return "warn", f"{_n(built, 'folder')} built - this RFQ has no schedule to check against"
    txt = f"{built} of {total} on the schedule"
    if missing:
        shown = ", ".join(missing[:6]) + ("..." if len(missing) > 6 else "")
        return "warn", f"{txt} - not found: {shown}"
    return "ok", txt


def _sheet(cb: dict) -> tuple[str, str]:
    sh = (cb or {}).get("sheet") or {}
    if not sh:
        return "none", "not built"
    txt = f"{_n(sh.get('rows', 0), 'row')}, {_n(sh.get('images', 0), 'photo')}"
    if not ((sh.get("verify") or {}).get("ok", True)):
        return "warn", txt + " - the sheet check found a problem"
    return "ok", txt


def _handnotes(dl: dict) -> tuple[str, str]:
    """Deliberately honest: reading notes back into the sheet is NOT built.

    What the pipeline really does today is create the folder and put the
    instructions in it, so that is all this cell claims.
    """
    paths = (dl or {}).get("paths") or []
    if any("HANDWRITTEN NOTES" in p for p in paths):
        return "none", "folder ready - reading notes back in is not built yet"
    return "none", "not reached"


def _model_room(cb: dict) -> tuple[str, str]:
    if not cb:
        return "none", "not reached"
    mr = cb.get("model_room") or {}
    qty = mr.get("quantities") or []
    if mr.get("q_yes"):
        return "ok", f"model room quantities filled in ({_n(len(qty), 'item')})"
    return "none", "cost column left blank for the client to fill"


def _delivered(dl: dict, vf: dict) -> str:
    planned = (dl or {}).get("files")
    confirmed = (vf or {}).get("confirmed")
    if planned is None:
        return ""
    if confirmed is None:
        return f"{_n(planned, 'file')} queued"
    if confirmed < planned:
        return f"{confirmed} of {planned} files"
    return f"all {_n(confirmed, 'file')}"


def _notes(d: dict) -> list[str]:
    """The run's own review notes -- the same list the console shows.

    One source, so the "why" on the list and the notes on the detail can never
    disagree with each other or with the console.
    """
    try:
        raw = json.loads(d.get("review_notes") or "[]")
    except (TypeError, ValueError):
        return []
    seen, out = set(), []
    for item in raw:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _dropbox_url(output_path: str | None) -> str | None:
    if not output_path:
        return None
    return "https://www.dropbox.com/home" + quote(output_path)


# ------------------------------------------------------------ why it needs a look
#
# "Needs a look" on its own tells nobody what to look at. These patterns were
# written against the actual review_notes in the live database (18 Oct), not
# guessed: every one of them matches text the pipeline really emits. Each entry
# is (pattern, short phrase, how to count).
#
#   "notes" -> one note means one item, so count the notes
#   "num"   -> the note itself starts with a count ("3 item folder(s) have...")
#
# Anything that matches nothing falls through to _OTHER, so a new kind of note
# shows up as "N other notes" rather than silently vanishing.
REASONS = [
    (re.compile(r"LAMPING says", re.I), "lamping type unclear", "notes"),
    (re.compile(r"not on the sheet \(possibly merged", re.I), "codes not on the sheet", "notes"),
    (re.compile(r"have the item PDF but no picture", re.I), "items with no photo", "num"),
    (re.compile(r"is not a fixture|printed like a tag but is not one", re.I),
     "non-fixture codes rejected", "notes"),
    (re.compile(r"are one fixture under two names", re.I), "duplicate names merged", "notes"),
    (re.compile(r"so it was folded into that item", re.I), "codes folded into another item", "notes"),
    (re.compile(r"No per-item cut sheet", re.I), "no cut sheets - identity from the schedule only", "one"),
    (re.compile(r"no fixtures extracted|weak extraction|pipeline warning", re.I),
     "extraction problems", "notes"),
    (re.compile(r"Uncertain classification", re.I), "document type uncertain", "notes"),
    (re.compile(r"extraction service found no coded fixtures", re.I), "no coded fixtures found", "one"),
    (re.compile(r"had no folder of its own|One was created from the schedule", re.I),
     "items rebuilt from the schedule", "notes"),
    (re.compile(r"; renamed", re.I), "codes renamed", "notes"),
    (re.compile(r"named something the schedule does not list", re.I),
     "extra codes the schedule does not list", "one"),
]
_OTHER = "other notes"


def _bucket(notes: list[str]) -> list[tuple[str, int]]:
    """Group the pipeline's own notes into a few short phrases with counts."""
    hits: dict[str, int] = {}
    order: list[str] = []
    for n in notes:
        label, mode = _OTHER, "notes"
        for rx, lbl, md in REASONS:
            if rx.search(n):
                label, mode = lbl, md
                break
        if label not in hits:
            order.append(label)
        if mode == "num":
            m = re.match(r"\s*(\d+)\s", n)
            hits[label] = hits.get(label, 0) + (int(m.group(1)) if m else 1)
        elif mode == "one":
            hits[label] = 1
        else:
            hits[label] = hits.get(label, 0) + 1
    out = [(l, hits[l]) for l in order]
    out.sort(key=lambda t: (t[0] == _OTHER, -t[1]))
    return out


def _phrase(label: str, count: int) -> str:
    if label in ("no cut sheets - identity from the schedule only", "no coded fixtures found",
                 "extra codes the schedule does not list", "document type uncertain"):
        return label
    nouns = {
        "lamping type unclear": ("item", "items"),
        "codes not on the sheet": ("code", "codes"),
        "items with no photo": ("item", "items"),
        "non-fixture codes rejected": ("code", "codes"),
        "duplicate names merged": ("pair", "pairs"),
        "codes folded into another item": ("code", "codes"),
        "extraction problems": ("document", "documents"),
        "items rebuilt from the schedule": ("item", "items"),
        "codes renamed": ("code", "codes"),
        _OTHER: ("note", "notes"),
    }
    one, many = nouns.get(label, ("item", "items"))
    noun = one if count == 1 else many
    if label == "lamping type unclear":
        return f"lamping type unclear on {count} {noun}"
    if label == "items with no photo":
        return f"{count} {noun} with no photo"
    if label == "codes not on the sheet":
        return f"{count} {noun} not on the sheet"
    if label == "non-fixture codes rejected":
        return f"{count} non-fixture {noun} rejected"
    if label == "duplicate names merged":
        return f"{count} duplicate {noun} merged"
    if label == "codes folded into another item":
        return f"{count} {noun} folded into another item"
    if label == "extraction problems":
        return f"extraction problems on {count} {noun}"
    if label == "items rebuilt from the schedule":
        return f"{count} {noun} rebuilt from the schedule"
    if label == "codes renamed":
        return f"{count} {noun} renamed"
    return f"{count} {noun}"


def _why(d: dict, cb: dict, ex: dict, notes: list[str], short: bool = True) -> list[str]:
    """Short, concrete answers to "what needs a look?" -- strongest first."""
    out: list[str] = []

    # 1. A stopped run: say what stopped it, in the pipeline's own words.
    if d.get("status") == "failed":
        try:
            f = json.loads(d.get("failure") or "{}")
        except (TypeError, ValueError):
            f = {}
        title = (f.get("title") or "").strip()
        if title:
            out.append(title[0].lower() + title[1:] if title[:1].isupper() else title)

    # 2. Fixtures on the schedule that never got a folder. The thing that
    #    actually costs money if it reaches a factory unnoticed.
    if cb:
        built, total, missing = _fold_counts(cb, ex)
        if total and missing:
            noun = "fixture" if len(missing) == 1 else "fixtures"
            codes = ", ".join(missing[:3]) + ("..." if len(missing) > 3 else "")
            out.append(f"{len(missing)} {noun} not found" if short
                       else f"{len(missing)} {noun} not found: {codes}")
        elif not total:
            out.append("no schedule to check against")

    # 3. Then whatever the pipeline itself wrote down.
    for label, count in _bucket(notes):
        out.append(_phrase(label, count))

    return out


# ------------------------------------------------------------ list and detail

COLS = ("SELECT id, project_name, subject, status, stage, resolved, output_path, "
        "received_at, failure, review_notes FROM runs WHERE purged_at IS NULL")
SELECT_ALL = COLS + " ORDER BY id DESC LIMIT ?"
SELECT_ONE = COLS + " AND id = ?"


def _base(settings, d: dict) -> dict:
    rd = Path(settings.runs_dir) / d["id"]
    cb, ex, dl, vf = (_stage(rd, n) for n in ("combine", "extract", "deliver", "verify"))
    word, tone = STATE_WORDS.get(d["status"], ("In progress", "muted"))
    if d["status"] == "failed" and d.get("resolved"):
        word, tone = "Sorted out", "warn"
    built, total, missing = _fold_counts(cb, ex) if cb else (0, 0, [])
    sh = (cb or {}).get("sheet") or {}
    quiet = d["status"] in QUIET
    notes = [] if quiet else _notes(d)
    why = [] if quiet else _why(d, cb, ex, notes, short=True)
    return {
        "id": d["id"],
        "project": d.get("project_name") or d.get("subject") or d["id"],
        "subject": d.get("subject") or "",
        "when": _when(d.get("received_at"), short=True),
        "when_long": _when(d.get("received_at")),
        "state": word,
        "tone": tone,
        "quiet": quiet,
        "folders": "" if quiet or not cb else (f"{built} / {total}" if total else str(built)),
        "folders_warn": bool(missing) or (bool(cb) and not total),
        "sheet_rows": "" if quiet or not sh else str(sh.get("rows", 0)),
        "delivered": "" if quiet else _delivered(dl, vf),
        "dropbox": _dropbox_url(d.get("output_path")),
        "why": why[:2],
        "why_more": max(0, len(why) - 2),
        "flagged": bool(why),
        "_cb": cb, "_ex": ex, "_dl": dl, "_rd": rd, "_d": d,
    }


def listing(settings, db, flt: str = "all", rng: str = "week"):
    """Rows for one status filter inside one time range, plus the figures.

    Counts are always for the chosen time range, so the number on a view and
    the number of rows it shows can never disagree.
    """
    slug_of = {s: slug for slug, _l, sts in FILTERS if sts for s in sts}
    wanted = next((sts for slug, _l, sts in FILTERS if slug == flt), None)
    rows, counts = [], {slug: 0 for slug, _l, _s in FILTERS}
    span = {k: 0 for k, _l in RANGES}
    fixtures = attention = 0
    for rec in db.all(SELECT_ALL, (LIMIT,)):
        d = dict(rec)
        for k, _l in RANGES:
            if _in_range(d.get("received_at"), k):
                span[k] += 1
        if not _in_range(d.get("received_at"), rng):
            continue
        counts["all"] += 1
        slug = slug_of.get(d["status"], "running")
        if slug in counts:
            counts[slug] += 1
        r = _base(settings, d)
        for k in ("_cb", "_ex", "_dl", "_rd", "_d"):
            r.pop(k, None)
        if not r["quiet"]:
            try:
                fixtures += int(str(r["folders"]).split("/")[0].strip() or 0)
            except ValueError:
                pass
            if r["tone"] in ("warn", "bad"):
                attention += 1
        if wanted is None or d["status"] in wanted:
            rows.append(r)
    label = next((l for slug, l, _s in FILTERS if slug == flt), "All")
    stats = {"runs": counts["all"], "fixtures": fixtures, "attention": attention}
    return rows, counts, label, span, stats


def detail(settings, db, run_id: str) -> dict | None:
    rec = db.one(SELECT_ONE, (run_id,))
    if rec is None:
        return None
    r = _base(settings, dict(rec))
    cb, ex, dl, rd, d = r.pop("_cb"), r.pop("_ex"), r.pop("_dl"), r.pop("_rd"), r.pop("_d")
    r["cells"] = [] if r["quiet"] else [
        ("Redaction",) + _redaction(rd),
        ("Subfolder creation",) + _subfolders(cb, ex),
        ("Item factory sheet",) + _sheet(cb),
        ("Handwritten notes",) + _handnotes(dl),
        ("Model room costing",) + _model_room(cb),
    ]
    notes = [] if r["quiet"] else _notes(d)
    r["notes"] = notes
    r["why"] = [] if r["quiet"] else _why(d, cb, ex, notes, short=False)
    r["why_more"] = 0
    return r



# ------------------------------------------------------------ the dashboard
#
# One page with a left rail. The list, the review queue, the redact tool and a
# run's detail are all views of it, so a reviewer never loses their place.

DASH_SPANS = [("today", "Today"), ("7", "Last 7 days"),
              ("30", "Last 30 days"), ("all", "All")]

# The thirteen stages, in the order they run, named the way the person reading
# the page would name them rather than the way the code does.
STEP_LABELS = [
    ("receive", "Email received"), ("unpack", "Attachments unpacked"),
    ("preflight", "Files measured"), ("classify", "Pages identified"),
    ("analyze_body", "Email body read"), ("decide", "Routing decided"),
    ("redact", "Client names removed"), ("extract", "Fixtures extracted"),
    ("combine", "Factory sheet built"), ("deliver", "Uploaded to Dropbox"),
    ("verify", "Upload verified"), ("cleanup", "Working files cleared"),
    ("notify", "Summary queued"),
]

DELIVERY_LABELS = {
    "handnotes_readme": "Handwritten-notes guide", "email": "Original email",
    "original": "Original specs (unredacted)", "item_pdf": "Fixture cut sheet",
    "item_image": "Fixture image", "factory_pdf": "Factory copy (redacted)",
    "factory_sheet": "Factory line-item sheet", "report_csv": "Redaction report",
    "review_pdf": "Review copy",
}

DASH_COLS = ("SELECT id, project_name, subject, from_addr, status, reason, reason_code, "
             "failure, item_count, received_at, output_path, purged_at, resolved FROM runs "
             "ORDER BY id DESC LIMIT 500")
DASH_ONE = ("SELECT id, project_name, subject, from_addr, status, reason, reason_code, "
            "failure, item_count, received_at, output_path, purged_at FROM runs WHERE id = ?")


HIDDEN_FILE = "hidden_runs.txt"


def hidden_runs(settings) -> set[str]:
    """Run ids kept off the dashboard - our own test runs, mostly.

    Read fresh each time rather than cached: editing the file is meant to take
    effect immediately, without restarting the console.
    """
    try:
        text = (Path(settings.data_dir) / HIDDEN_FILE).read_text(encoding="utf-8")
    except OSError:
        return set()
    out = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


def _span_ok(received_at, span: str) -> bool:
    """Is this run inside the chosen window? Reckoned in IST, like the rest."""
    if span == "all":
        return True
    d = _ist_date(received_at)
    if d is None:
        return False
    today = (datetime.utcnow() + IST).date()
    if span == "today":
        return d == today
    try:
        n = int(span)
    except ValueError:
        return True
    return 0 <= (today - d).days < n


def _outcome(d: dict, leaked: bool) -> tuple[str, str, str]:
    """(key, label, one plain line) - no status codes, per Sunny's call."""
    st = d.get("status")
    if st == "failed":
        long_, _short = _halt(d)
        f = json.loads(d.get("failure") or "{}")
        cat = f.get("category", "")
        if cat == "redaction_flagged":
            why = long_ or (d.get("reason") or "")
            if ":" in why:
                why = why.split(":", 1)[1].strip()
            return "stopped", "Redaction review needed", why or "Redaction flagged issues that need a human check"
        why = long_ or (d.get("reason") or "")
        if ":" in why:
            why = why.split(":", 1)[1].strip()
        return "stopped", "Stopped", why or "Stopped before delivery"
    if st in QUIET:
        if (d.get("reason_code") or "") in NEEDS_FILES:
            return ("getfiles", "Specs not attached",
                    (d.get("reason")
                     or "The specs were not attached to the email."))
        return "notrfq", "Not an RFQ", (d.get("reason") or "Nothing to process")
    if leaked:
        return ("look", "Needs a look",
                "A name the redactor missed is readable on the factory copy.")
    n = d.get("item_count") or 0
    return "done", "Delivered", "%s delivered to Dropbox" % _n(n, "fixture")


def _reviewable(settings, d: dict) -> bool:
    """Is there anything for a person to actually look at? Needs the files."""
    rd = run_dir_of(settings, d["id"])
    if not rd.exists():
        return False
    return bool(_halt(d)[1]) or bool(_leak_review(rd))


REDACT_SUMMARY = re.compile(
    r"^(\d+)\s*/\s*(\d+)\s*page\(s\),\s*(\d+)\s*removal\(s\)", re.I)


def _say_redaction(summary: str) -> str:
    """What the redaction step did, without the redactor's own raw flag counts.

    It reports "67 leak / 86 over-redaction" on runs that are completely fine -
    those counters fire on nearly every run, which is exactly why the leak
    check was written. Keeping them here would contradict the banner above.
    """
    m = REDACT_SUMMARY.match(summary or "")
    if not m:
        return summary or ""
    done, total, removed = m.group(1), m.group(2), int(m.group(3))
    pages = "%s of %s pages" % (done, total) if done != total else _n(int(total), "page")
    return "%s cleaned, %s" % (pages, _n(removed, "removal"))


CODE_TAIL = re.compile(r"\s+\([a-z][a-z0-9]*(?:_[a-z0-9]+)+\)\s*$")


def _no_code(text: str) -> str:
    """Drop a trailing internal identifier, e.g. "... (redaction_flagged)"."""
    return CODE_TAIL.sub("", text or "").strip()


def _say_stop(settings, d: dict, lr: dict | None) -> str:
    """Why this run stopped, in words, counting each problem once."""
    rd = run_dir_of(settings, d["id"])
    if rd.exists():
        stop = next((f for f in _findings(rd, lr) if f.get("kind") == "stop"), None)
        if stop:
            pages = stop.get("pages") or []
            where = ""
            if pages:
                where = " on %s %s" % ("page" if len(pages) == 1 else "pages",
                                       ", ".join(str(p) for p in pages))
            return "%s%s. Nothing was sent to the factory." % (stop["title"], where)
    long_, _short = _halt(d)
    return _no_code(long_) or "Stopped before delivery"


def dash_rows(settings, db, span: str = "30", q: str = ""):
    """Rows grouped by day, the per-window counts, and what was left out."""
    ql = (q or "").strip().lower()
    counts = {k: 0 for k, _l in DASH_SPANS}
    groups: list[dict] = []
    byday: dict[str, list] = {}
    order: list[str] = []
    other = 0
    skip = hidden_runs(settings)
    for rec in db.all(DASH_COLS, ()):
        d = dict(rec)
        if d["id"] in skip:
            continue
        # Every RFQ email that arrived gets a row, skips included: a skip is
        # the outcome most likely to need a person, so hiding it was backwards.
        for k, _l in DASH_SPANS:
            if _span_ok(d.get("received_at"), k):
                counts[k] += 1
        if not _span_ok(d.get("received_at"), span):
            continue
        rd = run_dir_of(settings, d["id"])
        key, label, line = _outcome(d, bool(_leak_review(rd)) if rd.exists() else False)
        hay = " ".join(str(d.get(f) or "") for f in ("project_name", "subject", "from_addr"))
        if ql and ql not in hay.lower():
            continue
        when = _when(d.get("received_at"), short=True)
        day = when[:6].strip() or "Earlier"
        if day not in byday:
            byday[day] = []
            order.append(day)
        byday[day].append({
            "id": d["id"],
            "project": d.get("project_name") or d.get("subject") or d["id"],
            "fixtures": d.get("item_count") or 0,
            "time": when[-5:] if len(when) >= 5 else "",
            "outcome": key, "outcome_label": label, "line": line,
        })
    for day in order:
        groups.append({"day": day, "runs": byday[day]})
    return groups, counts, other


def dash_queue(settings, db):
    """Only the two cases that deserve a person, grouped the same way."""
    byday: dict[str, list] = {}
    order: list[str] = []
    n = 0
    skip = hidden_runs(settings)
    for rec in db.all(DASH_COLS, ()):
        d = dict(rec)
        if d["id"] in skip:
            continue
        if (d.get("status") in QUIET
                and (d.get("reason_code") or "") in NEEDS_FILES):
            # An RFQ whose specs were behind a link. There are no files to
            # inspect, so this one needs no run directory - what it needs is a
            # person to fetch the specs and forward them as attachments. Held
            # to the same 30 day window as the RFQ list; older links are dead.
            if d.get("resolved") or not _span_ok(d.get("received_at"), "30"):
                continue
            key, label, line = _outcome(d, False)
            when = _when(d.get("received_at"), short=True)
            day = when[:6].strip() or "Earlier"
            if day not in byday:
                byday[day] = []
                order.append(day)
            byday[day].append({
                "id": d["id"],
                "project": d.get("project_name") or d.get("subject") or d["id"],
                "fixtures": 0,
                "time": when[-5:] if len(when) >= 5 else "",
                "outcome": key, "outcome_label": label, "line": line,
            })
            n += 1
            if n >= 60:
                break
            continue
        rd = run_dir_of(settings, d["id"])
        if not rd.exists():
            continue
        if d.get("resolved"):
            continue          # someone has already dealt with it
        short = _halt(d)[1]
        lr = _leak_review(rd)
        if not short and not lr:
            continue
        key, label, line = _outcome(d, bool(lr))
        if key not in ("stopped", "look"):
            continue
        when = _when(d.get("received_at"), short=True)
        day = when[:6].strip() or "Earlier"
        if day not in byday:
            byday[day] = []
            order.append(day)
        byday[day].append({
            "id": d["id"],
            "project": d.get("project_name") or d.get("subject") or d["id"],
            "fixtures": d.get("item_count") or 0,
            "time": when[-5:] if len(when) >= 5 else "",
            "outcome": key, "outcome_label": label, "line": line,
        })
        n += 1
        if n >= 60:
            break
    return [{"day": day, "runs": byday[day]} for day in order], n


def _notify_truth(db, run_id: str, state: str, text: str) -> tuple[str, str]:
    """What actually happened to the alert, not merely that it was queued.

    The notify stage is marked ok the moment an alert is queued, so a run whose
    alert never left the building still read as fine on this page. The delivery
    outcome lives in the notifications table, so ask that instead.
    """
    rec = db.one("SELECT status, to_addr, attempts, error FROM notifications "
                 "WHERE run_id = ? ORDER BY id DESC LIMIT 1", (run_id,))
    if rec is None:
        return state, text
    n = dict(rec)
    st = (n.get("status") or "").lower()
    to = n.get("to_addr") or "the alert address"
    if st == "sent":
        return "ok", "Summary emailed to %s" % to
    if st == "failed":
        why = (n.get("error") or "").split(" - ")[0].strip() or "the send failed"
        return "failed", ("Not delivered to %s after %s attempt(s) - %s"
                          % (to, n.get("attempts") or 0, why))
    if st == "superseded":
        return state, text
    return state, "Queued for %s, not sent yet" % to


def alerts_health(db) -> dict | None:
    """One banner for a system-level fault: alerts reaching nobody.

    Whether the mail credential works is not a property of any single run, so it
    belongs at the top of the console once rather than as a flag on every RFQ.
    Counts the current unbroken run of failures, so it clears itself the moment
    one gets through.
    """
    rows = db.all("SELECT status, to_addr, error FROM notifications "
                  "ORDER BY id DESC LIMIT 80", ())
    live = [dict(r) for r in rows
            if (dict(r).get("status") or "") in ("failed", "sent", "pending")]
    if not live or (live[0].get("status") or "") != "failed":
        return None
    n = 0
    for r in live:
        if (r.get("status") or "") != "failed":
            break
        n += 1
    why = (live[0].get("error") or "").split(" - ")[0].strip().rstrip(".")
    return {"n": n, "to": live[0].get("to_addr") or "the alert address", "why": why}


def dash_detail(settings, db, run_id: str) -> dict | None:
    """Everything that happened to one RFQ, read from the record.

    Works for runs whose files were already cleared: the stages, the deliveries
    and the Dropbox paths all live in the database, so a month of history stays
    readable even though only the recent runs still have pages to open.
    """
    if run_id in hidden_runs(settings):
        return None
    rec = db.one(DASH_ONE, (run_id,))
    if rec is None:
        return None
    d = dict(rec)
    rd = run_dir_of(settings, run_id)
    lr = _leak_review(rd) if rd.exists() else None
    key, label, line = _outcome(d, bool(lr))
    if key == "stopped":
        line = _say_stop(settings, d, lr)

    seen = {}
    for row in db.all("SELECT stage, status, summary FROM stages WHERE run_id = ? "
                      "ORDER BY id", (run_id,)):
        r = dict(row)
        seen[r["stage"]] = r
    steps = []
    for k, lab in STEP_LABELS:
        r = seen.get(k)
        text = (r.get("summary") or "") if r else "not reached"
        if k == "redact" and r and (r.get("status") or "") == "ok":
            text = _say_redaction(text)
        else:
            text = _no_code(text)
        state = (r.get("status") or "none") if r else "none"
        if k == "notify" and r is not None:
            state, text = _notify_truth(db, run_id, state, text)
        steps.append({
            "label": lab,
            "state": state,
            "summary": text,
        })

    groups: dict[str, list] = {}
    for row in db.all("SELECT kind, dropbox_path FROM deliveries WHERE run_id = ? "
                      "ORDER BY id", (run_id,)):
        r = dict(row)
        name = (r.get("dropbox_path") or "").rstrip("/").rsplit("/", 1)[-1]
        groups.setdefault(r.get("kind") or "file", []).append(name)
    out = [{"label": DELIVERY_LABELS.get(k, k.replace("_", " ").capitalize()),
            "names": v} for k, v in groups.items()]

    inc: dict[str, int] = {}
    for row in db.all("SELECT label, kind FROM files WHERE run_id = ?", (run_id,)):
        r = dict(row)
        kk = (r.get("label") or r.get("kind") or "file").replace("_", " ")
        inc[kk] = inc.get(kk, 0) + 1

    return {
        "id": run_id,
        "project": d.get("project_name") or d.get("subject") or run_id,
        "sender": (d.get("from_addr") or "").replace("<", "(").replace(">", ")"),
        "when": _when(d.get("received_at")),
        "fixtures": d.get("item_count") or 0,
        "outcome": key, "outcome_label": label, "why": line,
        "steps": steps, "out": out,
        "incoming": sorted(inc.items(), key=lambda kv: -kv[1]),
        "dropbox": _dropbox_url(d.get("output_path")),
        "reviewable": _reviewable(settings, d),
    }

def build_router(app_state) -> APIRouter:
    settings = app_state.settings
    db = app_state.db
    templates = build_templates()
    root = settings.root_path
    router = APIRouter(prefix=root)

    def guard(tok: str) -> bool:
        # compare_digest, and a 404 rather than a 403: a wrong link should not
        # tell the caller that a right one exists.
        return secrets.compare_digest(tok, read_token(settings))

    def page(request, name, ctx):
        resp = templates.TemplateResponse(request, name, ctx)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Robots-Tag"] = "noindex, nofollow"
        return resp

    @router.get("/s/{tok}", response_class=HTMLResponse)
    def list_page(request: Request, tok: str, f: str = "all", r: str = "week"):
        if not guard(tok):
            return HTMLResponse("Not found.", status_code=404)
        # One console now, so the link already in circulation lands on it.
        return RedirectResponse(f"{root}/v/{read_review_token(settings)}",
                                status_code=303)
        if f not in {slug for slug, _l, _s in FILTERS}:
            f = "all"
        if r not in {k for k, _l in RANGES}:
            r = "week"
        rows, counts, label, span, stats = listing(settings, db, f, r)
        return page(request, "simple.html", {
            "request": request, "base": f"{root}/s/{tok}", "rows": rows,
            "counts": counts, "filters": FILTERS, "active": f, "label": label,
            "ranges": RANGES, "rng": r, "span": span, "stats": stats,
            "rlabel": next((l for k, l in RANGES if k == r), "This week"),
            "generated": _when(datetime.utcnow().isoformat()),
        })

    @router.get("/s/{tok}/{run_id}", response_class=HTMLResponse)
    def detail_page(request: Request, tok: str, run_id: str):
        if not guard(tok):
            return HTMLResponse("Not found.", status_code=404)
        r = detail(settings, db, run_id)
        if r is None:
            return HTMLResponse("Not found.", status_code=404)
        return page(request, "simple_detail.html", {
            "request": request, "base": f"{root}/s/{tok}", "r": r,
            "ranges": RANGES, "filters": FILTERS,
        })

    # ------------------------------------------------------------- review
    # Its own token: the /s/ pages stay status-only, these serve document
    # pages and can release a factory PDF.
    def rguard(tok: str) -> bool:
        return secrets.compare_digest(tok, read_review_token(settings))

    CANDIDATES = ("SELECT id, project_name, subject, received_at, failure, status "
                  "FROM runs ORDER BY id DESC LIMIT 200")

    @router.get("/v/{rtok}", response_class=HTMLResponse)
    def review_list(request: Request, rtok: str, nav: str = "rfqs",
                    span: str = "30", q: str = "", msg: str = "", err: str = "",
                    tab: str = ""):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        if tab == "redact":          # links sent out before the rework
            nav = "redact"
        if nav not in ("rfqs", "review", "redact"):
            nav = "rfqs"
        if span not in {k for k, _l in DASH_SPANS}:
            span = "30"

        groups, counts, other = dash_rows(settings, db, span, q)
        queue, n_review = dash_queue(settings, db)
        n_rfqs = counts["all"]
        ctx = {
            "request": request, "base": f"{root}/v/{rtok}", "root": root,
            "view": nav, "span": span, "q": q, "msg": msg, "err": err,
            "spans": [(k, l, counts[k]) for k, l in DASH_SPANS],
            "n_rfqs": n_rfqs, "n_review": n_review,
            "retention": f"{settings.retention_days:g}",
            "jobs": manual_list(settings), "maxmb": MANUAL_MAX_MB,
            "alerts": alerts_health(db),
        }
        if nav == "review":
            ctx.update({
                "title": "Review", "rows": queue,
                "subtitle": _n(n_review, "RFQ") + " waiting on a person"
                            if n_review else "Nothing waiting on a person",
                "empty_note": "Every RFQ went out without needing a human.",
            })
        elif nav == "redact":
            ctx.update({"title": "Redact a file", "rows": [],
                        "subtitle": "Upload, draw boxes, download", "empty_note": ""})
        else:
            shown = sum(len(g["runs"]) for g in groups)
            bits = [_n(shown, "RFQ")]
            if other:
                bits.append("%s not an RFQ" % other)
            ctx.update({
                "title": "RFQs", "rows": groups,
                "subtitle": " \u00b7 ".join(bits) + (f" \u00b7 matching \u201c{q}\u201d" if q else ""),
                "empty_note": "No RFQs arrived in this period."
                              if not q else "Nothing matches that search.",
            })
        return page(request, "simple_dash.html", ctx)

    @router.get("/v/{rtok}/tools")
    def tools_home(rtok: str):
        # The tool lives on the dashboard now. Kept so links already sent out
        # still land somewhere sensible.
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        return RedirectResponse(f"{root}/v/{rtok}?tab=redact", status_code=303)

    # ---------------------------------------------------------------- Ask (chatbot)
    def _chat_ctx(request, rtok, msg=""):
        from . import chat as chatmod
        _g, counts, _o = dash_rows(settings, db, "all", "")
        _q, n_review = dash_queue(settings, db)
        return {
            "request": request, "base": f"{root}/v/{rtok}", "root": root,
            "messages": [{"role": m["role"], "text": m["text"]} for m in chatmod.history(rtok)],
            "n_rfqs": counts["all"], "n_review": n_review, "msg": msg,
            "pending": chatmod.pending(rtok),
        }

    @router.get("/v/{rtok}/chat", response_class=HTMLResponse)
    def chat_page(request: Request, rtok: str, say: str = "", clear: str = "", msg: str = ""):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        from . import chat as chatmod
        if clear:
            chatmod.clear(rtok)
            return RedirectResponse(f"{root}/v/{rtok}/chat", status_code=303)
        if say.strip():
            # a suggestion chip was clicked -- treat it as a sent message
            chatmod.ask(settings, db, rtok, say)
            return RedirectResponse(f"{root}/v/{rtok}/chat", status_code=303)
        return page(request, "simple_chat.html", _chat_ctx(request, rtok))

    @router.post("/v/{rtok}/chat", response_class=HTMLResponse)
    def chat_send(request: Request, rtok: str, message: str = Form("")):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        from . import chat as chatmod
        if message.strip():
            chatmod.ask(settings, db, rtok, message)
        # PRG: redirect after post so a refresh does not resend
        return RedirectResponse(f"{root}/v/{rtok}/chat", status_code=303)

    @router.post("/v/{rtok}/chat/confirm", response_class=HTMLResponse)
    def chat_confirm(request: Request, rtok: str):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        from . import chat as chatmod
        chatmod.confirm(settings, db, rtok)   # runs the pending rerun, if any
        return RedirectResponse(f"{root}/v/{rtok}/chat", status_code=303)

    @router.post("/v/{rtok}/chat/cancel", response_class=HTMLResponse)
    def chat_cancel(request: Request, rtok: str):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        from . import chat as chatmod
        chatmod.cancel(rtok)
        return RedirectResponse(f"{root}/v/{rtok}/chat", status_code=303)

    @router.get("/v/{rtok}/{run_id}", response_class=HTMLResponse)
    def run_detail(request: Request, rtok: str, run_id: str, msg: str = ""):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        if not run_id.startswith("r20"):     # never shadow a named section
            return HTMLResponse("Not found.", status_code=404)
        r = dash_detail(settings, db, run_id)
        if r is None:
            return HTMLResponse("Not found.", status_code=404)
        _queue, n_review = dash_queue(settings, db)
        _g, counts, _o = dash_rows(settings, db, "all", "")
        return page(request, "simple_dash.html", {
            "request": request, "base": f"{root}/v/{rtok}", "root": root,
            "view": "detail", "r": r, "rows": [], "span": "30", "q": "",
            "msg": msg, "err": "", "spans": [],
            "alerts": alerts_health(db),
            "n_rfqs": counts["all"], "n_review": n_review,
            "retention": f"{settings.retention_days:g}",
            "jobs": [], "maxmb": MANUAL_MAX_MB,
            "title": "RFQs", "subtitle": "", "empty_note": "",
        })

    @router.get("/v/{rtok}/{run_id}/review", response_class=HTMLResponse)
    def review_page(request: Request, rtok: str, run_id: str, msg: str = ""):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        if not run_id.startswith("r20"):      # never shadow a named section
            return HTMLResponse("Not found.", status_code=404)
        rec = db.one(SELECT_ONE, (run_id,))
        if rec is None:
            return HTMLResponse("Not found.", status_code=404)
        d = dict(rec)
        rd = run_dir_of(settings, run_id)
        long_halt, _short = _halt(d)
        lr = _leak_review(rd)
        pages = _review_pages(rd, (lr or {}).get("pages"))
        by_page = _boxes(rd)
        dims = _page_dims(rd)
        for _pg in pages:
            _pg["boxes"] = by_page.get(_pg["n"], [])
            _d = dims.get(_pg["n"]) or {}
            _pg["ar"] = ("%s / %s" % (_d["w"], _d["h"])) if _d.get("w") and _d.get("h") else ""

        findings = _findings(rd, lr)
        r = {"id": run_id, "project": d.get("project_name") or "(no name)",
             "subject": d.get("subject") or "", "when": _when(d.get("received_at")),
             "halt": long_halt, "pages": pages,
             "leak": (lr or {}).get("summary") or "",
             "findings": findings,
             "delivered": bool(lr) and not long_halt,
             "can_act": bool(long_halt or lr)}
        return page(request, "simple_review.html",
                    {"request": request, "base": f"{root}/v/{rtok}", "r": r, "msg": msg,
                     "root": root, "jsv": asset_version(settings)})

    @router.get("/v/{rtok}/{run_id}/img/{which}/{n}.png")
    def review_img(rtok: str, run_id: str, which: str, n: int):
        if not rguard(rtok) or which not in ("review", "factory"):
            return Response("Not found.", status_code=404)
        p = render_page(run_dir_of(settings, run_id), which, n)
        if p is None:
            return Response("Not found.", status_code=404)
        return FileResponse(str(p), media_type="image/png",
                            headers={"Cache-Control": "private, max-age=600",
                                     "X-Robots-Tag": "noindex, nofollow"})

    @router.get("/v/{rtok}/{run_id}/pdf/{which}")
    def review_pdf(rtok: str, run_id: str, which: str):
        if not rguard(rtok) or which not in ("review", "factory"):
            return Response("Not found.", status_code=404)
        p = run_dir_of(settings, run_id) / "redaction" / ("%s.pdf" % which)
        if not p.exists():
            return Response("Not found.", status_code=404)
        return FileResponse(str(p), media_type="application/pdf",
                            headers={"Content-Disposition": 'inline; filename="%s.pdf"' % which,
                                     "Cache-Control": "no-store",
                                     "X-Robots-Tag": "noindex, nofollow"})

    def _back(rtok: str, run_id: str, msg: str):
        return RedirectResponse(f"{root}/v/{rtok}/{run_id}?msg={quote(msg)}", status_code=303)

    @router.post("/v/{rtok}/{run_id}/handled")
    def mark_handled(rtok: str, run_id: str, by: str = Form("")):
        """Clear a 'specs not attached' RFQ off the review queue.

        Nothing about the run itself changes. This only records that a person
        has dealt with it, so the queue keeps showing what is still open.
        """
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        rec = db.one(DASH_ONE, (run_id,))
        if rec is None:
            return Response("Not found.", status_code=404)
        d = dict(rec)
        if (d.get("status") not in QUIET
                or (d.get("reason_code") or "") not in NEEDS_FILES):
            return _back(rtok, run_id, "There is nothing to clear on this run.")
        who = (by or "").strip()[:60] or "an unnamed reviewer"
        db.update_run(run_id, resolved=1)
        db.add_event(run_id, "Marked as handled by %s; the specs behind the link were "
                             "collected outside the pipeline." % who,
                     stage="decide", level="warn")
        return _back(rtok, run_id, "Cleared off the review queue by %s." % who)

    @router.post("/v/{rtok}/{run_id}/approve")
    def review_approve(rtok: str, run_id: str, by: str = Form(""), note: str = Form("")):
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        d = db.one(SELECT_ONE, (run_id,))
        if d is None:
            return Response("Not found.", status_code=404)
        long_halt, _s = _halt(dict(d))
        if not long_halt:
            return _back(rtok, run_id, "This run is not waiting on a redaction decision.")
        who = (by or "").strip()[:60] or "an unnamed reviewer"
        rd = run_dir_of(settings, run_id)
        pages = [p["n"] for p in _review_pages(rd)]
        payload = {"approved": True, "by": who, "at": datetime.utcnow().isoformat(timespec="seconds"),
                   "note": (note or "").strip()[:200], "pages": pages}
        try:
            (rd / "review").mkdir(parents=True, exist_ok=True)
            (rd / "review" / "redaction_approval.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            return _back(rtok, run_id, "Could not record the approval: %s" % exc)
        db.add_event(run_id, "Redaction approved by %s%s; picture-box rule cleared for this run "
                             "and the run re-queued." % (who, (" - " + payload["note"]) if payload["note"] else ""),
                     stage="redact", level="warn")
        try:
            from .worker import rerun_from_failed
            stage = rerun_from_failed(settings, db, run_id)
        except Exception as exc:
            return _back(rtok, run_id, "Approval saved, but the re-queue failed: %s" % exc)
        if app_state.worker:
            app_state.worker.wake()
        return _back(rtok, run_id, "Approved by %s. The run was re-queued from the %s stage and will "
                                   "carry on from there." % (who, stage))

    @router.post("/v/{rtok}/{run_id}/unredact")
    def review_unredact(rtok: str, run_id: str, by: str = Form(""), note: str = Form(""),
                        unredact: list[str] = Form(default=[]), drawn: str = Form("")):
        """Drop the ticked boxes and run redaction again.

        The chosen ids are resolved back to their rectangles here rather than
        trusted from the browser, so a tampered form can only ever name a box
        this run really has.
        """
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        d = db.one(SELECT_ONE, (run_id,))
        if d is None:
            return Response("Not found.", status_code=404)
        long_halt, _s = _halt(dict(d))
        if not long_halt:
            return _back(rtok, run_id, "This run is not waiting on a redaction decision.")
        drawn_regions = []
        if drawn:
            try:
                for _r in json.loads(drawn) or []:
                    if not isinstance(_r, dict):
                        continue
                    _p = int(_r.get("page", 0))
                    _v = [float(_r.get(k, -1)) for k in ("x0", "y0", "x1", "y1")]
                    if _p > 0 and all(0.0 <= v <= 1.0 for v in _v) and _v[2] > _v[0] and _v[3] > _v[1]:
                        drawn_regions.append({"page": _p, "x0": _v[0], "y0": _v[1],
                                              "x1": _v[2], "y1": _v[3],
                                              "label": "drawn by a reviewer"})
            except (ValueError, TypeError):
                drawn_regions = []
        if not unredact and not drawn_regions:
            return _back(rtok, run_id, "Nothing was ticked, so nothing changed. "
                                       "Click a box to leave it unredacted, or drag over "
                                       "something to redact it.")
        who = (by or "").strip()[:60] or "an unnamed reviewer"
        rd = run_dir_of(settings, run_id)

        known = {b["id"]: b for bs in _boxes(rd).values() for b in bs}
        chosen = [known[i] for i in unredact if i in known]
        if not chosen and not drawn_regions:
            return _back(rtok, run_id, "Those boxes are not on this run any more. Reload and try again.")

        pad = 0.002
        regions = [{"page": b["page"],
                    "x0": max(0.0, b["nx"][0] - pad), "y0": max(0.0, b["nx"][1] - pad),
                    "x1": min(1.0, b["nx"][2] + pad), "y1": min(1.0, b["nx"][3] + pad)}
                   for b in chosen]
        payload = {"by": who, "at": datetime.utcnow().isoformat(timespec="seconds"),
                   "note": (note or "").strip()[:200],
                   "boxes": [{"id": b["id"], "page": b["page"], "label": b["label"],
                              "identity": b["identity"]} for b in chosen],
                   "regions": regions}
        try:
            (rd / "review").mkdir(parents=True, exist_ok=True)
            (rd / "review" / "redaction_suppress.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8")
            if drawn_regions:
                (rd / "review" / "redaction_add.json").write_text(json.dumps(
                    {"by": who, "at": payload["at"], "regions": drawn_regions}, indent=2),
                    encoding="utf-8")
            # the rerun re-checks and rewrites this if it still applies
            _old = rd / "review" / "leak_review.json"
            if _old.exists():
                _old.unlink()
            # the guard must not stop it a second time for the box we just removed
            (rd / "review" / "redaction_approval.json").write_text(json.dumps(
                {"approved": True, "by": who,
                 "at": payload["at"],
                 "note": "removed %d box(es) and re-ran redaction" % len(chosen),
                 "pages": sorted({b["page"] for b in chosen})}, indent=2), encoding="utf-8")
        except OSError as exc:
            return _back(rtok, run_id, "Could not record the decision: %s" % exc)

        names = ", ".join(b["label"] for b in chosen[:4]) or "none"
        db.add_event(run_id, "Reviewer %s changed the redaction: %d box(es) left alone (%s%s), "
                             "%d box(es) drawn to redact. Redaction will run again." % (
                                 who, len(chosen), names, "..." if len(chosen) > 4 else "",
                                 len(drawn_regions)),
                     stage="redact", level="warn")
        try:
            from .worker import rerun_from_failed
            stage = rerun_from_failed(settings, db, run_id)
        except Exception as exc:
            return _back(rtok, run_id, "Decision saved, but the re-queue failed: %s" % exc)
        if app_state.worker:
            app_state.worker.wake()
        return _back(rtok, run_id,
                     "Saved: %d box(es) will not be redacted, %d box(es) you drew will be. "
                     "Redaction is running again from the %s stage and the run carries on by "
                     "itself. Reload in a few minutes to see the new result."
                     % (len(chosen), len(drawn_regions), stage))

    # ------------------------------------------- redact a file by hand
    # Separate from the pipeline: nothing here reads a run or writes Dropbox.
    @router.post("/v/{rtok}/tools/upload")
    async def tools_upload(rtok: str, pdf: UploadFile = File(...)):
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        name = Path(pdf.filename or "document.pdf").name
        if not name.lower().endswith(".pdf"):
            return RedirectResponse(f"{root}/v/{rtok}?tab=redact&err=" +
                                    quote("That is not a PDF."), status_code=303)
        data = await pdf.read()
        if not data:
            return RedirectResponse(f"{root}/v/{rtok}?tab=redact&err=" +
                                    quote("That file was empty."), status_code=303)
        if len(data) > MANUAL_MAX_MB * 1024 * 1024:
            return RedirectResponse(f"{root}/v/{rtok}?tab=redact&err=" + quote(
                "That file is larger than %d MB." % MANUAL_MAX_MB), status_code=303)
        jid = secrets.token_hex(6)
        base = manual_root(settings) / jid
        try:
            base.mkdir(parents=True, exist_ok=True)
            (base / "input.pdf").write_bytes(data)
            import fitz
            doc = fitz.open(str(base / "input.pdf"))
            pages = doc.page_count
            sizes = {}
            for i in range(pages):
                r = doc.load_page(i).rect
                sizes[str(i + 1)] = [round(r.width, 1), round(r.height, 1)]
            doc.close()
        except Exception as exc:
            return RedirectResponse(f"{root}/v/{rtok}?tab=redact&err=" + quote(
                "That PDF could not be opened (%s)." % type(exc).__name__), status_code=303)
        (base / "meta.json").write_text(json.dumps(
            {"name": name[:120], "at": datetime.utcnow().isoformat(timespec="seconds"),
             "pages": pages, "sizes": sizes, "applied": False, "boxes": 0, "by": ""},
            indent=2), encoding="utf-8")
        return RedirectResponse(f"{root}/v/{rtok}/tools/{jid}", status_code=303)

    @router.get("/v/{rtok}/tools/{jid}", response_class=HTMLResponse)
    def tools_edit(request: Request, rtok: str, jid: str, msg: str = ""):
        if not rguard(rtok):
            return HTMLResponse("Not found.", status_code=404)
        m = manual_meta(settings, jid)
        if not m:
            return HTMLResponse("Not found.", status_code=404)
        m["when"] = _when(m.get("at"))
        ar = {}
        for k, v in (m.get("sizes") or {}).items():
            try:
                ar[int(k)] = "%s / %s" % (v[0], v[1])
            except (TypeError, ValueError, IndexError):
                continue
        return page(request, "manual_edit.html",
                    {"request": request, "base": f"{root}/v/{rtok}", "root": root,
                     "j": m, "pages": list(range(1, int(m.get("pages") or 0) + 1)),
                     "ar": ar, "msg": msg, "jsv": asset_version(settings)})

    @router.get("/v/{rtok}/tools/{jid}/img/{n}.png")
    def tools_img(rtok: str, jid: str, n: int):
        if not rguard(rtok) or not manual_meta(settings, jid):
            return Response("Not found.", status_code=404)
        p = manual_page_png(settings, jid, n)
        if p is None:
            return Response("Not found.", status_code=404)
        return FileResponse(str(p), media_type="image/png",
                            headers={"Cache-Control": "private, max-age=600",
                                     "X-Robots-Tag": "noindex, nofollow"})

    @router.post("/v/{rtok}/tools/{jid}/apply")
    def tools_apply(rtok: str, jid: str, drawn: str = Form(""), by: str = Form("")):
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        m = manual_meta(settings, jid)
        if not m:
            return Response("Not found.", status_code=404)
        back = f"{root}/v/{rtok}/tools/{jid}"
        try:
            regions = [r for r in (json.loads(drawn) or []) if isinstance(r, dict)]
        except (ValueError, TypeError):
            regions = []
        if not regions:
            return RedirectResponse(back + "?msg=" + quote(
                "Nothing was drawn, so nothing changed."), status_code=303)
        n, err = manual_apply(settings, jid, regions)
        if err:
            return RedirectResponse(back + "?msg=" + quote("Could not redact: " + err),
                                    status_code=303)
        m.pop("id", None)
        m.update(applied=True, boxes=n, by=(by or "").strip()[:60],
                 applied_at=datetime.utcnow().isoformat(timespec="seconds"))
        (manual_root(settings) / jid / "meta.json").write_text(
            json.dumps(m, indent=2), encoding="utf-8")
        return RedirectResponse(f"{root}/v/{rtok}/tools/{jid}/download", status_code=303)

    @router.get("/v/{rtok}/tools/{jid}/download")
    def tools_download(rtok: str, jid: str):
        if not rguard(rtok):
            return Response("Not found.", status_code=404)
        m = manual_meta(settings, jid)
        if not m:
            return Response("Not found.", status_code=404)
        out = manual_root(settings) / jid / "output.pdf"
        if not out.exists():
            return Response("Not redacted yet.", status_code=404)
        stem = Path(m.get("name") or "document.pdf").stem[:90]
        return FileResponse(str(out), media_type="application/pdf",
                            filename="%s REDACTED.pdf" % stem,
                            headers={"Cache-Control": "no-store",
                                     "X-Robots-Tag": "noindex, nofollow"})

    return router
