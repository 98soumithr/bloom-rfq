"""Stage 7 — redact: ONE redactor job with every processed spec PDF of the email.

* Inputs get unique, safe names (01_<stem>.pdf …): the multipart route overwrites duplicates.
* Each PDF is opened first; unreadable ones are held out and flagged. No readable PDF -> fail.
* Body-only RFQs: a one-page spec PDF per body item is generated here and redacted too.
* Heavy packages (a PDF > 25 MB, > 60 pages in total, or a page > 40 MP) send `safe_mode=true`.
  The live route ignores undeclared form fields, so this is harmless until the server uses it.
* Poll every REDACTOR_POLL_S with budget max(REDACTOR_MIN_BUDGET_S, REDACTOR_PER_PAGE_S x pages)
  once running (plus a queue allowance). "Unknown job" / "restarted" -> resubmit once.
* Done: download factory, review, report, result; DELETE ?keep_result=false.
* Hard fail when pages_in != pages sent, a not_verified flag says "Treat this file as NOT
  redacted", `errors` mentions ANTHROPIC_API_KEY, or an over_redaction finding reports a box
  painted over PICTURE content. A black rectangle where the product should be is not a
  deliverable factory PDF (SYNDICATE, 16 Oct 2026: the product photo on a generated body-spec
  page, painted at 4% of the page). The factory SHEET already refuses to ship with a party name
  in it (combine.leak_check -> redaction_flagged); this is the same gate for the PDF.
* The rest of the scorecard and flags stay informational, and `leak` deliberately so: measured
  across all 49 stored runs there are 861 leak findings in 48 of them, they carry only
  severity/page/detail/where with no confidence or entity id to filter by, and most name ordinary
  words rather than parties ("vendor_rep: FEDERAL", "design_firm: FLOOR", "client_hotel_owner:
  chicago", "Kelvin"). Gating on them would stop ~98% of runs. Raising their precision is the
  prerequisite for gating, not a toggle here.
"""
from __future__ import annotations

import io
import json
import re
import uuid
import urllib.request

from PIL import Image

import time
from pathlib import Path, PurePosixPath

from ..clients.extraction import looks_like_oom, looks_like_restart
from ..clients.redactor import DOWNLOADS, RedactorClient
from ..failures import StageFailure
from .bodyspec import (folder_name_for, item_fields, jpeg_bytes, match_photos_by_vision, photo_belongs,
                       render_spec_pdf, to_jpeg)
from .context import RunContext, elapsed_ms
from .jobs import PollBudget, poll_job
from .project_name import dropbox_safe

PROGRESS = "redact"
NOT_REDACTED = "treat this file as not redacted"
# 27 Oct 2026: empty on purpose. This used to hold "material_supplier",
# matching a redactor policy that kept supplier names on the page. That policy
# was reversed on 17 Oct (policy.py: "the factory never needs a supplier name
# to source a part") but this was not, so supplier names were being stripped
# from the factory PDF and left in the factory SHEET beside it. Anything the
# redactor removes from the page is now also scrubbed from the sheet.
KEEP_ENTITY_TYPES: set[str] = set()


def _upload_name(i: int, name: str) -> str:
    stem = PurePosixPath(name).stem
    safe = "".join(c if (c.isalnum() or c in " ._-()") else "_" for c in stem).strip(" .") or "file"
    return f"{i:02d}_{safe[:90]}.pdf"


def open_pdf(path: Path) -> tuple[int, str | None]:
    """(pages, problem). Opens with pdfium, the same check preflight uses; never raises."""
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:  # noqa: BLE001 - pdfium raises its own error types
        msg = str(exc)
        return 0, ("password-protected" if "password" in msg.lower() else f"cannot be opened ({msg[:120]})")
    try:
        n = len(pdf)
    finally:
        pdf.close()
    return (n, None) if n > 0 else (0, "has no pages")


def prepare_docs(ctx: RunContext) -> list[dict]:
    """The documents that go into the one redaction job, in order."""
    decision = ctx.load_output("decide") or {}
    files = {f["id"]: f for f in ctx.db.run_files(ctx.run_id)}
    docs: list[dict] = []
    for fid in decision.get("process_files", []):
        f = files.get(fid)
        if not f:
            continue
        path = ctx.run_dir / f["rel_path"]
        docs.append({"key": f"f{fid}", "source": "attachment", "file_id": fid, "name": f["name"],
                     "path": f["rel_path"], "bytes": path.stat().st_size if path.exists() else 0,
                     "max_mp": f["max_mp"] or 0.0})
    if not docs:
        docs = generate_body_docs(ctx)
    for i, d in enumerate(docs, 1):
        d["upload_name"] = _upload_name(i, d["name"])
        pages, problem = open_pdf(ctx.run_dir / d["path"])
        d.update(pages=pages, readable=problem is None, problem=problem)
    return docs


def generate_body_docs(ctx: RunContext) -> list[dict]:
    body = ctx.load_output("analyze_body") or {}
    fixtures = body.get("fixtures") or []
    files = ctx.db.run_files(ctx.run_id)
    gen_dir = ctx.run_dir / "generated"
    docs = []
    used: set[str] = set()
    items = [item_fields(fx, i) for i, fx in enumerate(fixtures, 1)]
    assign = assign_body_photos(ctx, files, items)
    gen_dir.mkdir(parents=True, exist_ok=True)

    def jpg(p: dict) -> str | None:
        try:
            return ctx.rel(to_jpeg(ctx.run_dir / p["rel_path"], gen_dir / f"photo_{p['id']}.jpg"))
        except Exception as exc:  # noqa: BLE001 - a broken photo must not stop the run
            ctx.log(f"Photo {p['name']!r} could not be converted ({exc}); not used", stage="redact", level="warn")
            return None

    ref_jpgs = [j for j in (jpg(p) for p in assign["reference"]) if j]
    for i, fields in enumerate(items, 1):
        folder = dropbox_safe(folder_name_for(fields, i, used), f"ITEM {i}")
        n = 2
        base = folder
        while folder.upper() in used:
            folder = f"{base} ({n})"
            n += 1
        used.add(folder.upper())
        mine = assign["items"][i - 1]
        _spec_ids = assign.get("spec_ids") or set()
        spec_jpgs = [j for j in (jpg(p) for p in mine if p["id"] in _spec_ids) if j]
        jpgs = [j for j in (jpg(p) for p in mine if p["id"] not in _spec_ids) if j]
        title = fields.get("code") or fields.get("name") or f"Item {i}"
        _first = (jpgs or spec_jpgs)
        pdf = render_spec_pdf(fields, title, gen_dir / f"item_{i:02d}.pdf",
                              ctx.run_dir / _first[0] if _first else None)
        docs.append({"key": f"g{i}", "source": "generated", "file_id": None, "name": f"{folder}.pdf",
                     "path": ctx.rel(pdf), "bytes": pdf.stat().st_size, "max_mp": 0.0, "folder": folder,
                     "item": fields, "photos": jpgs, "photo_names": [p["name"] for p in mine],
                     "ref_photos": ref_jpgs, "spec_photos": spec_jpgs,
                     "photo_match": {p["name"]: assign["method"].get(p["id"]) for p in mine}})
    if assign["reference"]:
        ctx.log(f"{len(assign['reference'])} photo(s) could not be matched to one item; copied into every item "
                "folder as REFERENCE: " + ", ".join(p["name"] for p in assign["reference"][:5]),
                stage="redact", level="warn")
    ctx.log(f"Body-only RFQ: generated {len(docs)} one-page spec PDF(s) from the email body", stage="redact")
    return docs


VISION_MAX_IMAGES = 12
VISION_MIN_CONFIDENCE = 0.6


def _label(f) -> str:
    return (f["label_override"] or f["label"] or "").lower()


def _is_image(f) -> bool:
    return (f["kind"] or "") == "image" or (f["mime"] or "").startswith("image/")


SPEC_WORDS = ("overall", "canopy", "shade", "materials", "finishes", "lamping",
              "voltage", "dimension", "mounting", "wattage", "lumens", "socket",
              "description", "project/type", "item#", "fixture", "hardwired")


def _code_norm(s: str) -> str:
    """Fold a code for comparison. OCR reads D1A as 'DIA' and 0 as 'O'."""
    s = re.sub(r"[^A-Za-z0-9]", "", (s or "").upper())
    return s.replace("I", "1").replace("L", "1").replace("O", "0")


def ocr_image_text(ctx, path) -> str:
    """The text printed inside an email image, via the OCR service.

    Upscaled 4x first: at native size the glyphs are too small and the codes
    come back wrong or not at all. On 30 InGold the raw 414x399 image yielded
    D1A but lost D1B; at 4x both read cleanly.
    """
    try:
        im = Image.open(path).convert("L")
        im = im.resize((im.width * 4, im.height * 4), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="img.png"\r\nContent-Type: image/png\r\n\r\n').encode()
        body += buf.getvalue() + f"\r\n--{b}--\r\n".encode()
        req = urllib.request.Request(ctx.settings.redactor_url + "/ocr",
                                     data=body, method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={b}")
        with urllib.request.urlopen(req, timeout=90) as r:
            return (json.loads(r.read().decode()) or {}).get("text") or ""
    except Exception as exc:  # noqa: BLE001 - OCR is an aid; vision still runs
        ctx.log(f"Could not OCR {getattr(path, 'name', path)!r} ({exc}); "
                f"falling back to the vision check", stage="redact", level="warn")
        return ""


def attribute_by_ocr(ctx, candidates: list, items: list[dict]) -> tuple[dict, set]:
    """Place each image by the text printed in it. Returns (hits, logo_ids).

    10 Oct 2026 (30 InGold): a 414x399 image holding the D1A and D1B spec table
    was labelled 'noise / signature' on its pixel size alone, then dropped with
    no log line because the REFERENCE fallback only applied to images already
    labelled 'photo'. Nothing had ever read it. Every code, dimension and
    finish is printed inside the image, so the image itself can say where it
    belongs -- deterministically, and before any model is asked.
    """
    hits: dict = {}
    logo_ids: set = set()
    codes = [(i, _code_norm(f.get("code") or "")) for i, f in enumerate(items)]
    for p in candidates:
        text = ocr_image_text(ctx, ctx.run_dir / p["rel_path"])
        words = text.split()
        if not words:
            continue
        nt, low = _code_norm(text), text.lower()
        matched = [i for i, c in codes if c and len(c) >= 2 and c in nt]
        spec_hits = sum(1 for w in SPEC_WORDS if w in low)
        if matched:
            hits[p["id"]] = matched
            names = ", ".join(str(items[i].get("code") or "?") for i in matched)
            ctx.log(f"Image {p['name']!r}: read {len(words)} word(s) and found item "
                    f"code(s) {names}", stage="redact")
        elif spec_hits < 2 and len(words) <= 8:
            logo_ids.add(p["id"])
            ctx.log(f"Image {p['name']!r}: only {len(words)} word(s) of text "
                    f"({' '.join(words)[:60]!r}) and no specification wording - "
                    f"treated as a logo or signature, not used",
                    stage="redact", level="warn")
        else:
            ctx.log(f"Image {p['name']!r}: read {len(words)} word(s) but no item code "
                    f"matched ({spec_hits} specification term(s)); left for the "
                    f"vision check", stage="redact")
    return hits, logo_ids


def body_photo_candidates(files: list) -> tuple[list, list]:
    """Images worth showing the vision check in a body-only RFQ, as (labelled photos, other images).

    Decision 3 Oct 2026 (Four Seasons): the classifier labelled the Bloom logo "photo" and the two real
    lamp thumbnails (150x188, 86x152) "noise", so the "photo" label alone cannot be trusted. Every inline
    image that could be a product picture is checked; tiny icons (under 60 px or 3 KB), long thin banners
    and byte-identical repeats (the same signature in each quoted reply) are skipped."""
    seen: set[str] = set()
    labelled, others = [], []
    for f in files:
        if f["held"] or not f["rel_path"] or not _is_image(f):
            continue
        sha = f["sha256"] or f"id{f['id']}"
        if sha in seen:
            continue
        w, h, size = f["width"] or 0, f["height"] or 0, f["size"] or 0
        if _label(f) == "photo":
            seen.add(sha)
            labelled.append(f)
            continue
        if size < 3000 or (w and h and (min(w, h) < 60 or max(w, h) / min(w, h) > 4)):
            continue
        seen.add(sha)
        others.append(f)
    return labelled, others


def assign_body_photos(ctx: RunContext, files: list, items: list[dict]) -> dict:
    """Decision 3 Oct 2026 — which email image goes in which item folder for a body-only RFQ.

    1. A file name that carries the item code.
    2. A vision check of every candidate image (labelled photos and other reasonable inline images)
       against the item names. A match goes to that item; an image the check says shows none of the
       items is dropped only when classify did not label it a photo (logo, signature, banner);
       a labelled photo the check rejects becomes a REFERENCE instead of vanishing.
    3. Only when the vision check could not run: labelled photos go to the only item, or in email order
       when the counts are equal, or else become REFERENCE photos in every item folder. Unlabelled images
       are not used without the vision check.
    A labelled photo the check is unsure about (confidence < 0.6) becomes a REFERENCE photo."""
    labelled, others = body_photo_candidates(files)
    per_item: list[list] = [[] for _ in items]
    method: dict[int, str] = {}
    left = []
    for p in labelled + others:
        code_hit = next((i for i, f in enumerate(items) if f.get("code") and len(items) > 1
                         and photo_belongs(p["name"], f, len(items))), None)
        if code_hit is None:
            left.append(p)
        else:
            per_item[code_hit].append(p)
            method[p["id"]] = "name"
    labelled_ids = {p["id"] for p in labelled}

    # 10 Oct 2026 (30 InGold): read the images before asking a model about
    # them. A code printed in the image is the strongest evidence there is,
    # and it costs one local OCR call.
    spec_ids: set = set()
    if left and items:
        ocr_hits, ocr_logos = attribute_by_ocr(ctx, left, items)
        rest = []
        for p in left:
            if p["id"] in ocr_hits:
                for i in ocr_hits[p["id"]]:
                    per_item[i].append(p)
                method[p["id"]] = "ocr"
                spec_ids.add(p["id"])
            elif p["id"] not in ocr_logos:
                rest.append(p)
        left = rest

    verdicts = None
    if left and items:
        sample = []
        for p in left[:VISION_MAX_IMAGES]:
            try:
                sample.append((p["id"], jpeg_bytes(ctx.run_dir / p["rel_path"])))
            except Exception:  # noqa: BLE001 - unreadable image: not shown to the check
                continue
        verdicts = match_photos_by_vision(ctx.settings, sample, items) if sample else {}
    reference = []
    if verdicts is not None:
        for p in left:
            v = verdicts.get(p["id"])
            if v and v["item"] >= 0 and v["confidence"] >= VISION_MIN_CONFIDENCE:
                per_item[v["item"]].append(p)
                method[p["id"]] = "vision"
                ctx.log(f"Image {p['name']!r} ({v['what'] or 'no description'}) matched to "
                        f"{items[v['item']].get('name')!r} by vision ({v['confidence']:.2f})", stage="redact")
            elif v and v["item"] < 0:
                if p["id"] in labelled_ids:
                    # 16 Oct 2026 (SYNDICATE MULTI FAMILY): classify already strips logos and
                    # signature strips, so a LABELLED photo the vision check rejects is the
                    # ambiguous case, not junk. Park it as a REFERENCE; dropping it is how
                    # Lobby Pendants shipped with no picture.
                    reference.append(p)
                    ctx.log(f"Image {p['name']!r} was labelled a photo but the vision check says it shows none "
                            f"of the items ({v['what'] or 'no description'}); kept as a REFERENCE photo",
                            stage="redact", level="warn")
            else:
                # Labelled or not, an image the check could not place becomes a
                # REFERENCE rather than vanishing: silent loss is what cost
                # 30 InGold its spec table.
                reference.append(p)
                if p["id"] not in labelled_ids:
                    ctx.log(f"Image {p['name']!r} could not be placed by OCR or vision; "
                            f"copied into every item folder as REFERENCE",
                            stage="redact", level="warn")
        # 16 Oct 2026 (SYNDICATE MULTI FAMILY): one photo left over and exactly one item
        # without a picture means the leftover belongs to it. The no-vision path below has
        # always done this ("by email order"); it never ran when the vision check worked.
        # Deliberately narrow: two or more of either and we do not guess.
        spare = [p for p in reference if p["id"] in labelled_ids]
        empty = [i for i, ps in enumerate(per_item) if not ps]
        if len(spare) == 1 and len(empty) == 1:
            p, i = spare[0], empty[0]
            per_item[i].append(p)
            method[p["id"]] = "elimination"
            reference = [r for r in reference if r["id"] != p["id"]]
            ctx.log(f"Image {p['name']!r} is the only photo left and "
                    f"{items[i].get('name')!r} is the only item without one; matched by elimination",
                    stage="redact")
        return {"items": per_item, "reference": reference, "method": method,
                "vision": True, "spec_ids": spec_ids}
    ctx.log("The vision check for email images could not run; only images labelled 'photo' are used",
            stage="redact", level="warn")
    left = [p for p in left if p["id"] in labelled_ids]
    empty = [i for i, ps in enumerate(per_item) if not ps]
    if left and len(items) == 1:
        per_item[0].extend(left)
        method.update({p["id"]: "only item" for p in left})
    elif left and len(left) == len(empty):
        for p, i in zip(left, empty):
            per_item[i].append(p)
            method[p["id"]] = "order"
            ctx.log(f"Image {p['name']!r} matched to {items[i].get('name')!r} by email order", stage="redact")
    else:
        reference = left
    return {"items": per_item, "reference": reference, "method": method,
            "vision": False, "spec_ids": spec_ids}


def heavy_package(docs: list[dict], s) -> list[str]:
    reasons = []
    for d in docs:
        if d["bytes"] > s.safe_mode_bytes:
            reasons.append(f"{d['name']} is {d['bytes'] / 1e6:,.0f} MB (> {s.safe_mode_bytes / 1e6:,.0f} MB)")
        if (d.get("max_mp") or 0) > s.safe_mode_mp:
            reasons.append(f"{d['name']} has a {d['max_mp']:,.0f} MP page (> {s.safe_mode_mp:,.0f} MP)")
    total = sum(d["pages"] for d in docs)
    if total > s.safe_mode_pages:
        reasons.append(f"{total} pages in total (> {s.safe_mode_pages})")
    return reasons


def page_map(docs: list[dict]) -> list[dict]:
    """Merged-document page ranges per input (the redactor merges in request order)."""
    out, first = [], 1
    for d in docs:
        out.append({"key": d["key"], "name": d["name"], "first": first, "last": first + d["pages"] - 1})
        first += d["pages"]
    return out


def annotate_flags(flags: list[dict], pmap: list[dict]) -> list[dict]:
    out = []
    for f in flags or []:
        page = f.get("page") or 0
        where = "whole package" if not page else next(
            (f"{m['name']} p.{page - m['first'] + 1}" for m in pmap if m["first"] <= page <= m["last"]), f"page {page}")
        out.append({**f, "where": where})
    return out


def failure_for(error: str, job_id: str) -> StageFailure:
    e = (error or "").lower()
    if "no readable pdf" in e:
        return StageFailure("unreadable_input", f"The redaction service could not open any input: {error[:300]}",
                            tried=[f"Ran redaction job {job_id}"])
    if "decompressionbomb" in e:
        return StageFailure("file_too_heavy", f"A page is too large for the redaction service: {error[:300]}",
                            tried=[f"Ran redaction job {job_id}"])
    if looks_like_oom(error):
        return StageFailure("out_of_memory", f"The redaction service ran out of memory: {error[:300]}",
                            tried=[f"Ran redaction job {job_id}"])
    return StageFailure("configuration", f"Redaction job {job_id} failed: {error[:300]}",
                        tried=[f"Ran redaction job {job_id}"],
                        suggestion="Open the redaction service logs for the traceback, then 'Rerun from failed stage'.")


# An over-redaction finding the service raises against its OWN output when a
# box landed on picture rather than text. Precise enough to gate on; see the
# module docstring for the measurement, and for why `leak` is not.
PICTURE_BOX = re.compile(r"a \d+% box over picture content", re.I)

# 26 Oct 2026: a reviewer may clear the picture-box rule for ONE run from the
# review page. Written there, read here, never global -- every other run still
# meets the full guard.
APPROVAL = "review/redaction_approval.json"
SUPPRESS = "review/redaction_suppress.json"
ADDITIONS = "review/redaction_add.json"


def read_additions(ctx) -> list[dict]:
    """Regions a reviewer drew by hand, to be painted on the next submission."""
    try:
        p = Path(ctx.run_dir) / ADDITIONS
        if not p.exists():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = d.get("regions") if isinstance(d, dict) else d
        return [r for r in (rows or []) if isinstance(r, dict) and "page" in r]
    except (OSError, ValueError):
        return []


def read_suppress(ctx) -> list[dict]:
    """Regions a reviewer marked "do not redact", for the next submission.

    Each is {"page": int, "x0","y0","x1","y1": 0-1}. Returned empty on any
    problem: losing a suppression leaves a box painted, which is the safe
    direction to fail in.
    """
    try:
        p = Path(ctx.run_dir) / SUPPRESS
        if not p.exists():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = d.get("regions") if isinstance(d, dict) else d
        return [r for r in (rows or []) if isinstance(r, dict) and "page" in r]
    except (OSError, ValueError):
        return []


def read_approval(ctx) -> dict | None:
    """The human decision to ship this run's factory PDF despite a picture box.

    Returns {"by", "at", "note", "pages"} or None. A malformed or missing file
    is treated as no approval: the guard stays on when in doubt.
    """
    try:
        p = Path(ctx.run_dir) / APPROVAL
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and d.get("approved") else None
    except (OSError, ValueError):
        return None


def evaluate(result: dict, expected_pages: int, fatal_unverified: bool,
             fatal_picture: bool = True) -> tuple[StageFailure | None, list[str]]:
    """The four hard-fail rules. Returns (failure or None, rules downgraded to informational)."""
    downgraded: list[str] = []
    pages_in = result.get("pages_in")
    if pages_in != expected_pages:
        return StageFailure(
            "unreadable_input",
            f"The redaction service read {pages_in} page(s) but {expected_pages} were sent: it silently dropped "
            "at least one input file, so the factory PDF would be incomplete.",
            tried=["Opened every PDF before sending", "Compared the page count the service reported with the pages sent"],
            suggestion="Open the originals from the attachments table; resave or split the damaged file and forward "
                       "it again, or 'Rerun from failed stage' to resubmit."), downgraded
    unverified = [f for f in result.get("flags") or []
                  if f.get("severity") == "not_verified" and NOT_REDACTED in str(f.get("detail", "")).lower()]
    key_errors = [e for e in result.get("errors") or [] if "anthropic_api_key" in str(e).lower()]
    problems = []
    if unverified:
        problems.append(f"the service says: “{unverified[0].get('detail')}”")
    if key_errors:
        problems.append(f"errors: “{key_errors[0]}”")
    if problems and fatal_unverified:
        return StageFailure(
            "configuration",
            "The redaction could not identify the parties in the document, so names may still be readable ("
            + "; ".join(problems) + "). Nothing was delivered.",
            tried=["Ran the redaction job to completion and checked its verification flags"],
            suggestion="Set ANTHROPIC_API_KEY for the redaction service (and check the key is valid), restart it, "
                       "then 'Rerun from failed stage' to redact again."), downgraded
    if problems:
        downgraded = [f"Hard-fail rule downgraded by REDACTOR_UNVERIFIED_IS_FATAL=false: {p}" for p in problems]

    pictures = [f for f in result.get("flags") or []
                if f.get("severity") == "over_redaction"
                and PICTURE_BOX.search(str(f.get("detail", "")))]
    if pictures:
        bits = []
        for f in pictures[:4]:
            where = f.get("where") or f"page {f.get('page')}"
            bits.append(f"{where} — {f.get('detail')}")
        detail = "; ".join(bits)
        if fatal_picture:
            return StageFailure(
                "redaction_flagged",
                f"Redaction painted over picture content in {len(pictures)} place(s), so the factory PDF "
                f"would show a black rectangle where the product is: {detail}. Nothing was delivered.",
                tried=["Ran the redaction job to completion",
                       "Checked the service's own over-redaction findings against the output"],
                suggestion="Open the review PDF at the page(s) named. A product photo, a material swatch or "
                           "a finish sample is not an identity and must not be painted — correct the "
                           "detector, then 'Rerun from failed stage'. To ship this run as it is, set "
                           "REDACTOR_OVERREDACTION_IS_FATAL=false and rerun."), downgraded
        downgraded = downgraded + [
            f"Hard-fail rule downgraded by REDACTOR_OVERREDACTION_IS_FATAL=false: {detail}"]
    return None, downgraded


def reset_retries(ctx: RunContext) -> None:
    """A manual rerun gets a fresh restart allowance (job ids are kept, so the job is re-polled)."""
    prog = ctx.load_progress(PROGRESS)
    if prog and prog.get("job"):
        prog["job"]["restarts"] = 0
        ctx.save_progress(PROGRESS, prog)


def run(ctx: RunContext) -> dict:
    s = ctx.settings
    decision = ctx.load_output("decide") or {}
    project = decision["project"]["name"]
    prog = ctx.load_progress(PROGRESS) or {}
    if not prog.get("docs"):
        prog = {"docs": prepare_docs(ctx), "job": {}}
        ctx.save_progress(PROGRESS, prog)
    docs = prog["docs"]
    readable = [d for d in docs if d["readable"]]
    held_out = [d for d in docs if not d["readable"]]
    for d in held_out:
        ctx.log(f"{d['name']}: held out of redaction — the PDF {d['problem']}", stage="redact",
                file_id=d.get("file_id"), level="warn")
    if not readable:
        raise StageFailure("unreadable_input",
                           "None of the spec PDFs could be opened: " + "; ".join(f"{d['name']} {d['problem']}" for d in held_out),
                           tried=["Opened every PDF with pdfium before sending it to the redaction service"],
                           file_id=held_out[0].get("file_id") if held_out else None)
    expected = sum(d["pages"] for d in readable)
    heavy = heavy_package(readable, s)
    safe_mode = bool(heavy or ctx.safe_mode)
    budget = PollBudget(poll_s=s.redactor_poll_s, queue_budget_s=s.redactor_queue_budget_s,
                        run_budget_s=max(s.redactor_min_budget_s, s.redactor_per_page_s * expected) * ctx.budget_multiplier,
                        grace_s=s.redactor_poll_grace_s)
    job = prog.setdefault("job", {})
    out_dir = ctx.run_dir / "redaction"
    t0 = time.monotonic()

    with RedactorClient(s.redactor_url) as rc:
        if job.get("status") != "downloaded":
            while True:
                if not job.get("job_id") or job.get("status") in ("rejected", "failed"):
                    restarts = job.get("restarts", 0)
                    _suppress = read_suppress(ctx)
                    _additions = read_additions(ctx)
                    if _suppress or _additions:
                        ctx.log("Resubmitting with a reviewer's changes: %d box(es) to leave alone, "
                                "%d box(es) to add" % (len(_suppress), len(_additions)),
                                stage="redact", level="warn")
                    resp = rc.submit([(d["upload_name"], ctx.run_dir / d["path"]) for d in readable], project,
                                     safe_mode=safe_mode, suppress=_suppress or None,
                                     add=_additions or None)
                    job.clear()
                    job.update(job_id=resp["job_id"], status="submitted", submitted_at=time.time(),
                               restarts=restarts, accepted=resp.get("files"), safe_mode=safe_mode)
                    ctx.save_progress(PROGRESS, prog)
                    sent = [d["upload_name"] for d in readable]
                    if resp.get("files") and list(resp["files"]) != sent:
                        ctx.log(f"The redaction service stored the files as {resp['files']} (sent {sent})",
                                stage="redact", level="warn")
                    ctx.log(f"Redaction job {job['job_id']} submitted: {len(readable)} PDF(s), {expected} page(s)"
                            + (f", safe_mode requested ({'; '.join(heavy) or 'rerun in safe mode'})" if safe_mode else ""),
                            stage="redact")
                else:
                    ctx.log(f"Resuming redaction job {job['job_id']} (re-polling)", stage="redact")

                def on_status(st, _job=job):
                    seen = (st.get("stage"), "running_since" in _job)
                    if seen != _job.get("_seen"):
                        _job["_seen"] = seen
                        _job["stage"] = st.get("stage")
                        ctx.save_progress(PROGRESS, prog)

                final = poll_job(lambda: rc.status(job["job_id"]), budget, service="redaction",
                                 job_id=job["job_id"], state=job, on_status=on_status)
                status = final.get("status")
                err = str(final.get("error") or "")
                if status == "unknown" or (status == "failed" and looks_like_restart(err)):
                    why = "no longer knows the job" if status == "unknown" else "restarted during the job"
                    rc.delete(job["job_id"])
                    if job.get("restarts", 0) < 1:
                        job["restarts"] = job.get("restarts", 0) + 1
                        job["status"] = "failed"
                        ctx.save_progress(PROGRESS, prog)
                        ctx.log(f"The redaction service {why} ({job['job_id']}); resubmitting once", stage="redact",
                                level="warn")
                        continue
                    job["status"] = "failed"
                    ctx.save_progress(PROGRESS, prog)
                    raise StageFailure("out_of_memory",
                                       f"The redaction service {why} twice while processing this package; that is "
                                       "usually memory on very large pages.",
                                       tried=["Resubmitted the redaction job once after the first restart"])
                if status == "failed":
                    rc.delete(job["job_id"])
                    job["status"] = "failed"
                    job["error"] = err[:400]
                    ctx.save_progress(PROGRESS, prog)
                    raise failure_for(err, job["job_id"])
                break
            files = {}
            for which in DOWNLOADS:
                dest = out_dir / {"factory": "factory.pdf", "review": "review.pdf", "report": "report.csv",
                                  "result": "result.json"}[which]
                size = rc.download(job["job_id"], which, dest)
                files[which] = {"path": ctx.rel(dest), "bytes": size}
            # 26 Oct 2026: the geometry of every box that shipped, so the review
            # page can draw them over the page image. Best effort: a job from
            # before the service emitted it simply has none, and a missing
            # debug artefact must never fail a run.
            try:
                _fb = out_dir / "final_boxes.json"
                _n = rc.download(job["job_id"], "final_boxes", _fb)
                files["final_boxes"] = {"path": ctx.rel(_fb), "bytes": _n}
            except Exception as _exc:
                ctx.log("final_boxes.json not available for this job (%s)" % type(_exc).__name__,
                        stage="redact")
            if files["factory"]["bytes"] == 0:
                raise StageFailure("configuration", f"Redaction job {job['job_id']} returned an empty factory PDF.")
            keep = {k: final.get(k) for k in ("pages_in", "pages_out", "pages_dropped", "boxes", "entities", "flags",
                                               "flag_counts", "scorecard", "size_mb", "over_cap", "correction_rounds",
                                               "claude", "errors", "timings_s", "policy_version", "needs_review")}
            job.update(status="downloaded", files=files, result=keep, finished_at=time.time(),
                       deleted=rc.delete(job["job_id"]))
            ctx.save_progress(PROGRESS, prog)
            ctx.log(f"Redaction job {job['job_id']} done: {keep.get('pages_out')}/{keep.get('pages_in')} page(s) out, "
                    f"{keep.get('boxes')} removal(s); files downloaded, job "
                    + ("deleted on the service" if job["deleted"] else "NOT deleted (retried at clean-up)"),
                    stage="redact", duration_ms=elapsed_ms(t0))
        else:
            ctx.log(f"Redaction job {job['job_id']} already downloaded — reused", stage="redact")

    result = job["result"]
    # 26 Oct 2026: a reviewer who has looked at the flagged pages may clear the
    # picture-box rule for THIS run. Nothing else about the guard changes, and
    # the approval is recorded in the run's own event log below.
    _approval = read_approval(ctx)
    _fatal_picture = s.redactor_overredaction_is_fatal and not _approval
    failure, downgraded = evaluate(result, expected, s.redactor_unverified_is_fatal,
                                   _fatal_picture)
    if _approval:
        downgraded = downgraded + [
            "Picture-box rule cleared for this run by %s at %s%s" % (
                _approval.get("by") or "a reviewer",
                _approval.get("at") or "an unrecorded time",
                (" - " + _approval["note"]) if _approval.get("note") else "")]
    if failure:
        job["status"] = "rejected"  # a rerun resubmits instead of re-reading this result
        ctx.save_progress(PROGRESS, prog)
        raise failure
    for note in downgraded:
        ctx.log(note, stage="redact", level="warn")

    # 27 Oct 2026: a leak that names a real company does not stop the run --
    # gating on leak flags would halt ~98% of RFQs, because most are the
    # redactor's own bad guesses. It is recorded here instead, and the console
    # lists the run for review with the pages named. Measured: this fires on
    # 1 run in 7, against needs_review which fires on 7 of 7.
    try:
        from ..leakcheck import strong_leaks, leaked_pages, describe
        _leaks = strong_leaks(result, project)
        _lr = ctx.run_dir / "review" / "leak_review.json"
        if _leaks:
            _lr.parent.mkdir(parents=True, exist_ok=True)
            _lr.write_text(json.dumps(
                {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "leaks": _leaks,
                 "pages": leaked_pages(_leaks), "summary": describe(_leaks)},
                indent=2), encoding="utf-8")
            ctx.log("Flagged for review - " + describe(_leaks),
                    stage="redact", level="warn")
        elif _lr.exists():
            _lr.unlink()            # a rerun that fixed it clears the flag
    except Exception as _exc:       # never fail a run over the review flag
        ctx.log("leak review check skipped (%s)" % type(_exc).__name__, stage="redact")
    pmap = page_map(readable)
    entities = [e for e in result.get("entities") or [] if isinstance(e, dict)]
    review_notes = []
    if held_out:
        review_notes.append("Held out of redaction and extraction (unreadable): "
                            + ", ".join(f"{d['name']} ({d['problem']})" for d in held_out) + ".")
    files = dict(job["files"])
    factory_pages = factory_page_count(ctx.run_dir / files["factory"]["path"]) if files.get("factory") else 0
    if not factory_pages:
        # Decision 4 Oct 2026: never deliver an empty or unreadable FACTORY PDF (MonteCedro shipped a 0-page file).
        dropped = ", ".join(f"p{d.get('page')} {d.get('type')}" for d in (result.get("pages_dropped") or [])[:12])
        why = (f"the redactor dropped every page ({dropped})" if dropped and not result.get("pages_out")
               else "the file could not be opened or has no pages")
        review_notes.append(f"FACTORY PDF NOT DELIVERED: {why}. The factory folder has the sheet only — check the "
                            "documents before sending anything to the factory.")
        ctx.log(f"Factory PDF has no pages ({why}); it will not be delivered", stage="redact", level="warn")
        files.pop("factory", None)
    return {
        "docs": docs,
        "held_out": [d["key"] for d in held_out],
        "body_only": all(d["source"] == "generated" for d in docs),
        "job_id": job["job_id"],
        "attempts": job.get("restarts", 0) + 1,
        "deleted": job.get("deleted"),
        "expected_pages": expected,
        "safe_mode": safe_mode,
        "safe_mode_reasons": heavy or (["rerun in safe mode"] if safe_mode else []),
        "files": files,
        "factory_pages": factory_pages,
        "pages_in": result.get("pages_in"),
        "pages_out": result.get("pages_out"),
        "pages_dropped": result.get("pages_dropped") or [],
        "boxes": result.get("boxes"),
        "scorecard": result.get("scorecard") or {},
        "flag_counts": result.get("flag_counts") or {},
        "flags": annotate_flags(result.get("flags"), pmap),
        "entities": entities,
        "scrub_entities": [e for e in entities if e.get("type") not in KEEP_ENTITY_TYPES],
        "needs_review": result.get("needs_review"),
        "over_cap": result.get("over_cap"),
        "size_mb": result.get("size_mb"),
        "errors": result.get("errors") or [],
        "claude": result.get("claude") or {},
        "policy_version": result.get("policy_version"),
        "page_map": pmap,
        "downgraded": downgraded,
        "review_notes": review_notes,
    }


def factory_page_count(path) -> int:
    """Pages in the factory PDF; 0 when it is missing, empty or unreadable."""
    import pypdfium2 as pdfium

    try:
        if not path.exists() or path.stat().st_size == 0:
            return 0
        pdf = pdfium.PdfDocument(str(path))
        try:
            return len(pdf)
        finally:
            pdf.close()
    except Exception:  # noqa: BLE001 - unreadable counts as empty
        return 0


def summary_line(out: dict) -> str:
    sc = out.get("scorecard") or {}
    fc = out.get("flag_counts") or {}
    flags = sum(v for k, v in fc.items() if k != "info")
    return (f"{out.get('pages_out')}/{out.get('pages_in')} page(s), {out.get('boxes') or 0} removal(s), "
            f"{sc.get('leaks', 0)} leak / {sc.get('wrongly_removed', 0)} over-redaction, {flags} flag(s) (informational)")