"""Stage 8 — extract: one 8085 job per processed spec PDF, sequentially, on the ORIGINAL PDF.

Per document: check /health (ok and worker_alive; otherwise wait and retry as service_down),
create a job, upload, start, poll, download EVERY manifest entry, DELETE the job. A 409 on
upload or "service restarted mid-job" recreates the job once. Progress is saved per document,
so a rerun re-polls a known job id or skips documents that are already downloaded.

Guards from EXTRACTION_ANALYSIS.md section 7 (failure that looks like success):
  * 0 fixtures from a spec document (unreadable / encrypted / corrupt PDFs finish "done" with 0 rows)
  * a fixture without an item PDF (split failure), pipeline warnings with errors or OCR failures
  * codes expected from the email body, file names or the classifier that are not in the roster
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path, PurePosixPath

from ..clients.extraction import ExtractionClient, JobGone, NotAPdf, looks_like_oom, looks_like_restart
from ..failures import StageFailure
from .context import RunContext, elapsed_ms
from .items import code_from_filename, match_code, normalize_code, printed_code
from .jobs import PollBudget, poll_job
from .unpack import safe_name

# ---------------------------------------------------------------- Claude vision fallback
# The extraction service finds fixtures by item code. A scanned page, screenshot, catalog photo or marked-up
# sketch has no code, so it yields zero fixtures. For such a document Claude reads the page images and lists
# the fixtures itself; each becomes a sheet row, and the first page render becomes its product image.
VISION_SYSTEM = """You read the pages of ONE document attached to a lighting RFQ (request for quote) sent to a custom
lighting manufacturer. It is often a scanned page, a screenshot, a catalog/product page, a spec board or a hand-marked
sketch. List every item it asks the manufacturer to quote: light fixtures AND custom lit or decorative pieces the
client wants made (backlit metal silhouettes or panels, lighted signage or art, lanterns...). The email's own
description of the items is given as context: use it to recognise what this document specifies (a page that only
shows cut-metal shapes is a quotable item when the email says they are backlit).
Return ONLY JSON: {"fixtures": [{"name": str, "code": str|null, "fixture_type": str, "description": str,
"dimensions": str|null, "material": str|null, "finish": str|null, "shade": str|null, "lamping": str|null,
"mounting": str|null, "quantity": int|null, "notes": str|null, "drawing_pages": [int]}]}
drawing_pages: the page numbers (1 = first image) that show a technical drawing, elevation, section, dimensioned
sketch or shop drawing of that item; [] when there is none (a plain photo or rendering is not a drawing).
Rules: one entry per distinct item; two sizes/shapes of one design shown side by side are separate entries. name is
2-5 words a factory would file it under ("Ring Chandelier", "Full Bull Silhouette"). Copy dimensions exactly as
written, including sketch annotations (e.g. "tiers 66\" / 54\" / 30\" dia; 7'-6\" overall height"). When a technical drawing, elevation or dimensioned sketch is present, read ALL of its dimensions, not just the overall size: capture every labeled component measurement (overall height/OAH, base diameter and height, body/stem length, shade height and diameter/width, canopy, arms, drop/length, glass, backplate) and write them into the one dimensions field, each labeled, separated by "; " (e.g. "OAH 32\"; base \u00d8 8\"; stem 18\"; shade 10\"H x 12\" dia; canopy \u00d8 5\""). The drawing is the authority for dimensions: when both a header/spec-line dimension and a dimensioned drawing exist for the same item, use the drawing's component dimensions (keep the header value only if the drawing does not give the overall size). Use the units exactly as drawn (inches, feet-inches, mm). Do not invent a dimension the drawing does not show. code only if an
item code is printed on the page. fixture_type is a short noun (chandelier, pendant, sconce, backlit silhouette...).
description is one line a factory would understand. Values come from the page; a value taken from the email (e.g.
lamping "G9, backlit" stated in the email) is allowed only when the email clearly refers to this item, and then
notes must say "per email". quantity only when printed on the page, but read it from ANYWHERE on the page, not just the header or title block: a QTY / QUANTITY / COUNT / NO. column in a table, a per-item count written beside the item, a totals line at the bottom, or a schedule row all count. If the page shows a quantity for this item in more than one place and they agree, use it once; if they disagree, use the one in the item's own schedule/QTY row and put the other in notes. Do not invent values. NEVER write names of
hotels, restaurants, clients, projects, designers, procurement companies, manufacturers/suppliers, people, addresses,
phone numbers or websites (write "Custom Ring Chandelier", not "Otto's Custom Chandelier"): specification content
only. Use {"fixtures": []} only if the document shows nothing to quote."""
VISION_FIELDS = ("name", "fixture_type", "description", "dimensions", "material", "finish", "shade", "lamping",
                 "mounting", "notes")


def email_context(ctx: RunContext) -> str:
    """The email's fixture lines and quantity statements, as context for reading a document's pages."""
    body = ctx.load_output("analyze_body") or {}
    lines = [f"- {(f.get('text') or '')[:200]}" for f in (body.get("fixtures") or [])[:12] if f.get("text")]
    qtys = [f"- {(q.get('text') or '')[:120]}" for q in (body.get("quantities") or [])[:12] if q.get("text")]
    out = ""
    if lines:
        out += "Items the email describes:\n" + "\n".join(lines) + "\n"
    if qtys:
        out += "Quantity statements in the email:\n" + "\n".join(qtys) + "\n"
    return out


def render_first_page(path: Path, dest: Path) -> bool:
    """Page 1 of a PDF as a JPEG (the product image for a row read from page images)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[0]
        w, h = page.get_size()
        pil = page.render(scale=min(1600 / max(w, h, 1), 3.0)).to_pil().convert("RGB")
        page.close()
    finally:
        pdf.close()
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil.save(dest, "JPEG", quality=88)
    return True


def vision_fixtures(ctx: RunContext, doc: dict) -> dict | None:
    """Claude reads a zero-fixture document from its page images. None when Claude is off or fails."""
    from .classify import _render_pages
    from .llm import LLMError, ask_json

    s = ctx.settings
    if not s.llm_enabled:
        return None
    path = ctx.run_dir / doc["path"]
    try:
        images = _render_pages(path, 30, s.llm_max_image_bytes)
    except Exception as exc:  # noqa: BLE001 - an unrenderable PDF just means no fallback
        ctx.log(f"{doc['name']}: could not render pages for Claude ({exc})", stage="extract", level="warn")
        return None
    if not images:
        return None
    text = ctx.file_text(doc["file_id"]) if doc.get("file_id") else ""
    email = email_context(ctx)
    prompt = (f"File name: {doc['name']}\n"
              + (f"Email context:\n{email}" if email else "")
              + (f"Text layer (may be partial):\n-----\n{text[:4000]}\n-----\n" if text.strip() else "No text layer.\n")
              + f"{len(images)} page image(s) attached.")
    try:
        data = ask_json(s, VISION_SYSTEM, prompt, images, max_tokens=4000)
    except LLMError as exc:
        ctx.log(f"{doc['name']}: Claude could not read the page images ({exc})", stage="extract", level="warn")
        return None
    fixtures = []
    for f in data.get("fixtures") or []:
        if not isinstance(f, dict) or not (f.get("description") or f.get("fixture_type")):
            continue
        q = f.get("quantity")
        item = {k: str(f[k])[:400] for k in VISION_FIELDS if f.get(k) not in (None, "")}
        item["code"] = printed_code(str(f["code"])) if f.get("code") else None
        item["quantity"] = int(q) if isinstance(q, (int, float)) and q > 0 else None
        item["drawing_pages"] = sorted({int(p) for p in f.get("drawing_pages") or []
                                        if isinstance(p, (int, float)) and 1 <= int(p) <= len(images)})
        fixtures.append(item)
    # FIX (Roka Akor, 3 Dec 2026): two DISTINCT fixtures on different pages can carry the
    # same printed code (e.g. LTG-5 twice). The downstream same-code merge would collapse
    # them and silently drop one. Keep both: give the 2nd+ occurrence a -B/-C suffix so each
    # becomes its own row and folder, and leave a note for the reviewer.
    _seen_codes: dict[str, int] = {}
    for _it in fixtures:
        _c = _it.get("code")
        if not _c:
            continue
        _k = re.sub(r"[^A-Za-z0-9]", "", str(_c)).upper()
        _seen_codes[_k] = _seen_codes.get(_k, 0) + 1
        if _seen_codes[_k] > 1:
            _suffix = chr(ord("A") + _seen_codes[_k] - 1)  # 2nd -> B, 3rd -> C ...
            _new = f"{_c}-{_suffix}"
            _note = ((_it.get("notes") + "; ") if _it.get("notes") else "") + \
                    f"shares printed code {_c} with another item on a different page; " \
                    f"filed as {_new} to keep both - verify the code with the client"
            _it["notes"] = _note[:400]
            _it["code"] = _new
    if not fixtures:
        return {"fixtures": [], "image": None, "source_pdf": doc["path"]}
    image = None
    try:
        dest = ctx.run_dir / "extraction" / doc["key"] / "vision_page1.jpg"
        render_first_page(path, dest)
        image = ctx.rel(dest)
    except Exception as exc:  # noqa: BLE001 - the row is still useful without a picture
        ctx.log(f"{doc['name']}: page image for the sheet failed ({exc})", stage="extract", level="warn")
    return {"fixtures": fixtures, "image": image, "source_pdf": doc["path"]}

PROGRESS = "extract"
CONTAINER = "Design Intent Specs Cut Sheet"
BAD_WARNING = re.compile(r"exception|error|ocr failed|roster incomplete", re.I)


def server_code_dir(code: str) -> str:
    """rev2_api.safe_name: the server's item folder name for a fixture id."""
    cleaned = re.sub(r'[\\/:*?"<>|]', "_", code or "").strip().rstrip(".")
    return cleaned or "UNNAMED"


def code_key(code: str | None) -> str:
    """Dedupe key: normalised code with leading zeros dropped per numeric group (LT-001 ≈ LT-01)."""
    n = normalize_code(code) or ""
    return re.sub(r"(^|-)0+(?=\d)", r"\1", n)


def reset_retries(ctx: RunContext) -> None:
    prog = ctx.load_progress(PROGRESS)
    if prog:
        for e in prog.get("docs", {}).values():
            e["restarts"] = 0
        ctx.save_progress(PROGRESS, prog)


def _local_for(out_dir: Path, rel: str, idx: int) -> Path:
    parts = [safe_name(p) for p in PurePosixPath(rel).parts if p not in ("/", "..", ".")]
    return out_dir.joinpath(*(parts or [f"output_{idx}"]))


def extract_one(ctx: RunContext, client: ExtractionClient, doc: dict, entry: dict, prog: dict,
                project: str, budget: PollBudget) -> dict | None:
    """Run (or resume) the job for one document. Returns the final status, or None if not a PDF."""
    save = lambda: ctx.save_progress(PROGRESS, prog)  # noqa: E731
    path = ctx.run_dir / doc["path"]
    while True:
        if entry.get("status") != "started" or not entry.get("job_id"):
            if entry.get("job_id"):
                client.delete(entry["job_id"])  # a job left in "created" is not reused
            job = client.create_job(project)
            entry.update(job_id=job["job_id"], status="created", created_at=time.time())
            for k in ("queued_since", "running_since", "stage", "_seen"):
                entry.pop(k, None)
            save()
            try:
                up = client.upload_file(job["job_id"], path, doc["upload_name"])
            except JobGone as exc:
                client.delete(job["job_id"])
                if entry.get("restarts", 0) < 1:
                    entry["restarts"] = entry.get("restarts", 0) + 1
                    entry["job_id"] = None
                    save()
                    ctx.log(f"{doc['name']}: upload refused ({exc}) — the service restarted; recreating the job once",
                            stage="extract", file_id=doc.get("file_id"), level="warn")
                    continue
                raise StageFailure("service_down", f"The extraction service refused the upload of {doc['name']!r} "
                                   f"twice ({exc}); it is probably restarting repeatedly.",
                                   tried=["Recreated the extraction job once"], file_id=doc.get("file_id"))
            except NotAPdf as exc:
                client.delete(job["job_id"])
                entry.update(status="not_pdf", error=str(exc))
                save()
                return None
            entry["stored_as"] = up.get("file")
            client.start(job["job_id"])
            entry["status"] = "started"
            save()
            ctx.log(f"{doc['name']}: extraction job {job['job_id']} started", stage="extract", file_id=doc.get("file_id"))
        else:
            ctx.log(f"{doc['name']}: resuming extraction job {entry['job_id']} (re-polling)", stage="extract",
                    file_id=doc.get("file_id"))

        def on_status(st, _e=entry):
            seen = (st.get("stage"), "running_since" in _e)
            if seen != _e.get("_seen"):
                _e["_seen"] = seen
                _e["stage"] = st.get("stage")
                save()

        final = poll_job(lambda: client.status(entry["job_id"]), budget, service="extraction",
                         job_id=entry["job_id"], state=entry, on_status=on_status)
        status = final.get("status")
        err = str(final.get("error") or "")
        if status == "unknown" or (status == "failed" and looks_like_restart(err)):
            why = "no longer knows the job" if status == "unknown" else "restarted during the job"
            client.delete(entry["job_id"])
            if entry.get("restarts", 0) < 1:
                entry["restarts"] = entry.get("restarts", 0) + 1
                entry.update(job_id=None, status="restarting")
                save()
                ctx.log(f"{doc['name']}: the extraction service {why}; recreating the job once", stage="extract",
                        file_id=doc.get("file_id"), level="warn")
                continue
            entry.update(job_id=None, status="failed", error=err[:300])
            save()
            raise StageFailure("out_of_memory", f"The extraction service {why} twice on {doc['name']!r}; that is "
                               "usually memory on large or dense pages.",
                               tried=["Recreated the extraction job once after the first restart"],
                               file_id=doc.get("file_id"))
        if status == "failed":
            client.delete(entry["job_id"])
            entry.update(job_id=None, status="failed", error=err[:300])
            save()
            if looks_like_oom(err):
                raise StageFailure("out_of_memory", f"The extraction service ran out of memory on {doc['name']!r} "
                                   f"({err[:200]}).", file_id=doc.get("file_id"))
            raise StageFailure("weak_extraction", f"Extraction failed for {doc['name']!r}: {err[:300]}",
                               tried=[f"Ran extraction job {final.get('job_id')}"], file_id=doc.get("file_id"))
        return final


def analyze_doc(ctx: RunContext, doc: dict, entry: dict) -> dict:
    """Per-document guards over the downloaded review JSON and manifest."""
    flags: list[str] = []
    documents = entry.get("documents") or []
    d0 = documents[0] if documents else {}
    review_rel = next((m["local"] for m in entry.get("manifest", []) if m["kind"] == "review_json"), None)
    review = {}
    if review_rel:
        try:
            review = json.loads((ctx.run_dir / review_rel).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            flags.append(f"review JSON unreadable ({exc})")
    ex = review.get("extraction") or {}
    fixtures = ex.get("fixtures") or []
    validation = review.get("validation") or {}
    if len(documents) != 1:
        flags.append(f"the service reported {len(documents)} document(s) for 1 file")
    if not fixtures:
        warn = "; ".join(str(w) for w in (d0.get("pipeline_warnings") or ex.get("warnings") or [])[:3])
        flags.append("no fixtures extracted (weak extraction)" + (f": {warn}" if warn else
                     " — the PDF may be unreadable, scanned without codes, or not a spec"))
    for w in d0.get("pipeline_warnings") or []:
        if BAD_WARNING.search(str(w)):
            flags.append(f"pipeline warning: {str(w)[:200]}")
    if d0 and d0.get("workbook_ok") is False:
        flags.append("the service's own sheet failed its check (the combined sheet is rebuilt here)")
    items = [m for m in entry.get("manifest", []) if m["kind"] in ("item_pdf", "item_image")]
    for m in entry.get("manifest", []):
        if not m.get("bytes"):
            flags.append(f"empty download: {m['path']}")
    pages_by_no = {p.get("number"): p for p in ex.get("pages") or []}
    fx_out = []
    pos = 0
    for fx in fixtures:
        code = fx.get("fixture_id") or ""
        cdir = server_code_dir(code)
        pdf = img = None
        if pos < len(items) and items[pos]["kind"] == "item_pdf" and PurePosixPath(items[pos]["path"]).parent.name == cdir:
            pdf = items[pos]
            pos += 1
        if pos < len(items) and items[pos]["kind"] == "item_image" and PurePosixPath(items[pos]["path"]).parent.name == cdir:
            img = items[pos]
            pos += 1
        fflags = list(fx.get("flags") or [])
        if any("item page split failed" in f for f in fflags) or pdf is None:
            flags.append(f"{code}: no item PDF (page split failed)")
        others = sorted({c for p in fx.get("pages") or [] for c in (pages_by_no.get(p, {}).get("fixture_codes") or [])
                         if code_key(c) != code_key(code)})
        roles = sorted({pages_by_no.get(p, {}).get("page_role") for p in fx.get("pages") or []} & {"other", "rendering"})
        suspect = []
        if others and len(fx.get("pages") or []) > 1:
            suspect.append(f"pages also carry {', '.join(others[:3])}")
        if roles and len(fx.get("pages") or []) > 1:
            suspect.append(f"includes {'/'.join(roles)} page(s)")
        drawing_pages = [p for p in fx.get("pages") or [] if pages_by_no.get(p, {}).get("page_role") == "drawing"]
        fx_out.append({"fixture_id": code, "pages": fx.get("pages") or [], "drawing_pages": drawing_pages,
                       "item_pdf": pdf["local"] if pdf else None,
                       "item_image": img["local"] if img else None, "flags": fflags,
                       "issues": (validation.get("fixture_issues") or {}).get(code, []),
                       "grouping_suspect": "; ".join(suspect) or None})
    no_image = [f["fixture_id"] for f in fx_out if not f["item_image"]]
    # How many fixtures each page yielded. A page that gave 4 on one run and 3 on the
    # next is the signature of a silent loss, and without this nothing records it.
    counts: dict[int, int] = {}
    for f in fx_out:
        for pg in f["pages"]:
            counts[int(pg)] = counts.get(int(pg), 0) + 1
    return {"fixture_count": len(fixtures), "page_counts": {str(k): counts[k] for k in sorted(counts)},
            "page_source": "extraction", "codes": [f["fixture_id"] for f in fx_out], "fixtures": fx_out,
            "images": len(fixtures) - len(no_image), "no_image": no_image, "flags": flags,
            "pipeline_warnings": d0.get("pipeline_warnings") or [], "review_required": d0.get("review_required"),
            "review_json": review_rel}


def expected_codes(ctx: RunContext, docs: list[dict]) -> list[dict]:
    """Codes the email says should exist: body quantities, attachment names, classifier codes."""
    body = ctx.load_output("analyze_body") or {}
    files = {f["id"]: f for f in ctx.db.run_files(ctx.run_id)}
    out: dict[str, dict] = {}

    def add(code, where):
        if not code:
            return
        out.setdefault(str(code).upper(), {"code": str(code).upper(), "where": where})

    for q in body.get("quantities") or []:
        add(q.get("code"), "email body")
    for d in docs:
        # The PDF file name is an RFQ/project number ("RFQ FSOCR-0072..."),
        # not a fixture item code; harvesting it polluted expected_codes and
        # drove reconcile to rename real codes. Do not add it.
        f = files.get(d.get("file_id"))
        for c in json.loads((f["item_codes"] if f else None) or "[]"):
            add(c, f"text of {d['name']!r}")
    # A document this run did not process can still be the only thing carrying the
    # codes. BL686: a fixture schedule was skipped as undeliverable while holding
    # every code in the job, so nothing was ever recorded as missing and 24 folders
    # were named from prose instead. Expectations are cheap and carry no content
    # into any delivered file, so take codes wherever the run found them.
    processed = {d.get("file_id") for d in docs}
    for f in files.values():
        if f["id"] in processed or f["label"] == "noise":
            continue
        for c in json.loads(f["item_codes"] or "[]"):
            add(c, f"text of {f['name']!r} ({(f['label'] or 'unclassified').replace('_', ' ')}, not processed)")
    return list(out.values())


def missing_codes(expected: list[dict], roster: list[str]) -> list[dict]:
    keys = {code_key(c): c for c in roster}
    missing = []
    for e in expected:
        code = e["code"]
        if code_key(code) in keys:
            continue
        if match_code(code, roster):
            continue
        k = code_key(code)
        if any(r.endswith("-" + k) or k.endswith("-" + r) for r in keys):  # MR-LT-503 vs LT-503
            continue
        missing.append(e)
    return missing


def run(ctx: RunContext) -> dict:
    s = ctx.settings
    decision = ctx.load_output("decide") or {}
    redact_out = ctx.load_output("redact") or {}
    docs = [d for d in redact_out.get("docs", []) if d["source"] == "attachment" and d["readable"]]
    if not docs:
        return {"skipped": True, "reason": "Body-only RFQ: sheet rows come from the email body (no 8085 job).",
                "docs": {}}
    project = decision["project"]["name"]
    prog = ctx.load_progress(PROGRESS) or {"docs": {}}
    review_notes: list[str] = []
    with ExtractionClient(s.extraction_url, s.extraction_api_key) as client:
        for doc in docs:
            entry = prog["docs"].setdefault(doc["key"], {})
            if entry.get("status") == "downloaded":
                ctx.log(f"{doc['name']}: already extracted in an earlier attempt — reused", stage="extract",
                        file_id=doc.get("file_id"))
                continue
            h = client.health()
            if not (h.get("ok") and h.get("worker_alive")):
                detail = h.get("error") or ", ".join(f"{k}={h.get(k)}" for k in ("ok", "worker_alive", "key_configured",
                                                                                  "template_found") if k in h)
                raise StageFailure("service_down", f"The extraction service is not ready ({detail}); a job submitted now "
                                   "could wait in its queue forever.",
                                   tried=["Checked /health before submitting"], file_id=doc.get("file_id"))
            t0 = time.monotonic()
            pages = max(1, doc.get("pages") or 1)
            budget = PollBudget(poll_s=s.extraction_poll_s, queue_budget_s=s.extraction_queue_budget_s,
                                run_budget_s=max(s.extraction_min_budget_s, s.extraction_per_page_s * pages)
                                * ctx.budget_multiplier, grace_s=s.extraction_poll_grace_s)
            try:
                final = extract_one(ctx, client, doc, entry, prog, project, budget)
            except StageFailure as _sf:
                # One attachment that extraction could not turn into fixtures (a
                # cover letter, a shop drawing, a prior quote, or a spec the
                # service read as empty) must NOT abort the whole run: other
                # attachments can still build a sheet. Record it, mark it failed
                # in progress, and move on. The second pass below still runs the
                # Claude vision fallback on it, and the run only fails if NOTHING
                # anywhere produced a fixture. Real infrastructure failures
                # (service_down, out_of_memory) are re-raised so the run can wait
                # and retry rather than ship an incomplete quote.
                if _sf.category not in ("weak_extraction",):
                    raise
                entry.update(status="failed", error=str(_sf.cause)[:300])
                ctx.save_progress(PROGRESS, prog)
                review_notes.append(f"{doc['name']}: {str(_sf.cause)[:200]}")
                ctx.log(f"{doc['name']}: extraction produced no fixtures for this attachment; "
                        "kept the run going for the other attachments", stage="extract",
                        file_id=doc.get("file_id"), level="warn")
                continue
            if final is None:
                ctx.log(f"{doc['name']}: the extraction service says this is not a PDF; skipped", stage="extract",
                        file_id=doc.get("file_id"), level="warn")
                continue
            out_dir = ctx.run_dir / "extraction" / doc["key"]
            manifest = []
            for idx, m in enumerate(final.get("manifest") or []):
                n = m.get("index", idx)
                local = _local_for(out_dir, str(m.get("path") or f"output_{idx}"), idx)
                size = client.download(entry["job_id"], n, local)
                manifest.append({"index": n, "kind": m.get("kind"), "path": m.get("path"), "local": ctx.rel(local),
                                 "bytes": size})
            deleted = client.delete(entry["job_id"])
            started, finished = final.get("started_at"), final.get("finished_at")
            entry.update(status="downloaded", manifest=manifest, documents=final.get("documents") or [],
                         deleted=deleted, duration_s=(finished - started) if started and finished else None)
            ctx.save_progress(PROGRESS, prog)
            ctx.log(f"{doc['name']}: extraction done, {len(manifest)} output file(s) downloaded; job "
                    + ("deleted" if deleted else "NOT deleted (retried at clean-up)"), stage="extract",
                    file_id=doc.get("file_id"), duration_ms=elapsed_ms(t0))

    results: dict[str, dict] = {}
    roster: list[str] = []
    for doc in docs:
        entry = prog["docs"].get(doc["key"], {})
        if entry.get("status") == "not_pdf":
            results[doc["key"]] = {"name": doc["name"], "file_id": doc.get("file_id"), "status": "not_pdf",
                                   "fixture_count": 0, "codes": [], "fixtures": [], "images": 0, "no_image": [],
                                   "flags": ["rejected by the extraction service as not a PDF"]}
            review_notes.append(f"{doc['name']}: rejected by the extraction service as not a PDF.")
            continue
        a = analyze_doc(ctx, doc, entry)
        if a["fixture_count"] == 0:
            vis = vision_fixtures(ctx, doc)
            if vis and vis["fixtures"]:
                a["vision"] = vis
                a["fixture_count"] = len(vis["fixtures"])
                a["codes"] = [f["code"] for f in vis["fixtures"] if f.get("code")]
                a["images"] = len(vis["fixtures"]) if vis["image"] else 0
                a["page_source"] = "vision"
                vcounts: dict[int, int] = {}
                for _f in vis["fixtures"]:
                    for _pg in _f.get("drawing_pages") or []:
                        vcounts[int(_pg)] = vcounts.get(int(_pg), 0) + 1
                a["page_counts"] = {str(k): vcounts[k] for k in sorted(vcounts)}
                a["flags"] = [f for f in a["flags"] if not f.startswith("no fixtures extracted")]
                a["flags"].append(f"read by Claude from the page images ({len(vis['fixtures'])} fixture(s)); "
                                  "the extraction service found no coded fixtures")
                # FIX (Roka Akor, 3 Dec 2026): guard against a short read. If the PDF
                # has more pages than fixtures Claude returned, a page may have gone
                # unread - surface it for human review instead of shipping silently.
                try:
                    import pypdfium2 as _pdfium
                    _npages = len(_pdfium.PdfDocument(str(ctx.run_dir / doc["path"])))
                except Exception:
                    _npages = 0
                if _npages and len(vis["fixtures"]) < _npages:
                    a["flags"].append(
                        f"read {len(vis['fixtures'])} fixture(s) from a {_npages}-page "
                        f"document - fewer than its page count; verify no page was missed")
                ctx.log(f"{doc['name']}: Claude read {len(vis['fixtures'])} fixture(s) from the page images: "
                        + "; ".join((f.get("description") or f.get("fixture_type") or "")[:80] for f in vis["fixtures"][:4]),
                        stage="extract", file_id=doc.get("file_id"))
        roster += a["codes"]
        results[doc["key"]] = {"name": doc["name"], "file_id": doc.get("file_id"), "status": "downloaded",
                               "job_id": entry.get("job_id"), "attempts": entry.get("restarts", 0) + 1,
                               "deleted": entry.get("deleted"), "duration_s": entry.get("duration_s"),
                               "manifest": entry.get("manifest", []), **a}
        for f in a["flags"]:
            review_notes.append(f"{doc['name']}: {f}.")
    renumber_self_named(ctx, results, [d["key"] for d in docs], roster)
    total = sum(r["fixture_count"] for r in results.values())
    if total == 0:
        raise StageFailure("weak_extraction",
                           "Extraction found no fixtures in any spec document: "
                           + "; ".join(f"{r['name']}: {', '.join(r['flags'][:2]) or 'no rows'}" for r in results.values()),
                           tried=[f"Ran {len(docs)} extraction job(s) and read every review file"],
                           file_id=docs[0].get("file_id"))
    exp = expected_codes(ctx, docs)
    missing = missing_codes(exp, roster)
    # Decision 4 Oct 2026: the review note for missing codes is written by combine, AFTER it has recovered printed
    # codes (MonteCedro: DF-01..06 were "missing" here and fine on the sheet). Here it is only logged.
    no_img = sum(len(r["no_image"]) for r in results.values())
    ctx.log(f"Extraction: {total} fixture(s) from {len(results)} document(s), {no_img} without a product image"
            + (f"; {len(missing)} expected code(s) missing" if missing else ""), stage="extract",
            level="warn" if missing else "info")
    page_counts = {k: (r.get("page_counts") or {}) for k, r in results.items()}
    ctx.log("Fixtures per page: " + ("; ".join(f"{results[k]['name']}: " + ", ".join(
        f"p{pg}={n}" for pg, n in (page_counts.get(k) or {}).items()) for k in page_counts
        if page_counts.get(k)) or "no page detail available"), stage="extract")
    return {"docs": results, "order": [d["key"] for d in docs], "fixture_total": total, "expected_codes": exp,
            "missing_codes": missing, "page_counts": page_counts, "review_notes": review_notes}


SELF_NAMED = re.compile(r"^UNSPEC-\d+$", re.I)


def renumber_self_named(ctx: RunContext, results: dict, order: list, roster: list) -> None:
    """Make the invented series unique across the run, in place.

    The extraction engine numbers code-less fixtures per document, so every
    document starts again at UNSPEC-001. Two documents in one run then carry two
    different fixtures with the same name, and combine() merges them -- BL686 put
    22 fixtures in and got 21 folders out, losing one attachment's fixture inside
    another's.

    Numbering continues across documents instead (doc 1: 001-019, doc 2: 020-022).
    Order is the run's document order, then each fixture's position in its
    document; both are stable for a given email, so repeat runs still agree.

    Codes printed on the page are never touched.
    """
    n = 0
    changed = []
    for key in order:
        r = results.get(key)
        if not r:
            continue
        mapping: dict[str, str] = {}
        for fx in r.get("fixtures") or []:
            old = fx.get("fixture_id") or ""
            if not SELF_NAMED.match(old):
                continue
            n += 1
            new = f"UNSPEC-{n:03d}"
            if new != old:
                mapping[old] = new
            fx["fixture_id"] = new
        if not mapping:
            # Still consumed numbers, so a later document continues from here.
            continue
        r["codes"] = [mapping.get(c, c) for c in (r.get("codes") or [])]
        r["no_image"] = [mapping.get(c, c) for c in (r.get("no_image") or [])]
        for vis_fx in ((r.get("vision") or {}).get("fixtures") or []):
            code = vis_fx.get("code")
            if code in mapping:
                vis_fx["code"] = mapping[code]
        # combine() takes its identities from the review JSON, not from this stage
        # output, so the rename has to be applied there too or the two disagree and
        # the document's fixtures are merged away under their old names.
        rel = r.get("review_json")
        if rel:
            try:
                rpath = ctx.run_dir / rel
                review = json.loads(rpath.read_text(encoding="utf-8"))
                ex = review.get("extraction") or {}
                for fxd in ex.get("fixtures") or []:
                    old_id = fxd.get("fixture_id")
                    if old_id in mapping:
                        fxd["fixture_id"] = mapping[old_id]
                val = review.get("validation") or {}
                issues = val.get("fixture_issues")
                if isinstance(issues, dict):
                    val["fixture_issues"] = {mapping.get(k, k): v for k, v in issues.items()}
                rpath.write_text(json.dumps(review, indent=2, default=str), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001 - a rename is not worth failing the run for
                ctx.log(f"{r.get('name')}: could not renumber the review file ({exc}); "
                        "its fixtures keep the service's own numbering",
                        stage="extract", level="warn")
        changed.append(f"{r.get('name')}: " + ", ".join(f"{o}->{v}" for o, v in list(mapping.items())[:4])
                       + ("" if len(mapping) <= 4 else f" (+{len(mapping) - 4} more)"))
    if changed:
        roster[:] = [c for key in order for c in ((results.get(key) or {}).get("codes") or [])]
        ctx.log("Renumbered the self-assigned series so it is unique across the run - "
                + "; ".join(changed), stage="extract")


def summary_line(out: dict) -> str:
    if out.get("skipped"):
        return "not needed (body-only RFQ)"
    return f"{out.get('fixture_total', 0)} fixture(s) from {len(out.get('docs', {}))} document(s)"
