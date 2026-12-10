"""Stage 9 — combine: one factory sheet for the whole email, built here (no server change).

Spec documents: fixture records are rebuilt from each PDF's review JSON, image paths point at
the downloaded item JPGs, rows are deduped across PDFs by normalised code (DF123 = DF-123,
LT-001 = LT-01), option variants of the same item are folded into ONE row (options listed in
NOTES), a real conflict (same code, different item) keeps both rows and flags it. Body
quantities override QTY (column O) with both values recorded. `build_factory_workbook` is called
once; then column Q gets "Yes" when the email asks for model-room pricing, and every name from
the redactor's register is scrubbed from the item rows (B–P).

Body-only RFQs: rows come straight from the body data (same post-processing).
"""
from __future__ import annotations

import re

from .. import sheetbuild as sb
from ..failures import StageFailure
from .context import RunContext
from .extract import code_key
from .items import SOURCE_TITLES, match_code, normalize_code
from .project_name import dropbox_safe

OPTION_FIELDS = ("finish", "material", "shade")
TEXT_FIELDS = ("fixture_type", "description", "material", "finish", "lamping", "dimensions_spec", "dimensions_drawing",
               "shade", "switch_type", "cord_color", "mounting", "notes")


def _norm(v) -> str:
    return " ".join(re.sub(r"[^A-Z0-9 ]+", " ", str(v or "").upper()).split())


def _code_words(*codes: str) -> set[str]:
    """Every spelling of the codes as words: 'DF-123' -> {DF, 123, DF123}."""
    out: set[str] = set()
    for c in codes:
        for form in (c, normalize_code(c) or ""):
            ws = _norm(form).split()
            out |= set(ws) | {"".join(ws)}
    return out


def _words(v, drop: set[str] | None = None) -> set[str]:
    return set(_norm(v).split()) - (drop or set())


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def same_item(a, b, code_a: str, code_b: str) -> bool:
    """False when two records with the same code are clearly different items."""
    drop = _code_words(code_a, code_b) | {"TO", "BID"}
    ta, tb = _words(sb.value(a, "fixture_type"), drop), _words(sb.value(b, "fixture_type"), drop)
    if ta and tb and _jaccard(ta, tb) < 0.5:
        return False
    da, db = _words(sb.value(a, "description")), _words(sb.value(b, "description"))
    if da and db and _jaccard(da, db) < 0.4:
        return False
    return True


def option_diff(a, b) -> dict:
    """Option fields that differ between two records of the same item (acrylic vs linen …)."""
    diff = {}
    for k in OPTION_FIELDS:
        va, vb = sb.value(a, k), sb.value(b, k)
        if va and vb and _jaccard(_words(va), _words(vb)) < 0.6:
            diff[k] = vb
    return diff


def _row(fx, *, code, source_key, source_name, file_id, item_pdf, item_image, origin) -> dict:
    return {"fx": fx, "code": code, "key": code_key(code) if code else None, "source_key": source_key,
            "file": source_name, "file_id": file_id, "item_pdf": item_pdf, "item_image": item_image,
            "also_in": [], "options": [], "conflict_with": None, "filled_from": [], "from": origin}


def rows_from_extraction(ctx: RunContext, extract_out: dict) -> list[dict]:
    import json

    rows = []
    for key in extract_out.get("order") or list(extract_out.get("docs", {})):
        d = extract_out["docs"].get(key) or {}
        if d.get("vision"):
            rows += rows_from_vision(ctx, key, d, {r["folder"] for r in rows if r.get("folder")})
            continue
        if not d.get("review_json"):
            continue
        review = json.loads((ctx.run_dir / d["review_json"]).read_text(encoding="utf-8"))
        info = {f["fixture_id"]: f for f in d.get("fixtures", [])}
        # 24 Oct 2026: page_role per page, so drop decisions downstream can ask
        # "does this fixture own a spec page?" instead of only "is it on a list".
        _roles = {p.get("number"): p.get("page_role")
                  for p in (review.get("extraction") or {}).get("pages") or []}
        for fxd in (review.get("extraction") or {}).get("fixtures") or []:
            meta = info.get(fxd.get("fixture_id"), {})
            img = meta.get("item_image")
            fx = sb.fixture_from_review(fxd, str(ctx.run_dir / img) if img else None)
            code = sb.value(fx, "spec_number") or fx.fixture_id
            row = _row(fx, code=str(code), source_key=key, source_name=d["name"], file_id=d.get("file_id"),
                       item_pdf=meta.get("item_pdf"), item_image=img, origin="extraction")
            row["pages"] = list(meta.get("pages") or fxd.get("pages") or [])
            row["drawing_pages"] = list(meta.get("drawing_pages") or [])
            row["spec_pages"] = [p for p in row["pages"] if _roles.get(p) == "spec"]
            rows.append(row)
    return rows


def _stem(code: str) -> str:
    """F-07B -> F-07, LF-103 -> LF-10, 80-LT-0100 -> 80-LT-010.

    The point is only to recognise siblings: two codes from the same series.
    A trailing variant letter is dropped; otherwise the last digit is.
    """
    import re as _re
    c = (code or "").upper().strip()
    m = _re.match(r"^(.*\d)[A-Z]$", c)
    if m:
        return m.group(1)
    return _re.sub(r"\d$", "", c)


def _base(code: str) -> str:
    """F-07B -> F-07, LF-101A -> LF-101. Drops one trailing variant letter."""
    import re as _re
    return _re.sub(r"(?<=\d)[A-Z]$", "", (code or "").upper().strip())


def _prefix(code: str) -> str:
    """LF-102 -> LF, 80-LT-0100 -> 80-LT. The letters before the number group."""
    import re as _re
    m = _re.match(r"^([A-Z0-9]*[A-Z])[-_ ]?\d", (code or "").upper().strip())
    return m.group(1) if m else ""


def _relation(code: str, expected: list[str]) -> str:
    """How this code relates to the ones the RFQ did list, in plain words."""
    b, p = _base(code), _prefix(code)
    for e in expected or []:
        if e and b and _base(e) == b and (e or "").upper() != (code or "").upper():
            return "it is a variant of %s, which this RFQ does list" % e
    sibs = sorted({e for e in (expected or []) if e and p and _prefix(e) == p})
    if sibs:
        return "it is the same series as %s" % ", ".join(sibs[:2])
    return "it was read as a fixture in its own right"


def keep_spec_page_fixtures(before: list[dict], after: list[dict],
                            expected: list[str]) -> tuple[list[dict], list[str]]:
    """Re-admit any extracted fixture that owns a spec page and was removed.

    Runs after schedule_first() or drop_unlisted(), whichever handled this run.
    Those decide the item list from `expected` -- a list the pipeline derives
    itself, and which on both 23 Oct failures was simply incomplete. Deleting a
    fixture on the strength of an incomplete self-derived list is the most
    expensive mistake this file can make: The Providence shipped a 2-row sheet
    for a 3-fixture package, Par a dice a 2-row sheet for 14.

    So the asymmetry is deliberate. A fixture the extraction service produced,
    sitting on a page that same service classified as a spec page, is kept and
    flagged for a human. It is never silently deleted. Junk that is merely
    printed in body text owns no spec page of its own and is still dropped.
    """
    from .extract import code_key

    kept = {code_key(r.get("code")) for r in after}
    out, notes = list(after), []
    for r in before:
        k = code_key(r.get("code"))
        if not k or k in kept:
            continue
        if r.get("from") != "extraction" or not (r.get("spec_pages") or []):
            continue
        out.append(r)
        kept.add(k)
        pages = ", ".join("p%s" % p for p in (r.get("spec_pages") or [])[:4])
        why = _relation(r.get("code") or "", expected)
        notes.append(
            "%s (%s) is not on this RFQ's list of %d item code(s), but it has its own "
            "spec page and %s, so it was kept and flagged rather than dropped. Check it "
            "belongs on the quote." % (r["code"], pages, len(expected or []), why))
    return out, notes


def _has_schedule_page(ctx: RunContext, extract_out: dict) -> bool:
    """True only when some processed document has a page the extractor classed
    as a schedule (an actual item table). Read from each doc's review JSON."""
    import json as _json
    for d in (extract_out.get("docs") or {}).values():
        rjson = d.get("review_json") if isinstance(d, dict) else None
        if not rjson:
            continue
        try:
            review = _json.loads((ctx.run_dir / rjson).read_text(encoding="utf-8"))
        except Exception:
            continue
        for p in (review.get("extraction") or {}).get("pages") or []:
            if p.get("page_role") == "schedule":
                return True
    return False


def correct_extraction(ctx: RunContext, rows: list[dict], extract_out: dict, redact_out: dict) -> tuple[list[dict], list[str]]:
    """Tag list / cut-off codes / finish codes per document, then Claude checks every row on its pages."""
    from .reconcile import page_texts, reconcile_doc, recover_codes, verify_rows

    paths = {d["key"]: ctx.run_dir / d["path"] for d in redact_out.get("docs", []) if d.get("path")}
    expected = [e["code"] for e in extract_out.get("expected_codes") or []]
    # Jordan (FSOCR-0072): the expected list is model/body/filename-derived, not
    # a real schedule, and reconcile uses it to RENAME printed header codes into
    # model numbers and location codes. Only trust it when this package actually
    # carries a schedule page; otherwise the printed per-page item code wins.
    if not _has_schedule_page(ctx, extract_out):
        expected = []
    out, notes = [], []
    order = []
    for r in rows:
        if r["source_key"] not in order:
            order.append(r["source_key"])
    for key in order:
        doc_rows = [r for r in rows if r["source_key"] == key]
        if all(r["from"] == "extraction" for r in doc_rows):
            fixed, n = reconcile_doc(ctx, doc_rows, paths.get(key), expected)
            out += fixed
            notes += n
        else:
            out += doc_rows
    for n in notes:
        ctx.log(n, stage="combine")
    notes += verify_rows(ctx, out, paths)
    pages_by_key: dict[str, list[str]] = {}
    for key in order:
        try:
            pages_by_key[key] = page_texts(paths[key]) if paths.get(key) and paths[key].exists() else []
        except Exception:  # noqa: BLE001 - no text layer: codes are not checked against the document
            pages_by_key[key] = []
    texts = {k: "\n".join(v) for k, v in pages_by_key.items()}
    renamed = recover_codes(out, texts, expected, pages_by_key)
    for n in renamed:
        ctx.log(n, stage="combine")
    # 8 Oct 2026 (Hotel Vin): after code recovery, multiple rows may share the same
    # normalized code (e.g. the extractor split one item across pages). Merge them:
    # combine pages, keep the better-filled row, rebuild item PDFs.
    out, merge_notes = _merge_same_code(ctx, out, paths)
    for n in merge_notes:
        ctx.log(n, stage="combine")
    for n in add_title_block_pages(out, pages_by_key):
        ctx.log(n, stage="combine")
    for n in keep_page_notes(out, pages_by_key):
        ctx.log(n, stage="combine")
    # Last, once every rename and merge has happened: anything the document
    # never listed is not a fixture. See drop_unlisted() for the guards.
    # 18 Oct 2026: schedule-first. When this RFQ has a schedule we can see in
    # the document, the item list comes FROM it (schedule_first); drop_unlisted
    # remains the path for every RFQ that has no usable schedule.
    _before_drop = list(out)
    out, unlisted_notes, _sf = schedule_first(ctx, out, expected, pages_by_key, paths)
    if not _sf:
        out, unlisted_notes = drop_unlisted(out, expected)
    # 24 Oct 2026: whichever path ran, nothing with its own spec page is lost.
    out, _rescued = keep_spec_page_fixtures(_before_drop, out, expected)
    _resc_codes = {m.split(" (")[0] for m in _rescued}
    unlisted_notes = [x for x in unlisted_notes
                      if x.split(" (")[0] not in _resc_codes]
    unlisted_notes += _rescued
    for n in unlisted_notes:
        ctx.log(n, stage="combine")
    notes += unlisted_notes
    return out, notes


def drop_unlisted(rows: list[dict], expected: list[str]) -> tuple[list[dict], list[str]]:
    """A code the document never lists is not a fixture to quote.

    17 Oct 2026 (Voco Oceanside): the delivery carried an item folder for
    TLG1313516 -- a manufacturer part page -- and for a lightology.com vendor
    cut sheet. reconcile's Rule 1 already applies this principle to TAGS, and
    even logged "most likely a manufacturer part number", yet a folder and a
    factory-sheet row were still produced. A designer pasting a manufacturer's
    own sheet into a spec set is ordinary, so this is not a Voco quirk.

    Must run AFTER recover_codes() and _merge_same_code(): before those, a row
    that will become a real code is still UNSPEC-nnn and the expected list looks
    unsatisfied.

    Three guards, all required, because `expected` is model-derived and dropping
    an item is the most destructive thing in this file:
      1. a non-empty expected list, or there is nothing to judge against;
      2. every expected code already covered -- if the list and the rows
         disagree, the list is not trustworthy here and nothing is dropped;
      3. at least one surviving row.

    Nothing is lost: these pages stay in the full redacted factory PDF. They
    simply stop being quoted as fixtures.
    """
    from .items import normalize_code
    from .reconcile import _tail_of

    exp = {normalize_code(e) for e in (expected or []) if e}
    exp.discard(None)
    if not exp or len(rows) < 2:
        return rows, []

    def listed(code: str) -> bool:
        n = normalize_code(code) or ""
        return bool(n) and (n in exp or any(_tail_of(n, e) or _tail_of(e, n) for e in exp))

    have = {normalize_code(r["code"]) or "" for r in rows}
    unmet = {e for e in exp
             if e not in have and not any(_tail_of(e, h) or _tail_of(h, e) for h in have if h)}
    if unmet:
        return rows, [f"{len(unmet)} expected code(s) are still unaccounted for "
                      f"({', '.join(sorted(unmet)[:4])}), so codes the document does not list "
                      "were left alone rather than dropped."]

    # FIX (Roka Akor, 3 Dec 2026): a vision-fallback row (origin="vision") is a real
    # fixture read off a zero-fixture image-only PDF, not a vendor part number. It has
    # no reliable schedule to be judged against, so it is never dropped as "unlisted".
    keep = [r for r in rows if listed(r["code"]) or r.get("from") == "vision"]
    if not keep or len(keep) == len(rows):
        return rows, []
    notes = []
    for r in rows:
        if r not in keep:
            pages = ", ".join(f"p{p}" for p in (r.get("pages") or [])[:4])
            notes.append(f"{r['code']} ({pages or 'no pages'}) is not one of this RFQ's "
                         f"{len(exp)} listed item codes - a manufacturer part or vendor cut "
                         "sheet, not a fixture to quote. No item folder was made for it; its "
                         "pages remain in the factory PDF.")
    return keep, notes


TYPE_STAMP = __import__("re").compile(r"TYPE\s*[:\uff1a]\s*([A-Z0-9][A-Z0-9\-\.]{0,13})", __import__("re").I)


def schedule_first(ctx: RunContext, rows: list[dict], expected: list[str],
                   pages_by_key: dict[str, list[str]],
                   paths: dict[str, "Path"]) -> tuple[list[dict], list[str], bool]:
    """Build the item list FROM the schedule, instead of from the extractor.

    18 Oct 2026 (Four Seasons Chicago, Sunny). The pipeline was extractor-first:
    the extractor emitted a row per thing that looked like an item, those rows
    BECAME the items, and the schedule was consulted only at the end to delete
    the wrong ones (drop_unlisted). Measured over 40 runs, 222 of 379 item
    folders were things the schedule never listed. Four Seasons shipped a
    38-row factory sheet of which 29 rows were vendor SKUs, a lamp socket
    (GU-24), a colour temperature (K-2700K) and an LED test standard
    (LM-79-2008). The schedule had been read correctly -- all 18 codes -- before
    any of that happened.

    So the direction is inverted here: the schedule says which fixtures exist,
    and pages are assigned to them. A page declares its own fixture when the
    vendor stamps "TYPE: KS1" on it (108 such pages across the corpus); failing
    that, a page belongs to the single scheduled code printed on it, and
    otherwise continues the previous page's fixture.

    Returns (rows, notes, applied). applied=False means this run is not a
    schedule-first case and the caller should fall back to drop_unlisted().
    """
    import copy
    import re as _re
    from .items import normalize_code
    from .reconcile import _code_pattern, recut_item, _rename

    if not expected or not pages_by_key:
        return rows, [], False
    # FIX (Roka Akor, 3 Dec 2026): rows a vision fallback read from a
    # zero-fixture, image-only PDF have no trustworthy coded schedule to be
    # gated against. Gating them here re-dropped genuinely-extracted fixtures
    # whose codes were not on the thin model-derived expected list. When the
    # extracted rows are vision-sourced, this is not a schedule-first case;
    # fall through to drop_unlisted(), which keeps rows while expected codes
    # remain unmet.
    _vision_rows = [r for r in rows if r.get('from') == 'vision']
    if _vision_rows and len(_vision_rows) == len([r for r in rows if r.get('from') in ('vision','extraction')]):
        return rows, [], False

    total_pages = sum(len(v) for v in pages_by_key.values())
    full = "\n".join("\n".join(v) for v in pages_by_key.values()).upper()
    scheduled = [e for e in expected if e and _re.search(_code_pattern(e), full, _re.I)]

    # GUARD 1. A schedule we can actually see in THIS document, and a document
    # big enough to hold one page per fixture. r20261016-082337-ffa1d3 lists 37
    # codes against 5 redacted pages: its codes live in a document this run
    # never processed, so it is not a schedule-first case.
    if len(scheduled) < 3 or total_pages < len(scheduled):
        return rows, [], False

    by_key = {code_key(e): e for e in scheduled}

    owned: dict[str, dict[str, list[int]]] = {}
    for key, pages in pages_by_key.items():
        last = None
        for i, pg in enumerate(pages, start=1):
            stamp = None
            for m in TYPE_STAMP.finditer(pg):
                k = code_key(m.group(1).upper().rstrip("."))
                if k in by_key:
                    stamp = by_key[k]
                    break
            if stamp:
                last = stamp
            else:
                here = [e for e in scheduled if _re.search(_code_pattern(e), pg, _re.I)]
                if len(here) == 1:
                    last = here[0]
            if last:
                owned.setdefault(last, {}).setdefault(key, []).append(i)

    # GUARD 2. If fewer than half the scheduled fixtures could be placed on a
    # page, our read of this document is not good enough to rebuild its item
    # list from. Leave the run to the old path rather than guess.
    if len(owned) * 2 < len(scheduled):
        return rows, [], False

    notes: list[str] = []
    out: list[dict] = []
    claimed: set[int] = set()

    for code in scheduled:
        where = owned.get(code)
        # GUARD 3. Never invent an empty folder. A scheduled fixture with no
        # pages in the document (Four Seasons KM1) is REPORTED missing by
        # missing_codes(); it does not become an item. Simulated on
        # r20261013-091541-81f771 this guard is the difference between 4 clean
        # folders and 8 folders of which 4 are empty.
        if not where:
            continue
        exact = next((r for r in rows if code_key(r.get("code")) == code_key(code)), None)
        base, created = exact, False
        if base is None:
            best, score = None, 0
            for r in rows:
                if r.get("from") != "extraction":
                    continue
                k = r.get("source_key")
                if k not in where:
                    continue
                n = len(set(p for p in (r.get("pages") or []) if isinstance(p, int)) & set(where[k]))
                if n > score:
                    best, score = r, n
            if best is None:
                continue
            base, created = best, True
        try:
            new = copy.deepcopy(base)
        except Exception as exc:  # noqa: BLE001 - never lose the run over a copy
            notes.append(f"{code}: could not be split out of {base.get('code')} ({exc}).")
            continue
        key = max(where, key=lambda k: len(where[k]))
        new["source_key"] = key
        new["pages"] = sorted(where[key])
        _rename(new, code)
        if created:
            new["needs_review"] = True
            pg = ", ".join(f"p{p}" for p in new["pages"][:4])
            notes.append(f"{code} is on this RFQ's schedule and its pages ({pg}) were inside "
                         f"{base.get('code')}'s page range, so it had no folder of its own. One was "
                         "created from the schedule. Its spec fields come from that shared row and "
                         "may be incomplete - please check this item.")
        recut_item(ctx, new, paths.get(key), notes, "schedule")
        out.append(new)
        if exact is not None:
            claimed.add(id(exact))

    # GUARD 5. Never lose a fixture the old path was already delivering.
    # Page ownership is a reading of the document and it can fail: measured on
    # r20261015-105526-bc7ecb and r20261016-111627-675649, building the item
    # list purely from owned pages silently dropped 3 real scheduled fixtures
    # between them. So a scheduled code whose pages could not be attributed
    # keeps the row the extractor gave it. This makes schedule_first a union
    # with the old result, never a subtraction from it.
    exp_keys = {code_key(e) for e in expected if e}
    placed = {code_key(r.get("code")) for r in out}
    for r in rows:
        k = code_key(r.get("code"))
        if (r.get("from") == "extraction" and id(r) not in claimed
                and k in exp_keys and k not in placed):
            out.append(r)
            placed.add(k)
            notes.append(f"{r.get('code')} is on this RFQ's schedule but its pages could not be "
                         "attributed to it from the document, so the item the extractor produced "
                         "was kept unchanged rather than dropped.")

    for r in rows:
        if r.get("from") != "extraction" and id(r) not in claimed:
            out.append(r)

    # GUARD 4. Hand back nothing and the run would deliver nothing.
    if not out:
        return rows, [], False

    dropped = [r.get("code") for r in rows
               if r.get("from") == "extraction" and id(r) not in claimed
               and code_key(r.get("code")) not in {code_key(c) for c in scheduled}]
    if dropped:
        shown = ", ".join(str(c) for c in dropped[:6]) + ("..." if len(dropped) > 6 else "")
        notes.append(f"This RFQ's schedule lists {len(scheduled)} item codes and {len(out)} item "
                     f"folders were built from it. {len(dropped)} extracted row(s) named something "
                     f"the schedule does not list ({shown}) - vendor part numbers, drivers, lamp "
                     "sockets and the like - so no folders were made for them. Their pages remain "
                     "in the factory PDF.")
    return out, notes, True


def _merge_same_code(ctx: RunContext, rows: list[dict], paths: dict[str, "Path"]) -> tuple[list[dict], list[str]]:
    """Merge rows that share the same normalised code after code recovery.

    8 Oct 2026 (Hotel Vin): the extraction service sometimes splits one item
    across multiple fixture_ids (e.g. page 3 and page 5 both belong to LT-05
    but came back as two separate rows).  After recover_codes renames them,
    they share a key and should be one row with all pages grouped.
    """
    from .reconcile import split_pdf, split_pdf_multi

    notes: list[str] = []
    by_key: dict[str, list[dict]] = {}
    order: list[str] = []
    for r in rows:
        k = code_key(r["code"])
        if k not in by_key:
            order.append(k)
            by_key[k] = []
        by_key[k].append(r)
    out: list[dict] = []
    for k in order:
        group = by_key[k]
        if len(group) < 2:
            out.append(group[0])
            continue
        # Pick the best-filled row as the base; fold others into it.
        def _field_count(r):
            return sum(1 for f in TEXT_FIELDS if sb.value(r["fx"], f) not in (None, ""))
        group.sort(key=_field_count, reverse=True)
        base = group[0]
        base_key = base.get("source_key")
        all_pages: set[int] = set()
        all_drawing: set[int] = set()
        # 11 Oct 2026: pages of a document other than the base's are kept under
        # that document's key. Unioned into one flat list they were looked up
        # in the base's PDF, which silently dropped them from the item PDF and
        # pulled another item's page in as the drawing.
        extra_pages: dict[str, set] = {}
        extra_drawing: dict[str, set] = {}
        for r in group:
            rkey = r.get("source_key")
            if rkey == base_key:
                all_pages.update(r.get("pages") or [])
                all_drawing.update(r.get("drawing_pages") or [])
            elif rkey:
                extra_pages.setdefault(rkey, set()).update(r.get("pages") or [])
                extra_drawing.setdefault(rkey, set()).update(r.get("drawing_pages") or [])
            for k2, ps in (r.get("extra_pages") or {}).items():
                (all_pages if k2 == base_key else extra_pages.setdefault(k2, set())).update(ps)
            for k2, ps in (r.get("extra_drawing_pages") or {}).items():
                (all_drawing if k2 == base_key else extra_drawing.setdefault(k2, set())).update(ps)
            if r is not base:
                for f in TEXT_FIELDS:
                    if sb.value(base["fx"], f) in (None, "") and sb.value(r["fx"], f) not in (None, ""):
                        base["fx"].fields[f] = r["fx"].fields[f]
                if not base.get("item_image") and r.get("item_image"):
                    base["item_image"] = r["item_image"]
                    base["fx"].image_path = r["fx"].image_path
        base["pages"] = sorted(all_pages)
        base["drawing_pages"] = sorted(all_drawing)
        base["extra_pages"] = {k: sorted(v) for k, v in extra_pages.items() if v}
        base["extra_drawing_pages"] = {k: sorted(v) for k, v in extra_drawing.items() if v}
        # Rebuild the item PDF with all pages, from every document it is in.
        parts = [(paths.get(base_key), base["pages"])]
        parts += [(paths.get(k), ps) for k, ps in base["extra_pages"].items()]
        parts = [(p, ps) for p, ps in parts if p and ps]
        if parts:
            dest = ctx.run_dir / "extraction" / base["source_key"] / "merged" / f"{base['code']}.pdf"
            try:
                if split_pdf_multi(parts, dest):
                    base["item_pdf"] = ctx.rel(dest)
            except Exception:  # noqa: BLE001 - fall back to the base document alone
                try:
                    if split_pdf(paths.get(base_key), base["pages"], dest):
                        base["item_pdf"] = ctx.rel(dest)
                except Exception:  # noqa: BLE001
                    pass
        merged_codes = ", ".join(r["code"] for r in group[1:])
        notes.append(f"{base['file']}: merged {len(group)} rows for {base['code']} "
                     f"(pages {base['pages']}); absorbed {merged_codes}.")
        out.append(base)
    return out, notes


# A "Notes:" block on an item's spec page, up to the next "Label:" line ("UL Listing:") or the page footer.
_NOTES_LABEL = re.compile(r"(?im)^[ \t]*(?:general\s+|item\s+|additional\s+)?notes?[ \t]*:[ \t]*")
_NEXT_LABEL = re.compile(r"^[ \t]*[A-Z][A-Za-z/&().' ]{1,38}:(?:\s|$)")
_FOOTER = re.compile(r"^\s*(?:page\s+\d+\b|www\.|https?://|[\w.+-]+@[\w-]+\.)", re.I)
_BOILER = re.compile(r"\b(?:warrant(?:y|ies)|terms\s+and\s+conditions|payment|invoice|freight|f\.?o\.?b\b|lead\s*time|"
                     r"guidelines\s+noted\s+above|copyright|all\s+rights\s+reserved)", re.I)
# "PER MARRIOTT STANDARDS FOR LIGHT LEVELS: ..." -> "LIGHT LEVELS: ...": the requirement stays, the brand lead-in goes.
_PER_STANDARD = re.compile(r"^PER\s+(?:[A-Z0-9&'.\-]+\s+){1,3}?(?:BRAND\s+)?(?:(?:STANDARDS?|GUIDELINES?|REQUIREMENTS?)"
                           r"\s+(?:FOR\s+)?|MEASURES?\s+OF\s+)", re.I)


def page_note_lines(text: str) -> list[str]:
    """The bullet lines of the page's "Notes:" block, each joined across its wrapped lines."""
    m = _NOTES_LABEL.search(text or "")
    if not m:
        return []
    bullets: list[str] = []
    for line in text[m.end():].replace("\r", "").split("\n"):
        if _NEXT_LABEL.match(line) or _FOOTER.match(line) or len(bullets) >= 8:
            break
        s = line.strip()
        if not s:
            continue
        if s.startswith(("-", "•", "*", "–")) or not bullets:
            bullets.append(s.lstrip("-•*– ").strip())
        else:
            bullets[-1] = f"{bullets[-1]} {s}"
    out = []
    for b in bullets:
        b = _PER_STANDARD.sub("", re.sub(r"\s+", " ", b)).strip(" ;")
        if len(b) >= 8 and not _BOILER.search(b):
            out.append(b[:300])
    return out


def _sig(text: str) -> set[str]:
    """Significant words, stemmed to 6 letters (SCRATCHING = SCRATCH)."""
    return {w[:6] for w in re.findall(r"[A-Z0-9]{3,}", (text or "").upper())
            if w not in {"THE", "AND", "FOR", "WITH", "ARE", "BE", "TO", "OF", "PER", "ALL", "NEW"}}


def keep_page_notes(rows: list[dict], pages_by_key: dict[str, list[str]]) -> list[str]:
    """7 Oct 2026 (Houston QA, LT-80): Claude's NOTES answer is capped at ~200 characters and picks a few
    requirements, so a factory-relevant line on the spec page ("WATTAGE OF EXISTING CORRIDOR SCONCE TO BE CONFIRMED.
    NEW SCONCE TO MEET OR EXCEED LIGHT OUTPUT.") was dropped. Every line of the item's own "Notes:" block that the
    row's NOTES do not already carry (most of its words present) is appended. Names are scrubbed later as usual."""
    notes = []
    for r in rows:
        texts = pages_by_key.get(r.get("source_key")) or []
        if not texts or r.get("from") not in (None, "extraction"):
            continue
        lines: list[str] = []
        for p in r.get("pages") or []:
            if isinstance(p, int) and 1 <= p <= len(texts):
                lines += [ln for ln in page_note_lines(texts[p - 1]) if ln not in lines]
        if not lines:
            continue
        have = sb.value(r["fx"], "notes") or ""
        added = []
        for ln in lines:
            words = _sig(ln)
            if not words or len(words & _sig(have + " " + " ".join(added))) / len(words) >= 0.7:
                continue
            added.append(ln.rstrip(".") + ".")
        if added:
            sb.put(r["fx"], "notes", " ".join([have.strip()] * bool(have.strip()) + added))
            notes.append(f"{r['code']}: kept {len(added)} line(s) of the spec page's Notes that the row was missing")
    return notes


# MOUNTING that names only a lamp base ("TYPE A E26 MEDIUM BASE") is lamping, not how the fixture mounts.
_BASE_TOKEN = re.compile(r"\b(?:E\s?(?:10|11|12|14|17|26|27|39|40)|GU?\s?(?:4|5\.3|9|10|24)|G\s?(?:4|9)|MR\s?1[16]|"
                         r"BI-?PIN|(?:MEDIUM|MED\.?|CANDELABRA|CANDELABRUM|INTERMEDIATE|MOGUL|EDISON|BAYONET)\s+BASE|"
                         r"(?:A|BR|PAR|ST|G)\s?\d{2}|T\s?\d{1,2})\b", re.I)
_BASE_FILLER = re.compile(r"\b(?:TYPE|BASE|SCREW|SOCKET|LAMP|BULB|LED|SHAPE|STANDARD|MEDIUM|MED|A|[\d.]+\s*W|"
                          r"\d{4}\s*K|DIMMABLE|WARM|WHITE|AND|OR|WITH)\b", re.I)


def clean_mounting(rows: list[dict]) -> list[str]:
    notes = []
    for r in rows:
        m = sb.value(r["fx"], "mounting")
        if not m or not _BASE_TOKEN.search(str(m)):
            continue
        rest = _BASE_FILLER.sub(" ", _BASE_TOKEN.sub(" ", str(m)))
        if re.search(r"[A-Za-z]{2,}", rest):
            continue  # real mounting words alongside the base ("WALL MOUNTED; E26 SOCKET") -- leave it
        lamp = sb.value(r["fx"], "lamping") or ""
        if not _sig(m) <= _sig(lamp):
            sb.put(r["fx"], "lamping", f"{lamp.strip()}; {m}" if lamp.strip() else str(m))
        sb.put(r["fx"], "mounting", None)
        notes.append(f"{r['code']}: MOUNTING '{m}' is a lamp base, not a mounting; moved to LAMPING")
    return notes


# A drawing's title block: "DRAWN BY:", "CHECKED BY:", or a scale VALUE ("SCALE: 3"=1'-0"", "Scale: NTS", "1:10").
# Spec text such as "submit scaled shop drawings" or "draw bulb to scale" does not match.
_TITLE_BLOCK = re.compile(
    r"\b(?:DRAWN|CHECKED)\s*BY\b|\bSCALE\s*[:=]?\s*(?:\d+(?:\s*/\s*\d+)?\s*(?:\"|”|″|'')\s*=\s*\d+\s*['’′]"
    r"|N\.?\s?T\.?\s?S\b|1\s*:\s*\d+\b|FULL\s+SIZE)", re.I)


def add_title_block_pages(rows: list[dict], pages_by_key: dict[str, list[str]]) -> list[str]:
    """7 Oct 2026 (Houston QA, DKMDL-501-LT delivered without its drawing): Claude's drawing_pages answer varies run
    to run, and the image payload cap can drop an item's last page -- often the drawing -- before Claude sees it. A
    page of the item's OWN that carries a drawing title block is a drawing of that item, whatever Claude said. A
    page that prints another row's code and not this one is left alone. Adds pages, never removes Claude's."""
    from .reconcile import _code_pattern

    notes = []
    for r in rows:
        texts = pages_by_key.get(r.get("source_key")) or []
        if not texts or not r.get("code"):
            continue
        mine = _code_pattern(r["code"])
        others = [_code_pattern(x["code"]) for x in rows if x is not r and x.get("code")
                  and x.get("source_key") == r.get("source_key") and code_key(x["code"]) != code_key(r["code"])]
        found = []
        for p in r.get("pages") or []:
            if not isinstance(p, int) or not 1 <= p <= len(texts) or not _TITLE_BLOCK.search(texts[p - 1]):
                continue
            t = texts[p - 1]
            if not re.search(mine, t, re.I) and any(re.search(o, t, re.I) for o in others):
                continue
            found.append(p)
        have = set(r.get("drawing_pages") or [])
        new = sorted(set(found) - have)
        if new:
            r["drawing_pages"] = sorted(have | set(new))
            notes.append(f"{r['code']}: drawing title block on page(s) {', '.join(map(str, new))}; saved as the "
                         "item's drawing" + ("s" if len(r["drawing_pages"]) > 1 else ""))
    return notes


def scrub_entities(ctx: RunContext, redact_out: dict, project_name: str | None) -> list[dict]:
    """The redactor's names PLUS every variant it matched in the documents ("InterCon TSQ", "IHG-MR", the
    designer's street address and website), read from its report. The redactor returns only one name per
    party; the variants live in the report's "register variant '…'" reasons."""
    import csv

    ents = [dict(e) for e in redact_out.get("scrub_entities") or []]
    by_id = {f"E{i}": e for i, e in enumerate(redact_out.get("entities") or [], 1)}
    extra: dict[str, set[str]] = {}
    rep = ((redact_out.get("files") or {}).get("report") or {}).get("path")
    if rep and (ctx.run_dir / rep).exists():
        try:
            with open(ctx.run_dir / rep, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    m = re.search(r"register variant '([^']{4,120})'", row.get("why") or "")
                    ent = by_id.get((row.get("entity") or "").strip())
                    if m and ent is not None:
                        extra.setdefault(ent.get("name") or "", set()).add(m.group(1))
        except (OSError, csv.Error) as exc:
            ctx.log(f"Redaction report unreadable for name variants ({exc})", stage="combine", level="warn")
    for e in ents:
        e["variants"] = sorted(set(e.get("variants") or []) | extra.get(e.get("name") or "", set()))
    if project_name:
        ents.append({"type": "project", "name": project_name})
    return ents


STOP_WORDS = {"THE", "AND", "FOR", "WITH", "OF", "IN", "ON", "AT", "TO", "A", "AN", "EACH", "PER", "QTY", "QUANTITY",
              "CUSTOM", "NEW", "LIGHT", "LIGHTS", "LIGHTING", "FIXTURE", "ITEM", "TYPE", "SPEC", "SPECS", "PDF",
              "PLEASE", "QUOTE", "ALL", "AREA", "ROOM"}


def short_name(text: str | None, words: int = 6) -> str:
    """'Otto's Custom Chandelier — bespoke single-tier ring…' -> "Otto's Custom Chandelier"."""
    s = re.split(r"\s[—–-]\s|[,;:(]", str(text or ""), maxsplit=1)[0]
    return " ".join(s.split()[:words])


def sig_words(*texts) -> set[str]:
    """Significant words, singular: 'Bull Silhouettes: 36' -> {'BULL', 'SILHOUETTE'}."""
    out = set()
    for t in texts:
        for w in _norm(t).split():
            if w.isdigit() or len(w) < 3 or w in STOP_WORDS:
                continue
            out.add(w[:-1] if w.endswith("S") and not w.endswith("SS") and len(w) > 3 else w)
    return out - STOP_WORDS


def row_words(r: dict) -> set[str]:
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", str(r.get("file") or ""))
    return sig_words(sb.value(r["fx"], "fixture_type"), sb.value(r["fx"], "description"), r.get("folder"), stem)


def rows_from_vision(ctx: RunContext, key: str, d: dict, used=None) -> list[dict]:
    """Rows Claude read from the page images of a document the extraction service found no fixtures in."""
    from .bodyspec import folder_name_for

    vis = d["vision"]
    rows = []
    for i, it in enumerate(vis["fixtures"], 1):
        values = {"fixture_type": it.get("fixture_type"), "spec_number": it.get("code"),
                  "description": it.get("description"), "material": it.get("material"), "finish": it.get("finish"),
                  "lamping": it.get("lamping"), "dimensions_spec": it.get("dimensions"), "shade": it.get("shade"),
                  "mounting": it.get("mounting"), "quantity": it.get("quantity"), "notes": it.get("notes")}
        name = it.get("name") or short_name(it.get("description")) or it.get("fixture_type")
        folder = folder_name_for({"code": it.get("code"), "name": name}, i,
                                 set(used or ()) | {r["folder"] for r in rows if r.get("folder")})
        img = vis.get("image")
        fx = sb.fixture_from_fields(folder, values, str(ctx.run_dir / img) if img else None)
        row = _row(fx, code=it.get("code") or folder, source_key=key, source_name=d["name"], file_id=d.get("file_id"),
                   item_pdf=vis.get("source_pdf"), item_image=img, origin="vision")
        row["folder"] = folder
        row["qty_doc"] = it.get("quantity")
        row["drawing_pages"] = list(it.get("drawing_pages") or [])
        rows.append(row)
    return rows


def rows_from_unmatched_body(ctx: RunContext, body: dict, extract_out: dict, rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Fixtures the email describes that no document row covers (e.g. the document was a picture the extraction
    service and Claude could not read as a fixture). Added when a document with no fixtures matches the fixture by
    name, or when the email line itself carries dimensions or a finish; otherwise noted for review."""
    from .bodyspec import folder_name_for
    from .extract import render_first_page

    added, notes = [], []
    empty_docs = [(k, d) for k, d in (extract_out.get("docs") or {}).items() if not d.get("fixture_count")]
    for i, f in enumerate(body.get("fixtures") or [], 1):
        fields = f.get("fields") or {}
        desc = fields.get("description") or f.get("text") or ""
        head = sig_words(" ".join(desc.split()[:6]))
        if f.get("code") and match_code(f["code"], [r["code"] for r in rows + added if r.get("code")]):
            continue  # the email talks about an item the documents already have (a change, not a new item)
        if not head or any(head & row_words(r) for r in rows + added):
            continue
        doc = next(((k, d) for k, d in empty_docs
                    if head & sig_words(re.sub(r"\.[A-Za-z0-9]+$", "", d.get("name") or ""))), None)
        if doc is None and not (f.get("dimensions") or f.get("finish")):
            notes.append(f"The email describes {desc[:80]!r} but no document row covers it and it has no dimensions "
                         "or finish, so it was not added to the sheet.")
            continue
        values = {"fixture_type": None, "spec_number": f.get("code"), "description": desc,
                  "material": fields.get("material"), "finish": fields.get("finish"),
                  "dimensions_spec": fields.get("dimensions"), "shade": fields.get("shade"),
                  "quantity": f.get("qty"), "notes": "From the email body" + (f"; see {doc[1]['name']}" if doc else "")}
        folder = folder_name_for({"code": f.get("code"), "name": short_name(desc)}, i,
                                 {r["folder"] for r in rows + added if r.get("folder")})
        pdf, img = None, None
        if doc:
            src = next((x for x in ctx.load_output("redact").get("docs", []) if x.get("key") == doc[0]), None)
            if src:
                pdf = src["path"]
                dest = ctx.run_dir / "extraction" / doc[0] / "body_item_page1.jpg"
                try:
                    render_first_page(ctx.run_dir / pdf, dest)
                    img = ctx.rel(dest)
                except Exception as exc:  # noqa: BLE001 - the row is still useful without a picture
                    ctx.log(f"{doc[1]['name']}: page image failed ({exc})", stage="combine", level="warn")
        fx = sb.fixture_from_fields(folder, values, str(ctx.run_dir / img) if img else None)
        row = _row(fx, code=f.get("code") or folder, source_key=doc[0] if doc else "body",
                   source_name=doc[1]["name"] if doc else "email body", file_id=doc[1].get("file_id") if doc else None,
                   item_pdf=pdf, item_image=img, origin="body")
        row["folder"] = folder
        row["qty_doc"] = None
        if f.get("qty"):
            row["qty_body"] = f["qty"]
            row["qty_source"] = f"body ({SOURCE_TITLES.get(f.get('source'), f.get('source') or 'email')})"
            row["qty_body_text"] = (f.get("text") or "")[:200]
        added.append(row)
        ctx.log(f"Added from the email body: {desc[:90]!r}" + (f" (document: {doc[1]['name']})" if doc else ""),
                stage="combine")
    return added, notes


def rows_from_body(ctx: RunContext, redact_out: dict) -> list[dict]:
    rows = []
    for d in redact_out.get("docs", []):
        if d["source"] != "generated" or not d.get("readable"):
            continue
        it = d["item"]
        opts = it.get("options") or []
        notes = it.get("notes")
        values = {"fixture_type": it.get("fixture_type"), "spec_number": it.get("code"),
                  "description": it.get("description") or it.get("name"), "material": it.get("material"),
                  "finish": it.get("finish"), "lamping": it.get("lamping"), "dimensions_spec": it.get("dimensions"),
                  "shade": it.get("shade"), "switch_type": it.get("switch_type"), "cord_color": it.get("cord_color"),
                  "mounting": it.get("mounting"), "quantity": it.get("quantity"), "notes": notes}
        photo = d["photos"][0] if d.get("photos") else None
        fx = sb.fixture_from_fields(d["folder"], values, str(ctx.run_dir / photo) if photo else None)
        row = _row(fx, code=it.get("code") or d["folder"], source_key=d["key"], source_name="email body",
                   file_id=None, item_pdf=d["path"], item_image=photo, origin="body")
        # 16 Oct 2026 (SYNDICATE MULTI FAMILY): a photo lifted from the email IS
        # the product picture - it is simply not a crop. Without this flag it was
        # labelled "item_page_image" below, the kind deliver.py keeps on the
        # server, so all three item folders shipped with no picture at all.
        row["image_is_product"] = bool(photo)
        row["options"] = [f"OPTION {i}: {o}" for i, o in enumerate(opts, 1)] if len(opts) > 1 else []
        row["extra_photos"] = d.get("photos", [])[1:]
        row["ref_photos"] = d.get("ref_photos", [])
        row["spec_photos"] = d.get("spec_photos", [])
        row["folder"] = d["folder"]
        row["qty_doc"] = None
        if it.get("quantity"):
            row["qty_body"] = it["quantity"]
            row["qty_source"] = f"body ({SOURCE_TITLES.get(it.get('source'), it.get('source') or 'email')})"
            row["qty_body_text"] = (it.get("text") or "")[:200]
        rows.append(row)
    return rows


def dedupe(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """First occurrence wins; blanks are filled from later duplicates; option variants fold into
    one row; a real conflict keeps both rows. Returns (rows, duplicates, conflicts)."""
    kept: list[dict] = []
    by_key: dict[str, list[dict]] = {}
    dups, conflicts = [], []
    for r in rows:
        if not r["key"]:
            kept.append(r)
            continue
        group = by_key.setdefault(r["key"], [])
        match = next((g for g in group if same_item(g["fx"], r["fx"], g["code"], r["code"])), None)
        if match is None:
            if group:
                r["conflict_with"] = group[0]["code"]
                conflicts.append({"code": r["code"], "file": r["file"], "first": group[0]["code"],
                                  "first_file": group[0]["file"]})
            group.append(r)
            kept.append(r)
            continue
        diff = option_diff(match["fx"], r["fx"])
        if diff:
            if not match["options"]:
                first = {k: sb.value(match["fx"], k) for k in OPTION_FIELDS if k in diff}
                match["options"].append("OPTION 1: " + "; ".join(f"{k.upper()}: {v}" for k, v in first.items()))
            match["options"].append(f"OPTION {len(match['options']) + 1}: "
                                    + "; ".join(f"{k.upper()}: {v}" for k, v in diff.items()))
        for k in TEXT_FIELDS + ("quantity",):
            if sb.value(match["fx"], k) in (None, "") and sb.value(r["fx"], k) not in (None, ""):
                match["fx"].fields[k] = r["fx"].fields[k]
                match["filled_from"].append(f"{k} from {r['file']}")
        if not match["item_image"] and r["item_image"]:
            match["item_image"] = r["item_image"]
            match["fx"].image_path = r["fx"].image_path
        if not match["item_pdf"] and r["item_pdf"]:
            match["item_pdf"] = r["item_pdf"]
        match["also_in"].append(r["file"])
        dups.append({"code": r["code"], "file": r["file"], "kept": match["code"], "kept_file": match["file"],
                     "options": bool(diff)})
    return kept, dups, conflicts


def sum_split_quantities(stmts: list[dict]) -> list[dict]:
    """Decision 4 Oct 2026 (Houston Grand Hotel): the same code listed in several room/area tables ("LT-01 ... 168
    (King)", "LT-01 ... 53 (Double King)") is ONE item whose quantity is the total, 221. The body reader already
    drops superseded revisions, so coded statements still repeated are parts to add up. A statement repeated word
    for word is counted once."""
    out: list[dict] = []
    groups: dict[str, list[dict]] = {}
    for q in stmts:
        if q.get("code") and isinstance(q.get("qty"), int):
            groups.setdefault(code_key(q["code"]), []).append(q)
        else:
            out.append(q)
    for parts in groups.values():
        uniq = list({(p["qty"], (p.get("text") or "").strip().lower()): p for p in parts}.values())
        if len(uniq) == 1:
            out.append(uniq[0])
            continue
        total = sum(p["qty"] for p in uniq)
        out.append({**uniq[0], "qty": total,
                    "text": f"{total} = " + " + ".join(f"{p['qty']} ({(p.get('text') or '')[:60]})" for p in uniq),
                    "parts": [p["qty"] for p in uniq]})
    return out


def apply_model_room(rows: list[dict], body: dict) -> list[str]:
    """Decision 4 Oct 2026: when the email asks for model-room AND production pricing, the sheet's QTY is the
    production quantity and each item's model-room quantity is written into NOTES ("MODEL ROOM QTY: 2") so the
    factory can quote both. MODEL ROOM COST (Q) itself stays blank for the client (3 Oct)."""
    mr = body.get("model_room") or {}
    if not mr.get("requested"):
        return []
    stmts = sum_split_quantities([q for q in mr.get("quantities") or [] if q.get("code")])
    codes = [r["code"] for r in rows if r.get("code")]
    notes = []
    for q in stmts:
        m = match_code(q["code"], codes)
        targets = [r for r in rows if r["code"] == m] if m else [r for r in rows if r["key"] == code_key(q["code"])]
        if len(targets) != 1:
            notes.append(f"Model-room quantity for {q['code']} ({q['qty']}) matches no single sheet item.")
            continue
        r = targets[0]
        r["qty_model_room"] = q["qty"]
        prev = sb.value(r["fx"], "notes")
        sb.put(r["fx"], "notes", "; ".join(x for x in [prev, f"MODEL ROOM QTY: {q['qty']}"] if x))
    return notes



# A code followed (or preceded) by a quantity, as summary/schedule tables print it.
# "MR2-502 ..... QTY 200", "GR-500  200", "200  GR-500", "DF-06: 4 pcs". The code
# shape matches classify.CODE_RE; qty is a small positive integer, optionally "pcs"/"ea".
_SUMMARY_CODE = r"[A-Z]{1,6}\d{0,2}(?:-[A-Z0-9]{1,4})+|[A-Z]{1,4}\d{2,4}[A-Z]?"
_SUMMARY_QTY_LABEL = re.compile(
    r"\b(?P<code>" + _SUMMARY_CODE + r")\b[^\n\d]{0,40}?\b(?:qty|quantity|count|total)\b[^\d]{0,8}(?P<qty>\d{1,5})\b",
    re.I)
_SUMMARY_CODE_THEN_QTY = re.compile(
    r"\b(?P<code>" + _SUMMARY_CODE + r")\b[ \t.:|>\-]{1,}(?P<qty>\d{1,5})\b(?:\s*(?:pcs|pieces|units|ea|nos?)\b)?",
    re.I)
_SUMMARY_QTY_THEN_CODE = re.compile(
    r"\b(?P<qty>\d{1,5})\b\s*(?:pcs|pieces|units|ea|nos?)?[ \t.:|>x\-]{1,}(?P<code>" + _SUMMARY_CODE + r")\b",
    re.I)
# A schedule-table ROW: a code at the start of the line, then description text, then a
# quantity as the LAST number on the line. Only trusted when a QTY column is present
# (otherwise a trailing dimension could be mistaken for a count). Dimensions usually
# carry a unit (", in, mm, dia, x) right after the number; a bare integer at line end
# in a QTY-column table is the count.
_SUMMARY_ROW = re.compile(
    r"^[ \t|>]*(?P<code>" + _SUMMARY_CODE + r")\b.*?(?<![\d.])(?P<qty>\d{1,5})\s*(?:pcs|pieces|units|ea|nos?)?\s*$",
    re.I | re.M)
# Words near a column of numbers that mean "this is a quantity column", so a bare
# "CODE   200" row in a schedule is read as a quantity even without a per-row label.
_QTY_COLUMN_HINT = re.compile(r"\b(qty|quantity|count|no\.?\s*of|total\s*qty|# req)\b", re.I)


def summary_table_quantities(ctx, extract_out, doc_paths):
    """{code_key: {"qty": int, "text": quote, "where": file}} from schedule / summary tables.

    The summary table may sit at the top, at the end, or be a whole separate attachment;
    all of its text is in the document, so this scans the full text of every document the
    classifier called a fixture_schedule (and, as a fallback, any document whose text shows a
    clear quantity column). A quantity can appear anywhere in the file, not just a header.
    """
    from .reconcile import page_texts
    from .items import code_key as _ck
    out: dict[str, dict] = {}
    docs = extract_out.get("docs") or []
    label_by_key = {d.get("key"): (d.get("label") or "") for d in docs}
    name_by_key = {d.get("key"): (d.get("name") or "") for d in docs}

    def consider(key, text, forced):
        if not text:
            return
        has_col = bool(_QTY_COLUMN_HINT.search(text))
        if not (forced or has_col):
            return
        where = name_by_key.get(key) or key or "summary table"
        rxs = [_SUMMARY_QTY_LABEL, _SUMMARY_CODE_THEN_QTY, _SUMMARY_QTY_THEN_CODE]
        if has_col:
            rxs.append(_SUMMARY_ROW)  # code .... description .... COUNT (column layout)
        for rx in rxs:
            for m in rx.finditer(text):
                code = m.group("code").upper()
                try:
                    qty = int(m.group("qty"))
                except (TypeError, ValueError):
                    continue
                if qty <= 0 or qty > 100000:
                    continue
                k = _ck(code)
                # First clear hit per code wins; a labelled ("QTY") hit upgrades a bare one.
                prev = out.get(k)
                labelled = rx in (_SUMMARY_QTY_LABEL, _SUMMARY_ROW)
                if prev is None or (labelled and not prev.get("labelled")):
                    line = next((ln for ln in text.splitlines() if code in ln.upper()), code)
                    out[k] = {"qty": qty, "code": code, "text": line.strip()[:160],
                              "where": where, "labelled": labelled}

    for key, path in (doc_paths or {}).items():
        forced = label_by_key.get(key) == "fixture_schedule"
        try:
            text = "\n".join(page_texts(path)) if path and path.exists() else ""
        except Exception:  # noqa: BLE001
            text = ""
        consider(key, text, forced)
    return out


def apply_quantities(rows: list[dict], body: dict, drop: set[str] | None = None, summary: dict | None = None) -> list[dict]:
    """Body quantities win over the document. Both values and the provenance are recorded.

    A statement with a code goes to that code. Otherwise it goes to the one row whose words it shares
    ("Bull Silhouettes: 36" -> the bull silhouette row); a lone statement with a lone row goes to that row.
    When it names several rows of the same document (two variants of one design) the total is recorded in
    their notes instead of being copied to each."""
    drop = drop or set()
    for r in rows:
        q = sb.value(r["fx"], "quantity")
        if r["from"] == "extraction":
            r["qty_doc"] = q if isinstance(q, int) else None
    unassigned = []
    codes = [r["code"] for r in rows if r["code"]]
    room_counts = {m.get("rooms") for m in body.get("room_multipliers") or []}
    stmts = [q for q in body.get("quantities") or []  # a room count is a multiplier, never an item quantity
             if not (q.get("qty") in room_counts and re.search(rf"\b{q.get('qty')}\s*(?:guest\s*)?(?:rooms?|guestrooms?|keys|units|suites)\b",
                                                                 q.get("text") or "", re.I))]
    stmts = sum_split_quantities(stmts)
    uncoded = [q for q in stmts if not q.get("code")]
    words = {id(r): row_words(r) - drop for r in rows}
    for q in stmts:
        qty = q.get("qty")
        if not isinstance(qty, int) or qty <= 0:
            unassigned.append({**q, "why": "not a positive whole number"})
            continue
        targets: list[dict] = []
        if q.get("code"):
            m = match_code(q["code"], codes)
            if m:
                targets = [r for r in rows if r["code"] == m]
            else:
                k = code_key(q["code"])
                targets = [r for r in rows if r["key"] == k]
        else:
            qw = sig_words(re.sub(r"\d+", " ", q.get("text") or ""), q.get("fixture")) - drop
            scored = [(len(qw & words[id(r)]), r) for r in rows]
            best = max((s for s, _ in scored), default=0)
            if best > 0:
                targets = [r for s, r in scored if s == best]
            elif len(rows) == 1 and len(uncoded) == 1:
                targets = rows
        if len(targets) > 1 and not q.get("code") and len({t["source_key"] for t in targets}) == 1:
            for t in targets:
                notes = sb.value(t["fx"], "notes")
                sb.set_value(t["fx"], "notes", "; ".join(x for x in [notes, f"Email quantity for this group: "
                                                                     f"'{q.get('text') or qty}' (split not stated)"] if x))
            unassigned.append({**q, "why": f"total for {len(targets)} variants of one design (noted on each row)"})
            continue
        if len(targets) != 1:
            unassigned.append({**q, "why": "matches no item" if not targets else "matches several items"})
            continue
        t = targets[0]
        src = SOURCE_TITLES.get(q.get("source"), q.get("source"))
        t["qty_body"] = qty
        t["qty_body_text"] = q.get("text")
        t["qty_source"] = f"body ({src})"
        sb.set_quantity(t["fx"], qty, f"email body: {q.get('text') or qty}"[:200])
    for r in rows:
        if r["from"] == "body" and r.get("qty_body") and sb.value(r["fx"], "quantity") in (None, ""):
            sb.set_quantity(r["fx"], r["qty_body"], f"email body: {r.get('qty_body_text') or r['qty_body']}"[:200])
    unassigned += apply_room_multipliers(rows, body, words, drop)
    # Attach the summary/schedule-table quantity to each row it names.
    summary = summary or {}
    if summary:
        for r in rows:
            hit = summary.get(code_key(r.get("code"))) if r.get("code") else None
            if hit:
                r["qty_summary"] = hit["qty"]
                r["qty_summary_text"] = hit.get("text")
    # One value per cell, by priority Summary > Email > Spec. Record every present
    # source so a disagreement between two PRESENT sources can be flagged. The cell
    # never holds two numbers: only the winner is written.
    for r in rows:
        s = r.get("qty_summary")
        b = r.get("qty_body")
        d = r.get("qty_doc")
        # Document/spec value currently on the sheet (set by extraction/room multipliers).
        # Priority: email body (the forwarder's own note) first, then the summary/
        # schedule table, then the spec sheet. One value per cell; highest present wins.
        present = [("email body", b), ("summary", s), ("spec sheet", d)]
        present = [(name, v) for name, v in present if isinstance(v, int)]
        r["qty_conflict"] = None
        if not present and not r.get("qty_rooms"):
            r["qty_source"] = r.get("qty_source")
            continue
        if present:
            win_name, win_val = present[0]  # summary first, then email, then spec
            distinct = {v for _, v in present}
            if len(distinct) > 1:
                r["needs_review"] = True
                parts = "; ".join(f"{name} {v}" for name, v in present)
                r["qty_conflict"] = (r.get("code") or r.get("name") or "item", win_name, win_val, parts)
            # Write the single winning value unless it is already what the sheet shows.
            if sb.value(r["fx"], "quantity") != win_val:
                sb.set_quantity(r["fx"], win_val, f"{win_name}: {win_val}"[:200])
            r["qty_source"] = win_name
            r["body_overrode"] = win_name != "spec sheet" and d is not None and d != win_val
    return unassigned


def apply_room_multipliers(rows: list[dict], body: dict, words: dict, drop: set[str]) -> list[dict]:
    """Decision 27 Sep (Jordan with the team): when the email gives a room count for named items, each named item's
    QTY = its per-room quantity (the document's QTY, 1 if the document has none) x rooms. A quantity the email states
    for that item wins; a room count that names no item is ignored upstream; model-room RFQs multiply too."""
    unassigned = []
    codes = [r["code"] for r in rows if r["code"]]
    for m in body.get("room_multipliers") or []:
        rooms = m.get("rooms")
        if not isinstance(rooms, int) or rooms < 2:
            continue
        hit: list[dict] = []
        for name in m.get("items") or []:
            code = match_code(name, codes) if any(ch.isdigit() for ch in name) else None
            if code:
                targets = [r for r in rows if r["code"] == code]
            else:
                w = sig_words(name) - drop
                scores = [(len(w & words[id(r)]), r) for r in rows] if w else []
                best = max((sc for sc, _ in scores), default=0)
                targets = [r for sc, r in scores if best and sc == best]
            if not targets:
                unassigned.append({"qty": rooms, "text": m.get("text"), "code": None,
                                   "why": f"room count: no item matches {name!r}"})
            hit += [t for t in targets if t not in hit]
        for r in hit:
            if r.get("qty_body") is not None or r.get("qty_rooms"):
                continue  # an explicit email quantity for this item wins
            per = r.get("qty_doc") if isinstance(r.get("qty_doc"), int) and r.get("qty_doc") > 0 else None
            base = per or 1
            r["qty_rooms"], r["qty_per_room"] = rooms, base
            r["qty_source"] = f"{'document' if per else '1 (assumed)'} per room x {rooms} rooms (email)"
            sb.set_quantity(r["fx"], base * rooms, f"{base} per room x {rooms} rooms: {m.get('text') or ''}"[:200])
            note = (f"QTY = {base} per room x {rooms} rooms" + ("" if per else " (1 per room assumed: the document "
                    "gives no quantity)") + f"; email: '{(m.get('text') or '')[:120]}'")
            old = sb.value(r["fx"], "notes")
            sb.set_value(r["fx"], "notes", "; ".join(x for x in [old, note] if x))
    return unassigned


CCT_RE = re.compile(r"\b(\d{4})\s?K\b", re.I)
CHANGE_KEYS = {"finish": "finish", "material": "material", "lamping": "lamping", "shade": "shade",
               "mounting": "mounting", "dimensions": "dimensions_spec"}


def apply_changes(ctx: RunContext, rows: list[dict], body: dict) -> list[str]:
    """Decision 4 Oct 2026 (MonteCedro): a change the client asks for to an item already in the documents
    ("DF-02 to DF-06 at 3000K", "DF-06 in bronze instead of satin brass") is applied to that row — the email is
    newer than the document — and written into NOTES so the factory sees what was revised. Quantities are
    handled by apply_quantities. Returns review notes for changes that match no single item."""
    notes: list[str] = []
    codes = [r["code"] for r in rows if r.get("code")]
    for ch in body.get("changes") or []:
        targets: list[dict] = []
        if ch.get("code"):
            m = match_code(ch["code"], codes)
            targets = [r for r in rows if r["code"] == m] if m else [r for r in rows if r["key"] == code_key(ch["code"])]
        elif ch.get("item"):
            w = sig_words(ch["item"])
            scored = [(len(w & row_words(r)), r) for r in rows]
            best = max((s for s, _ in scored), default=0)
            targets = [r for s, r in scored if best and s == best]
        quote = (ch.get("text") or ch.get("value") or "")[:120]
        if len(targets) != 1:
            notes.append(f"Email change not applied ({'no matching item' if not targets else 'several items match'}): "
                         f"'{quote}'")
            continue
        r, field, val = targets[0], ch.get("field") or "other", str(ch.get("value") or "").strip()
        if field == "cct":
            m = CCT_RE.search(val)
            new = f"{m.group(1)}K" if m else val.upper()
            old = sb.value(r["fx"], "lamping") or ""
            if CCT_RE.search(old):
                was = ", ".join(dict.fromkeys(f"{x}K" for x in CCT_RE.findall(old)))
                sb.put(r["fx"], "lamping", CCT_RE.sub(new, old))
            else:
                was = None
                sb.put(r["fx"], "lamping", "; ".join(x for x in [old, new] if x))
            note = f"CLIENT REVISION: CCT {new}" + (f" (document: {was})" if was and was != new else "")
        elif field in CHANGE_KEYS:
            key = CHANGE_KEYS[field]
            old = sb.value(r["fx"], key)
            sb.put(r["fx"], key, val.upper())
            note = f"CLIENT REVISION: {field.upper()} {val.upper()}" + (f" (document: {old})" if old else "")
        else:
            note = f"CLIENT REQUEST: {val}"
        prev = sb.value(r["fx"], "notes")
        sb.put(r["fx"], "notes", "; ".join(x for x in [prev, note] if x))
        r.setdefault("changes", []).append(note)
        ctx.log(f"{r['code']}: {note} — from the email: '{quote}'", stage="combine")
    return notes


def factory_page_index(redact_out: dict, key: str, page: int) -> int | None:
    """Page number in the redacted factory PDF of page `page` of document `key` (None when it was dropped)."""
    m = next((m for m in redact_out.get("page_map") or [] if m.get("key") == key), None)
    if not m:
        return None
    merged = m["first"] + page - 1
    if merged > m["last"]:
        return None
    dropped = {d.get("page") for d in redact_out.get("pages_dropped") or [] if isinstance(d, dict)}
    if merged in dropped:
        return None
    return merged - sum(1 for d in dropped if isinstance(d, int) and d < merged)


def add_crops(ctx: RunContext, rows: list[dict], doc_paths: dict, redact_out: dict | None = None) -> None:
    """Cut each item's product photo out of its PDF (see crops.py). The crop becomes column A and <CODE>.jpg;
    the whole page stays in the item folder as <CODE> PAGE.jpg. With no photo to cut, column A gets the item's
    page from the REDACTED factory PDF -- an original page shows the client's and designer's names."""
    from .crops import crop_items, render_factory_page

    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("from") == "extraction" and r.get("pages") and r.get("code"):
            by_doc.setdefault(r["source_key"], []).append(r)
    for key, doc_rows in by_doc.items():
        src = doc_paths.get(key)
        if not src or not src.exists() or src.suffix.lower() != ".pdf":
            continue
        try:
            try:
                from .reconcile import page_texts
                _pt = {i: t for i, t in enumerate(page_texts(src), 1)}
            except Exception:  # noqa: BLE001 - no text layer: geometry alone decides
                _pt = {}
            _fp = ((redact_out or {}).get("files") or {}).get("factory", {}).get("path")
            _factory = (ctx.run_dir / _fp) if _fp else None
            crops = crop_items(src, [{"code": r["code"], "pages": r["pages"]} for r in doc_rows],
                               ctx.run_dir / "crops" / key, _pt,
                               redacted_pdf=_factory,
                               page_index=(lambda p, k=key: factory_page_index(redact_out or {}, k, p)))
        except Exception as exc:  # noqa: BLE001 - whole pages are still there
            ctx.log(f"Product photo crops failed for {doc_rows[0]['file']} ({exc}); whole pages used",
                    stage="combine", level="warn")
            continue
        for r in doc_rows:
            crop = crops.get(r["code"])
            if not crop:
                continue
            r["page_image"] = r["item_image"]
            r["item_image"] = ctx.rel(crop)
            r["image_is_crop"] = True   # a real cut-out product photo, not a whole page
            r["fx"].image_path = str(crop)
        missing = [r for r in doc_rows if r["code"] not in crops]
        factory = ctx.run_dir / ((redact_out or {}).get("files") or {}).get("factory", {}).get("path", "") \
            if ((redact_out or {}).get("files") or {}).get("factory") else None
        fell_back, blank = [], []
        for r in missing:
            idx = factory_page_index(redact_out or {}, key, r["pages"][0]) if factory else None
            img = render_factory_page(factory, idx, ctx.run_dir / "crops" / key / f"{dropbox_safe(r['code'], 'ITEM')}"
                                      " FACTORY PAGE.jpg") if idx else None
            r["page_image"] = r["item_image"]
            if img:
                r["item_image"] = ctx.rel(img)
                r["fx"].image_path = str(img)
                fell_back.append(r["code"])
            else:
                # no redacted copy of the page: column A stays empty rather than show an unredacted page
                r["item_image"] = None
                r["fx"].image_path = None
                blank.append(r["code"])
        ctx.log(f"{doc_rows[0]['file']}: product photo cut out for {len(crops)}/{len(doc_rows)} item(s)"
                + (f"; redacted page used for {', '.join(fell_back[:8])}" if fell_back else "")
                + (f"; no picture for {', '.join(blank[:8])} (no redacted page)" if blank else ""), stage="combine")


def still_missing(extract_out: dict, rows: list[dict], doc_paths: dict) -> list[dict]:
    """Codes the email/documents name that no sheet row carries, checked after code recovery. A code the document
    prints right beside a row's code ("DF-01 / BL63-453", a supplier's catalogue number) is that row's alias."""
    from .extract import missing_codes
    from .reconcile import _code_pattern, page_texts

    exp = extract_out.get("expected_codes") or []
    missing = missing_codes(exp, [r["code"] for r in rows if r.get("code")])
    if not missing:
        return []
    texts = []
    for key in {r["source_key"] for r in rows}:
        path = doc_paths.get(key)
        try:
            if path and path.exists() and path.suffix.lower() == ".pdf":
                texts.append("\n".join(page_texts(path)))
        except Exception:  # noqa: BLE001 - no text layer: nothing counts as an alias
            pass
    text = "\n".join(texts)
    out = []
    for m in missing:
        alias = any(re.search(_code_pattern(r["code"]) + r"\s*[/|,:\-]?\s*" + _code_pattern(m["code"]), text, re.I)
                    for r in rows if r.get("code"))
        in_row = any(_norm(m["code"]) in _norm(sb.value(r["fx"], "description")) for r in rows)
        if not alias and not in_row:
            out.append(m)
    return out


# The column header asks "INTEGRATED OR SOCKET, QTY". These decide which.
_LAMP_INTEGRATED = re.compile(
    r"\bintegrated\b|\bLED\s*(?:module|board|engine|strip|tape)\b|\bnon[- ]replaceable\b"
    r"|\bbuilt[- ]in\s+LED\b|\bCOB\b", re.I)
# A socket, or anything that goes in one. A bulb is a thing you put in a
# socket: an integrated fixture has none, so a sheet that counts bulbs is
# describing a socketed fixture. That is the only inference here.
_LAMP_SOCKET = re.compile(
    r"\bsocket(?:s|ed)?\b|\bbulb(?:s)?\b|\blamp(?:s|holder)?\b|\bbase\b"
    r"|\bE\d{2}\b|\bG\d{1,2}\b|\bGU\d{1,2}\b|\bB\d{2}\b|\bMR\d{2}\b|\bPAR\d{2}\b"
    r"|\bmedium\b|\bcandelabra\b|\bmogul\b|\bbi[- ]pin\b|\bedison\b", re.I)
_LAMP_QTY = re.compile(
    r"\((\d{1,2})\)|\b(\d{1,2})\s*(?:x\s*)?(?:bulb|lamp|socket|light|head)s?\b"
    r"|\bqty\.?\s*[:=]?\s*(\d{1,2})\b|\b(\d{1,2})\s*[-x]\s*(?:E\d{2}|G\d{1,2}|GU\d{1,2})\b", re.I)


def lamping_shape(value: str) -> tuple[str | None, int | None]:
    """(INTEGRATED|SOCKET|None, quantity|None) read out of a LAMPING cell."""
    v = value or ""
    kind = None
    if _LAMP_INTEGRATED.search(v):
        kind = "INTEGRATED"
    elif _LAMP_SOCKET.search(v):
        kind = "SOCKET"
    qty = None
    m = _LAMP_QTY.search(v)
    if m:
        for g in m.groups():
            if g:
                qty = int(g)
                break
    return kind, qty


def normalise_lamping(rows: list[dict]) -> list[str]:
    """Put the LAMPING cell in the shape its own column header asks for.

    11 Oct 2026 (Turnberry): the cell read "4 BULBS" under a header that asks
    "INTEGRATED OR SOCKET, QTY". A count is not a type, and a factory cannot
    quote a fixture whose light source it does not know.
    """
    notes = []
    for r in rows:
        old = (sb.value(r["fx"], "lamping") or "").strip()
        if not old:
            continue
        kind, qty = lamping_shape(old)
        if not kind:
            notes.append(f"{r.get('code')}: LAMPING says \"{old[:48]}\" - that does not say whether the "
                         "light source is integrated or socketed, which is what the column asks for. "
                         "Left as written; the sheet needs the type.")
            r["needs_review"] = True
            continue
        head = kind if qty is None else f"{kind}, QTY {qty}"
        # Keep what the sheet said, after the answer the column asked for,
        # unless the cell was only the count ("4 BULBS") and says nothing more.
        rest = old if not re.fullmatch(r"[\s(]*\d{1,2}[\s)]*(?:x\s*)?"
                                       r"(?:bulb|lamp|socket|light|head)s?[\s.]*", old, re.I) else ""
        new = f"{head}; {rest}" if rest and rest.upper() != head else head
        if new != old:
            sb.put(r["fx"], "lamping", new)
            if kind == "SOCKET" and not _LAMP_SOCKET.search(old.replace("BULB", "").replace("bulb", "")):
                notes.append(f"{r.get('code')}: LAMPING read as SOCKET because the sheet counts bulbs "
                             f"(\"{old[:40]}\") - an integrated fixture has none. Confirm if unsure.")
    return notes



def model_room_decision(body: dict) -> tuple[bool, str]:
    mr = body.get("model_room") or {}
    if not mr.get("requested"):
        return False, "The email does not mention a model room, so MODEL ROOM COST (Q) stays blank."
    sig = (mr.get("signals") or [""])[0]
    extra = " (pricing words present)" if mr.get("pricing_requested") else ""
    # Decision 3 Oct 2026: never pre-fill MODEL ROOM COST (Q); the column stays blank for the client to fill.
    return False, f"The email mentions a model room{extra}: “{sig[:160]}”. MODEL ROOM COST (Q) is left blank for the client to fill."


def page_sets(r: dict) -> list[tuple[str, list[int]]]:
    """[(source_key, pages)] for every document this row draws on."""
    out = [(r.get("source_key"), list(r.get("pages") or []))]
    out += [(k, list(ps)) for k, ps in (r.get("extra_pages") or {}).items()]
    return [(k, ps) for k, ps in out if k and ps]


def drawing_sets(r: dict) -> list[tuple[str, list[int]]]:
    """[(source_key, drawing pages)] for every document this row draws on."""
    out = [(r.get("source_key"), list(r.get("drawing_pages") or []))]
    out += [(k, list(ps)) for k, ps in (r.get("extra_drawing_pages") or {}).items()]
    return [(k, ps) for k, ps in out if k and ps]


def set_drawings(r: dict, key: str, pages: list[int]) -> None:
    """Write back this row's drawing pages for one document."""
    if key == r.get("source_key"):
        r["drawing_pages"] = sorted(pages)
        return
    d = dict(r.get("extra_drawing_pages") or {})
    if pages:
        d[key] = sorted(pages)
    else:
        d.pop(key, None)
    r["extra_drawing_pages"] = d


def render_drawings(ctx: RunContext, r: dict, redact_out: dict | None = None) -> tuple[list[str], list[str]]:
    """Each drawing page of an item as a whole-page JPEG (decision 27 Sep: the drawing is the whole page).

    11 Oct 2026 (Hotel Vin Guestroom, GR-501 DRAWING 1.jpg): this file was
    delivered to the factory rendered from the ORIGINAL document, and it
    carried the project name and city, the designer's logo and their name in
    the instructions, the competing manufacturer, and the DesignSpec.com
    footer -- every identity the redactor exists to remove. add_crops right
    beside it had always been careful ("never the original page, which carries
    the client's and designer's names"); this path never got the same
    treatment, so every "<CODE> DRAWING n.jpg" shipped since 27 Sep was an
    unredacted page.

    It now renders the page out of the REDACTED factory PDF, through the same
    page mapping add_crops uses. A drawing page the redactor DROPPED has no
    factory page and is not resurrected here as a picture -- a dropped page was
    dropped for a reason, and the caller is told instead.
    """
    from .crops import render_factory_page

    out: list[str] = []
    sets = [(k, [p for p in ps if isinstance(p, int)]) for k, ps in drawing_sets(r)]
    sets = [(k, ps) for k, ps in sets if ps]
    if not sets:
        return out, []
    flat = [f"{k}:{p}" for k, ps in sets for p in ps]
    fpath = ((redact_out or {}).get("files") or {}).get("factory", {}).get("path")
    factory = (ctx.run_dir / fpath) if fpath else None
    if not factory or not factory.exists():
        return out, [f"{r['code']}: drawing page(s) {', '.join(flat)} were not delivered as pictures "
                     "- there is no redacted factory copy to render them from, and the original page carries "
                     "the client's and designer's names."]
    lost, budget = [], 12
    for key, pages in sets:
        for p in pages:
            if budget <= 0:
                break
            idx = factory_page_index(redact_out or {}, key, p)
            img = None
            if idx:
                dest = ctx.run_dir / "drawings" / key / f"{dropbox_safe(r['code'], 'ITEM')}_p{p}.jpg"
                img = render_factory_page(factory, idx, dest, width=2400)
            if img:
                out.append(ctx.rel(img))
                budget -= 1
            else:
                lost.append(f"{key}:{p}")
    notes = []
    if lost:
        notes.append(f"{r['code']}: drawing page(s) {', '.join(lost)} are not in the redacted factory "
                     "copy, so they were not delivered as pictures. Check whether the redactor dropped them.")
    return out, notes


def add_geometric_drawing_pages(ctx: RunContext, rows: list[dict], doc_paths: dict) -> list[str]:
    """Drawing pages found by reading the page itself, added to the model's.

    11 Oct 2026 (Hotel Vin Guestroom): the model called a spec sheet a drawing
    and missed the real CAD elevations for 8 of the 12 items, so the factory
    got one wrong picture and eleven folders with none. Its answer varies run
    to run and the image payload cap can drop the very page that carries the
    drawing before it is ever seen. crops.drawing_pages_of reads the page
    geometry instead: a draughtsman turns dimension strings on their side to
    run along vertical extension lines, and across 218 pages of the ten RFQs
    run on 10-11 Oct nothing else in these documents set text at an angle.

    Then: whose drawing is it? Extraction hands several rows the same page
    span, so without an ownership test every row collects every drawing in the
    span -- GR-501's folder got GR-502's elevation. A page that prints another
    item's code and not this one's is that item's, and moves to it. A page
    that names nobody stays, because a drawing sheet does not always repeat
    the code. The model's own pages are checked too: shipping another
    fixture's elevation to the factory is worse than shipping none.

    Every page here is read in the document it counts in (see page_sets).
    """
    from .crops import drawing_pages_of, not_drawing_pages_of
    from .reconcile import _code_pattern, page_texts

    notes: list[str] = []
    texts_cache: dict[str, list[str]] = {}

    def texts_of(key: str) -> list[str]:
        if key not in texts_cache:
            s = doc_paths.get(key)
            try:
                texts_cache[key] = page_texts(s) if s and s.exists() and s.suffix.lower() == ".pdf" else []
            except Exception:  # noqa: BLE001 - no text layer: geometry alone still answers
                texts_cache[key] = []
        return texts_cache[key]

    coded = [x for x in rows if x.get("code")]
    for r in rows:
        for key, mine in page_sets(r):
            s = doc_paths.get(key)
            if not s or not s.exists() or s.suffix.lower() != ".pdf":
                continue
            pages = [p for p in mine if isinstance(p, int)]
            if not pages:
                continue
            try:
                found = drawing_pages_of(s, pages, texts_of(key))
            except Exception as exc:  # noqa: BLE001 - the item keeps the model's answer
                ctx.log(f"{r.get('code')}: drawing-page geometry failed ({exc})", stage="combine", level="warn")
                found = []
            have = set(dict(drawing_sets(r)).get(key) or [])
            new_pages = sorted(set(found) - have)
            everything = sorted(have | set(found))
            if not everything:
                continue

            dropped, rehomed = [], []
            if r.get("code"):
                texts = texts_of(key)
                mine_pat = _code_pattern(r["code"])
                others = [x for x in coded if x is not r
                          and code_key(x["code"]) != code_key(r["code"])]
                kept = []
                for p in everything:
                    t = texts[p - 1] if 0 < p <= len(texts) else ""
                    if not t or re.search(mine_pat, t, re.I):
                        kept.append(p)
                        continue
                    owners = [x for x in others if re.search(_code_pattern(x["code"]), t, re.I)]
                    if not owners:
                        kept.append(p)
                        continue
                    dropped.append(p)
                    x = owners[0]
                    set_drawings(x, key, sorted(set(dict(drawing_sets(x)).get(key) or []) | {p}))
                    rehomed.append(f"{p}->{x['code']}")
                everything = kept
                new_pages = [p for p in new_pages if p in kept]

            # A page the model called a drawing that positively reads as a
            # spec sheet is not one. Only the model's pages are at risk here:
            # anything the geometry found is a drawing by construction.
            try:
                bogus = [p for p in not_drawing_pages_of(s, everything, texts_of(key))
                         if p not in found]
            except Exception:  # noqa: BLE001 - keep the model's answer
                bogus = []
            if bogus:
                everything = [p for p in everything if p not in bogus]
                notes.append(f"{r['code']}: page(s) {', '.join(map(str, bogus))} of {key} were called a "
                             "drawing but read as an ordinary spec sheet - no dimension text set on its "
                             "side, no drawn detail. Not delivered as a drawing.")
            set_drawings(r, key, everything)
            if new_pages:
                notes.append(f"{r['code']}: page(s) {', '.join(map(str, new_pages))} of {key} read as an "
                             "engineering drawing (dimension text set on its side); saved as the item's drawing.")
            if dropped:
                notes.append(f"{r['code']}: page(s) {', '.join(map(str, dropped))} of {key} print another "
                             f"item's code, so they are that item's drawing, not this one's "
                             f"({', '.join(rehomed)}).")
    return notes


def plan_items(ctx: RunContext, rows: list[dict], doc_paths: dict | None = None,
               redact_out: dict | None = None) -> tuple[list[dict], list[str]]:
    """<CODE>/<CODE>.pdf|.jpg (+ <CODE> DRAWING n.jpg) for every kept row; a conflicting second row gets ' (2)'."""
    items, notes = [], []
    doc_paths = doc_paths or {}
    used: dict[str, int] = {}
    # The Laureate (3 Dec 2026): reference photos that fit no single item are copied into
    # EVERY item folder (3 Oct decision). On a large body-only RFQ (51 items x 36 ref photos)
    # that is ~1,900 near-duplicate uploads that flood the client folder. Cap it: when the
    # per-folder copies would explode, drop them from the item folders -- they still live in
    # the full redacted factory PDF, which the factory receives.
    _max_ref = 0
    for _r in rows:
        _max_ref = max(_max_ref, len(_r.get("ref_photos") or []))
    _ref_explodes = len(rows) * _max_ref > 150
    if _ref_explodes:
        notes.append(f"Reference photos were kept only in the factory PDF, not copied into each of "
                     f"the {len(rows)} item folders ({_max_ref} unplaceable photo(s) would have been "
                     f"{len(rows) * _max_ref} near-duplicate uploads).")
    for r in rows:
        folder = dropbox_safe(r.get("folder") or r["code"], "ITEM")
        n = used.get(folder.upper(), 0) + 1
        used[folder.upper()] = n
        suffix = f" ({n})" if n > 1 else ""
        files = []
        if r["item_pdf"]:
            files.append({"kind": "item_pdf", "local": r["item_pdf"], "name": f"{folder}{suffix}.pdf"})
        imgs = [r["item_image"]] if r["item_image"] else []
        imgs += r.get("extra_photos") or []
        for j, img in enumerate(imgs):
            extra = f" ({n + j})" if j else suffix
            # 11 Oct 2026: the kinds are split so delivery can be precise. On
            # 10 Oct (Cleveland Clinic) the whole-page duplicates were cleared
            # out of the item folders by dropping "item_image" wholesale, which
            # also threw away the cropped product photo -- the one picture the
            # factory actually wants. The crop is "item_image" and ships; a
            # whole page wearing the <CODE>.jpg name (no photo could be cut, so
            # the redacted page stands in) is "item_page_image" and stays here,
            # because the item's own PDF already holds that page.
            kind = ("item_image" if (j or r.get("image_is_crop") or r.get("image_is_product"))
                    else "item_page_image")
            files.append({"kind": kind, "local": img, "name": f"{folder}{extra}.jpg"})
        # Decision 4 Oct 2026: <CODE>.jpg is the cropped product photo; the whole page is <CODE> PAGE.jpg.
        if r.get("page_image"):
            files.append({"kind": "item_page_image", "local": r["page_image"],
                          "name": f"{folder}{suffix} PAGE.jpg"})
        # 10 Oct 2026 (30 InGold): an email image OCR placed on this item by the
        # code printed in it. Its own kind, because deliver.py drops
        # "item_image" to keep cropped product and page images out of the
        # folders (Cleveland Clinic, same day) -- that filter must keep working.
        for k, sp in enumerate(r.get("spec_photos") or [], 1):
            files.append({"kind": "item_spec_image", "local": sp,
                          "name": f"{folder}{suffix} SPEC {k}.jpg"})
        # Decision 3 Oct 2026: email photos that fit no single item are copied into every item folder.
        for k, ref in (enumerate(r.get("ref_photos") or [], 1) if not _ref_explodes else []):
            # Its own kind for the same reason as the crop above: the 3 Oct
            # decision to copy these into every item folder was undone by
            # accident on 10 Oct when "item_image" was dropped wholesale.
            files.append({"kind": "item_ref_image", "local": ref, "name": f"{folder}{suffix} REFERENCE {k}.jpg"})
        try:
            drawings, draw_notes = render_drawings(ctx, r, redact_out)
            notes += draw_notes
        except Exception as exc:  # noqa: BLE001 - the item is still delivered without its drawings
            drawings = []
            notes.append(f"{r['code']}: drawing pages could not be rendered ({exc}).")
        for j, d in enumerate(drawings, 1):
            files.append({"kind": "item_drawing", "local": d, "name": f"{folder}{suffix} DRAWING {j}.jpg"})
        r["drawings"] = len(drawings)
        if n > 1:
            notes.append(f"Item code {r['code']} appears as two different items ({r['file']} vs the first); both "
                         f"were kept, the second as '{folder}{suffix}'.")
        if not r["item_pdf"] and r["from"] == "extraction":
            notes.append(f"{r['code']}: no item PDF to deliver (page split failed on the service).")
        r["folder"] = folder
        items.append({"code": r["code"], "folder": folder, "files": files})
    return items, notes


def run(ctx: RunContext) -> dict:
    decision = ctx.load_output("decide") or {}
    body = ctx.load_output("analyze_body") or {}
    redact_out = ctx.load_output("redact") or {}
    extract_out = ctx.load_output("extract") or {}
    project = decision["project"]
    review_notes: list[str] = []

    if extract_out.get("skipped"):
        rows = rows_from_body(ctx, redact_out)
        dups, conflicts = [], []
    else:
        raw_rows, fix_notes = correct_extraction(ctx, rows_from_extraction(ctx, extract_out), extract_out, redact_out)
        review_notes += fix_notes
        rows, dups, conflicts = dedupe(raw_rows)
        extra, notes = rows_from_unmatched_body(ctx, body, extract_out, rows)
        rows += extra
        review_notes += notes
    if not rows:
        raise StageFailure("weak_extraction", "There are no items to put on the factory sheet.",
                           tried=["Read every extraction review file and the email body"])
    for n in clean_mounting(rows):
        ctx.log(n, stage="combine")
    review_notes += normalise_lamping(rows)
    _summary_qty = {}
    if not extract_out.get("skipped"):
        try:
            _doc_paths_sq = {d["key"]: ctx.run_dir / d["path"] for d in redact_out.get("docs", []) if d.get("path")}
            _summary_qty = summary_table_quantities(ctx, extract_out, _doc_paths_sq)
        except Exception as _sqexc:  # noqa: BLE001
            ctx.log(f"summary-table quantity read skipped: {_sqexc}", stage="combine")
            _summary_qty = {}
    unassigned = apply_quantities(rows, body, drop=sig_words(project.get("name")), summary=_summary_qty)
    for _r in rows:
        _c = _r.get("qty_conflict")
        if _c:
            _code, _win, _val, _parts = _c
            review_notes.append(
                f"QUANTITY: {_code} shows different quantities in different sources ({_parts}). "
                f"Used {_val} from the {_win} (email note first, then summary table, then spec sheet). Please confirm.")
    review_notes += apply_changes(ctx, rows, body)
    review_notes += apply_model_room(rows, body)
    for r in rows:
        if r["options"]:
            notes = sb.value(r["fx"], "notes")
            sb.set_value(r["fx"], "notes", "\n".join([n for n in [notes] if n] + ["QUOTE EACH OPTION:"] + r["options"]))
    q_yes, q_reason = model_room_decision(body)
    doc_paths = {d["key"]: ctx.run_dir / d["path"] for d in redact_out.get("docs", []) if d.get("path")}
    add_crops(ctx, rows, doc_paths, redact_out)
    if not extract_out.get("skipped"):
        gone = still_missing(extract_out, rows, doc_paths)
        if gone:
            review_notes.append("Codes named in the email or documents but not on the sheet (possibly merged into "
                                "another item): " + ", ".join(f"{m['code']} ({m['where']})" for m in gone[:8]) + ".")
    for n in add_geometric_drawing_pages(ctx, rows, doc_paths):
        ctx.log(n, stage="combine")
    items, item_notes = plan_items(ctx, rows, doc_paths, redact_out)
    review_notes += item_notes
    blank = [r["code"] for r in rows
             if not r.get("image_is_crop") and not r.get("drawings") and not r.get("spec_photos")]
    if blank:
        review_notes.append(f"{len(blank)} item folder(s) have the item PDF but no picture - no product photo "
                            f"could be cut from the page and no drawing page was found: "
                            f"{', '.join(blank[:10])}.")

    out_dir = ctx.run_dir / "combined"
    sheet_name = f"{project['folder']} Factory Sheet.xlsx"
    sheet = out_dir / sheet_name
    report = sb.build([r["fx"] for r in rows], sheet, project["name"])
    if not report.get("ok"):
        raise StageFailure("configuration", "The factory sheet failed its structural check before post-processing: "
                           + "; ".join(report.get("problems") or [])[:400],
                           tried=["Built the sheet once with the vendored bloom_rfq workbook builder"])
    patterns = sb.name_patterns(scrub_entities(ctx, redact_out, project.get("name")))
    post = sb.postprocess(sheet, n_rows=len(rows), row_codes=[r["code"] for r in rows], q_yes=q_yes,
                          patterns=patterns, images_before=report["images"])
    if not post.recheck["ok"]:
        raise StageFailure("configuration", "The factory sheet failed its re-check after post-processing: "
                           + "; ".join(post.recheck["problems"])[:400],
                           tried=["Wrote Q and scrubbed names with openpyxl", "Re-ran the structural check"])
    left = sb.leak_check(sheet, len(rows), patterns)
    if left:
        raise StageFailure("redaction_flagged",
                           "A client/party name is still in the factory sheet after cleaning: " + "; ".join(left[:6]),
                           tried=["Removed every redactor name and variant from the item rows",
                                  "Removed project/party labels", "Re-read every item cell"])
    if dups:
        ctx.log(f"Deduped {len(dups)} repeated item(s) across documents: "
                + ", ".join(f"{d['code']} ({d['file']})" for d in dups[:6]), stage="combine")
    if conflicts:
        review_notes.append("Same item code, different items: " + ", ".join(
            f"{c['code']} in {c['file']} vs {c['first_file']}" for c in conflicts) + " — both rows kept.")
    if unassigned:
        review_notes.append(f"{len(unassigned)} body quantity statement(s) could not be matched to one item.")
    if post.scrubbed:
        ctx.log(f"Scrubbed {sum(len(s['names']) for s in post.scrubbed)} name(s) from {len(post.scrubbed)} cell(s)",
                stage="combine", level="warn")
    ctx.log(f"Factory sheet: {len(rows)} row(s), Q={'Yes' if q_yes else 'blank'}, "
            f"{report['images']} image(s) — {sheet_name}", stage="combine")

    items_view = []
    for r in rows:
        items_view.append({
            "code": r["code"], "name": sb.value(r["fx"], "description") or sb.value(r["fx"], "fixture_type"),
            "fixture_type": sb.value(r["fx"], "fixture_type"), "option": "; ".join(r["options"]) or None,
            "qty": sb.value(r["fx"], "quantity"), "qty_doc": r.get("qty_doc"), "qty_body": r.get("qty_body"),
            "qty_body_text": r.get("qty_body_text"), "qty_source": r.get("qty_source"),
            "body_overrode": r.get("body_overrode", False), "file": r["file"], "file_id": r["file_id"],
            "from": r["from"], "also_in": r["also_in"], "conflict_with": r["conflict_with"], "folder": r["folder"],
            "image": bool(r["item_image"]), "filled_from": r["filled_from"], "drawings": r.get("drawings", 0),
            "qty_rooms": r.get("qty_rooms"), "qty_per_room": r.get("qty_per_room"),
            "changes": r.get("changes", []), "cropped": bool(r.get("page_image")),
            "qty_model_room": r.get("qty_model_room"),
        })
    ctx.db.update_run(ctx.run_id, item_count=len(rows))
    return {
        "items": items_view,
        "item_files": items,
        "sheet": {"path": ctx.rel(sheet), "name": sheet_name, "rows": len(rows), "images": report["images"],
                  "verify": {"ok": report.get("ok"), "problems": report.get("problems")}, "recheck": post.recheck},
        "model_room": {"q_yes": q_yes, "reason": q_reason, "quantities": (body.get("model_room") or {}).get("quantities", [])},
        "scrubbed": post.scrubbed,
        "scrub_names": [n for n, _ in patterns],
        "duplicates": dups,
        "conflicts": conflicts,
        "unassigned_quantities": unassigned,
        "overrides": [i for i in items_view if i["body_overrode"]],
        "review_notes": review_notes,
    }


def summary_line(out: dict) -> str:
    mr = "Q=Yes" if (out.get("model_room") or {}).get("q_yes") else "Q blank"
    return (f"{len(out.get('items', []))} row(s), {mr}, {len(out.get('overrides', []))} qty override(s), "
            f"{len(out.get('scrubbed', []))} cell(s) scrubbed")
