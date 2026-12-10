"""Correct the extraction service's item list before the factory sheet is built.

The service on the server finds items by anything that looks like an item code. Real case (Intercontinental
Times Square, 27 Sep): the desk lamp's finish line "metal lamp body in PL-1003 plated satin aged bronze" made
PL-1003 a third item and split the desk lamp's pages; "CR-SH-01" came back as "SH-01". Three corrections run
here, per document, without touching the service:

1. Tag list. When the document labels its items ("Tag: CR-SH-01"), those tags ARE the items. A row whose code
   is a tag keeps it; a row whose code is the tail of a tag (SH-01 of CR-SH-01) is renamed; any other row that
   sits on a tag's pages (PL-1003) is folded into that tag. Each tag's item PDF is rebuilt from its own pages.
2. Cut-off codes. Without a tag list, a code that is the tail of a longer code printed in the document is
   replaced by the full code.
3. Finish codes. Without a tag list, a code that only ever appears in finish/material wording ("in PL-1003
   plated", "PL-1003 finish") is not an item; it is folded into the item whose pages it shares.

`verify_rows` then has Claude check every row against its own page images (type, description, dimensions...).
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

from .. import sheetbuild as sb
from .context import RunContext
from .extract import code_key
from .items import normalize_code

# 4 Oct 2026 (Houston Grand Hotel): "Item Number: LT-04" / "Spec Number: ..." label items too.
TAG_RE = re.compile(r"(?<![A-Za-z])(?:item\s+|fixture\s+|spec(?:ification)?\s+)?(?:tag|item\s*(?:no\.?|#|code|number)|"
                    r"spec(?:ification)?\s*(?:no\.?|#|number))\s*[:#]\s*([A-Z0-9][A-Z0-9.\-/]{1,24})", re.I)
FINISH_WORDS = r"(?:in|finish(?:ed)?|plated|plating|paint(?:ed)?|powder[- ]?coat(?:ed)?|colou?r|material|sample|ral|pms)"
TEXT_FIELDS = ("fixture_type", "description", "material", "finish", "lamping", "dimensions_spec", "dimensions_drawing",
               "shade", "switch_type", "cord_color", "mounting", "notes", "quantity")


def _has_letter_and_digit(s: str) -> bool:
    return bool(re.search(r"[A-Za-z]", s) and re.search(r"\d", s))


# Common 2-4 letter words for detecting garbage text (CID-encoded fonts produce no real words).
_COMMON_SHORT = frozenset("the and for are but not you all any can had her was one our out has its let may new now old see way who did get has him his how man".split())


def _text_quality(text: str) -> float:
    """Score 0-1: fraction of alpha tokens that look like real English words.
    CID-encoded text scores near 0; normal text scores > 0.3."""
    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) < 5:
        return 0.0
    hits = sum(1 for w in words if w.lower() in _COMMON_SHORT)
    vowel = sum(1 for w in words if re.search(r"[aeiouAEIOU]", w))
    return 0.5 * min(1.0, hits / max(1, len(words)) * 8) + 0.5 * (vowel / len(words))


def page_texts(path: Path) -> list[str]:
    """Extract text per page from PDF. Returns empty strings for pages with garbage (CID) text."""
    import pypdfium2 as pdfium

    out = []
    pdf = pdfium.PdfDocument(str(path))
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                tp = page.get_textpage()
                out.append(tp.get_text_range() or "")
                tp.close()
            finally:
                page.close()
    finally:
        pdf.close()
    # 8 Oct 2026 (Hotel Vin): CID-encoded fonts produce gibberish that page_texts
    # returns as real text. pypdfium2 doesn't decode CID, so the strings look like
    # random characters. When the combined text scores below the quality threshold,
    # treat it as unreadable -- return empty strings so downstream code (tag_pages,
    # recover_codes) knows there is no usable text layer and falls back to
    # description-based and Claude-based code recovery.
    combined = "\n".join(out)
    # 11 Oct 2026 (Hotel Vin Public Area): the 8 Oct gate scored 34 pages of raw
    # control characters at 0.2955 and let them through, so every consumer below
    # mined that noise -- CODE_RE even matched 'BD33F' out of it and named a
    # Dropbox folder after it. text_quality() tests whether the output is usable
    # prose rather than guessing at the cause, so it also covers broken
    # ToUnicode maps, subsetted fonts, mojibake and whatever breaks next.
    if combined.strip() and (
            _text_quality(combined) < 0.15 or text_quality(combined) < USABLE_TEXT):
        return [""] * len(out)
    return out


def tag_display(texts: list[str]) -> dict[str, str]:
    """{normalised tag: the code as first printed} --- the sheet shows KMDL-502.1-LT, not KMDL-502-1-LT."""
    out: dict[str, str] = {}
    for t in texts:
        m = next((m for m in TAG_RE.finditer(t) if _has_letter_and_digit(m.group(1))), None)
        if m:
            raw = m.group(1).strip(".-/").upper()
            out.setdefault(normalize_code(raw), raw)
    return out


def tag_pages(texts: list[str]) -> dict[str, list[int]]:
    """{tag: [1-based pages]}: a page labelled "Tag: X" starts item X; following unlabelled pages belong to it.
    Pages before the first labelled page (cover, index) belong to no tag."""
    tags: dict[str, list[int]] = {}
    current = None
    for i, t in enumerate(texts, 1):
        m = next((m for m in TAG_RE.finditer(t) if _has_letter_and_digit(m.group(1))), None)
        if m:
            current = normalize_code(m.group(1).strip(".-/"))
            tags.setdefault(current, []).append(i)
        elif current:
            tags[current].append(i)
    return tags


def _code_pattern(code: str) -> str:
    parts = [re.escape(p) for p in (normalize_code(code) or code).split("-") if p]
    return r"(?<![A-Z0-9])" + r"[\s\-_.]?".join(parts) + r"(?![A-Z0-9])"


def is_finish_code(code: str, text: str) -> bool:
    """True when every appearance of the code in the text is inside finish/material wording."""
    pat = _code_pattern(code)
    hits = list(re.finditer(pat, text or "", re.I))
    if not hits:
        return False
    ctx_re = re.compile(rf"\b{FINISH_WORDS}[ \t]+{pat}|{pat}[ \t]+{FINISH_WORDS}\b", re.I)
    ctx_spans = [m.span() for m in ctx_re.finditer(text)]
    return all(any(a <= h.start() < b for a, b in ctx_spans) for h in hits)


def _tail_of(short: str, full: str) -> bool:
    s, f = normalize_code(short) or "", normalize_code(full) or ""
    return bool(s) and f != s and f.endswith("-" + s)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _fold(into: dict, other: dict) -> None:
    for k in TEXT_FIELDS:
        if sb.value(into["fx"], k) in (None, "") and sb.value(other["fx"], k) not in (None, ""):
            into["fx"].fields[k] = other["fx"].fields[k]
            into["filled_from"].append(f"{k} from {other['code']}")
    if not into.get("item_image") and other.get("item_image"):
        into["item_image"] = other["item_image"]
        into["fx"].image_path = other["fx"].image_path


def _rename(row: dict, code: str) -> None:
    row["code"] = code
    row["key"] = code_key(code)
    row["folder"] = code
    row["fx"].fixture_id = code
    sb.put(row["fx"], "spec_number", code)


def split_pdf(src: Path, pages: list[int], dest: Path) -> bool:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(src))
    try:
        n = len(pdf)
        idx = [p - 1 for p in pages if 1 <= p <= n]
        if not idx:
            return False
        new = pdfium.PdfDocument.new()
        new.import_pages(pdf, idx)
        dest.parent.mkdir(parents=True, exist_ok=True)
        new.save(str(dest))
        new.close()
        return True
    finally:
        pdf.close()


def split_pdf_multi(parts, dest: Path) -> bool:
    """parts: [(src_pdf, [1-based pages])] -> one PDF, in the order given.

    split_pdf takes a single document, so a merged item whose pages live in
    two PDFs could only ever keep one of them.
    """
    import pypdfium2 as pdfium

    new = pdfium.PdfDocument.new()
    took = 0
    try:
        for s, pages in parts:
            if not s or not Path(s).exists() or not pages:
                continue
            pdf = pdfium.PdfDocument(str(s))
            try:
                idx = [p - 1 for p in pages if isinstance(p, int) and 1 <= p <= len(pdf)]
                if not idx:
                    continue
                new.import_pages(pdf, idx)
                took += len(idx)
            finally:
                pdf.close()
        if not took:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        new.save(str(dest))
        return True
    finally:
        new.close()


def reconcile_doc(ctx: RunContext, rows: list[dict], doc_path: Path | None, expected: list[str]) -> tuple[list[dict], list[str]]:
    """Rows of ONE document -> corrected rows + human notes."""
    if not rows:
        return rows, []
    notes: list[str] = []
    try:
        texts = page_texts(doc_path) if doc_path and doc_path.exists() else []
    except Exception:  # noqa: BLE001 - an unreadable text layer just means no correction
        texts = []
    full = "\n".join(texts)
    name = rows[0]["file"]
    tags = tag_pages(texts)
    shown = tag_display(texts)

    if tags:
        groups: dict[str, list[dict]] = {t: [] for t in tags}
        kept_other: list[dict] = []
        for r in rows:
            code = normalize_code(r["code"]) or r["code"]
            pages = set(r.get("pages") or [])
            if code in tags:
                groups[code].append(r)
            elif (tail := next((t for t in tags if _tail_of(code, t)), None)):
                notes.append(f"{name}: item code {r['code']} is the end of the document's tag {tail}; renamed.")
                groups[tail].append(r)
            else:
                best = max(tags, key=lambda t: len(pages & set(tags[t])))
                if pages & set(tags[best]):
                    why = "a finish/material code" if is_finish_code(r["code"], full) else "not one of its tags"
                    notes.append(f"{name}: {r['code']} is {why} in this document; its pages belong to {best}, "
                                 "so it was folded into that item.")
                    r["absorbed"] = True
                    groups[best].append(r)
                else:
                    kept_other.append(r)
        out: list[dict] = []
        for tag, cands in groups.items():
            tpages = set(tags[tag])
            if not cands:
                notes.append(f"{name}: tag {tag} (page {', '.join(map(str, sorted(tpages)))}) was not extracted.")
                out.append({"placeholder": True, "code": shown.get(tag, tag), "pages": sorted(tpages), "file": name,
                            "source_key": rows[0]["source_key"], "file_id": rows[0]["file_id"]})
                continue
            base = max(cands, key=lambda c: (_jaccard(set(c.get("pages") or []), tpages),
                                             normalize_code(c["code"]) == tag, not c.get("absorbed")))
            for c in cands:
                if c is not base:
                    _fold(base, c)
            if normalize_code(base["code"]) != tag or base["code"] != shown.get(tag, tag):
                _rename(base, shown.get(tag, tag))
            base["drawing_pages"] = sorted({p for c in cands for p in c.get("drawing_pages") or [] if p in tpages})
            base["pages"] = sorted(tpages)
            if doc_path:
                dest = ctx.run_dir / "extraction" / base["source_key"] / "tags" / f"{tag}.pdf"
                try:
                    if split_pdf(doc_path, sorted(tpages), dest):
                        base["item_pdf"] = ctx.rel(dest)
                except Exception as exc:  # noqa: BLE001 - keep the service's item PDF
                    notes.append(f"{name}: could not cut the pages of {tag} ({exc}).")
            out.append(base)
        return out + kept_other, notes

    # ---- no tag list: cut-off codes, then finish codes
    for r in rows:
        full_code = next((e for e in expected if _tail_of(r["code"], e)
                          and not any(normalize_code(x["code"]) == normalize_code(e) for x in rows)), None)
        if full_code and re.search(_code_pattern(full_code), full, re.I):
            notes.append(f"{name}: item code {r['code']} is the end of {full_code} printed in the document; renamed.")
            _rename(r, normalize_code(full_code))
    out = []
    for r in rows:
        if len(rows) > 1 and is_finish_code(r["code"], full):
            pages = set(r.get("pages") or [])
            host = max((x for x in rows if x is not r and not x.get("dropped")),
                       key=lambda x: len(pages & set(x.get("pages") or [])), default=None)
            if host is not None:
                _fold(host, r)
                r["dropped"] = True
                notes.append(f"{name}: {r['code']} only appears as a finish/material code, not an item; "
                             + (f"folded into {host['code']}." if pages & set(host.get("pages") or []) else "removed."))
                continue
        out.append(r)
    return out, notes


# ---------------------------------------------------------------- real item codes
# 8 Oct 2026: a strong item code pattern --- short letter prefix + hyphen + number --- is trusted
# even without text confirmation. Codes like "LT-01", "DF-03", "CB-504" always pass.
_STRONG_CODE = re.compile(
    r"^[A-Z]{1,4}-\d{1,4}([A-Z])?(-\d{1,2})?$"            # LT-05, LT-05A, LT-05-1
    r"|^[A-Z]{1,3}-[A-Z]{1,3}-\d{1,4}(-\d{1,2})?$"         # MR-LT-503, IH-LD-111-1
    r"|^[A-Z]{1,4}\d{1,4}([A-Z])?(-\d{1,2})?$", re.I)      # LD111, LD111-1             # LD111.1



def text_quality(s: str) -> float:
    """0..1 -- how usable is this text as searchable prose?

    11 Oct 2026 (Hotel Vin Public Area): a CID-garbled text layer is not
    empty, it is `01234 56789 \u00ff759 5 \u00ff\u00ff`. The 8 Oct guard below only
    covered EMPTY text, so garbled text took the search branch, no genuine
    code could ever be found in it, and every one of 17 correct codes was
    judged made-up -- which unlocked the last-resort fallback and collapsed
    the document to a single item.

    This tests the OUTPUT rather than enumerating causes, so it also covers
    broken ToUnicode maps, subsetted fonts with no encoding, mojibake,
    double-encoded UTF-8 and whatever breaks next. Noisy OCR scores high
    (it is real words); glyph soup scores zero.
    """
    if not s:
        return 0.0
    t = s[:40000]
    if len(t.strip()) < 20:
        return 0.0
    words = re.findall(r"[A-Za-z]{3,}", t)
    word_ratio = sum(len(w) for w in words) / max(1, len(t))
    bad = sum(1 for c in t
              if c in "\ufffd\u00ff\u00fe" or (ord(c) < 32 and c not in "\n\r\t"))
    bad_ratio = bad / max(1, len(t))
    ascii_ratio = sum(1 for c in t if 32 <= ord(c) < 127) / max(1, len(t))
    q = 0.55 * min(1.0, word_ratio / 0.45) + 0.45 * ascii_ratio - 4.0 * bad_ratio
    return max(0.0, min(1.0, q))


USABLE_TEXT = 0.35


def is_real_code(code: str | None, full_text: str) -> bool:
    """A printed item code (DF-01, CB-504), not a name the extractor made up from the description
    (CUSTOM-SEMI-FLUSH-PENDANT-MONTECEDRO-AUD, CUSTOM-LINEAR-PENDANT)."""
    n = normalize_code(code) or ""
    if not n or len(n) > 14 or not re.search(r"\d", n) or len(re.findall(r"[A-Z]{3,}", n)) > 2:
        return False
    # 11 Oct 2026: only search text we can actually read. Garbled text is
    # truthy but unsearchable -- treating it as authoritative is what
    # destroyed 17 codes on Hotel Vin Public Area.
    if full_text and text_quality(full_text) >= USABLE_TEXT:
        return bool(re.search(_code_pattern(n), full_text, re.I))
    # 8 Oct 2026 (Hotel Vin): when the text layer is garbage (CID fonts, page_texts returns empty),
    # we have no text to verify against. Only trust codes with a clear item-code structure.
    # Descriptive names like "CUSTOM-SEMI-FLUSH-PENDANT" fail this even though they pass the
    # length/digit checks above, because _STRONG_CODE requires letter-prefix + number format.
    return bool(_STRONG_CODE.match(n))


def recover_codes(rows: list[dict], texts_by_key: dict[str, str], expected: list[str],
                  pages_by_key: dict[str, list[str]] | None = None) -> list[str]:
    """Decision 4 Oct 2026 (MonteCedro): when the extractor names an item from its description because it
    did not read the code, take the code the row itself carries --- the first item code at the start of its
    description ("DF-01 / BL63-453 CUSTOM ...") --- when that code is printed in the document and no other row
    uses it. SPEC. # (col C), the folder name and email-change matching all depend on it."""
    from .classify import CODE_RE, LAMP_CODE_RE

    notes: list[str] = []
    taken = {code_key(r["code"]) for r in rows if is_real_code(r["code"], texts_by_key.get(r["source_key"], ""))}
    exp_keys = {code_key(e) for e in expected}
    for r in rows:
        full = texts_by_key.get(r["source_key"], "")
        if r.get("from") != "extraction" or is_real_code(r["code"], full):
            continue
        desc = " ".join(str(sb.value(r["fx"], k) or "") for k in ("description", "fixture_type"))
        found = []
        for m in CODE_RE.finditer(desc.upper()):
            c = m.group(1)
            if "-" not in c and (len(c) < 5 or LAMP_CODE_RE.match(c)):
                continue
            found.append((m.start(), c))
        # The made-up name often still holds the printed code: CUSTOM-WALL-SCONCE-DF-03-BL65-302 -> DF-03
        # (a letters-only part followed by a digits-only part; BL65-302 is skipped). Claude's row check can
        # rewrite the description without the code, so this source does not depend on it.
        parts = (normalize_code(r["code"]) or "").split("-")
        in_name = [f"{a}-{b}" for a, b in zip(parts, parts[1:])
                   if re.fullmatch(r"[A-Z]{1,4}", a) and re.fullmatch(r"\d{1,4}", b)]
        # the first code near the start of the description, a code inside the made-up name, or one the
        # email/document named as an item
        cands = ([c for pos, c in found if pos <= 40] + in_name
                 + [c for _, c in found if code_key(c) in exp_keys])
        code = next((normalize_code(c) for c in cands
                     if code_key(c) not in taken and (not full or re.search(_code_pattern(c), full, re.I))), None)
        if not code:
            continue
        notes.append(f"{r['file']}: item {r['code']} carries the printed code {code}; renamed to {code}.")
        taken.add(code_key(code))
        _rename(r, code)
    # Last source: the item's own pages. When they print exactly one item code no other row has taken
    # (page 2 shows DF-01 and DF-02, DF-01 is taken), that code is this item's.
    for r in rows:
        pages_text = (pages_by_key or {}).get(r["source_key"]) or []
        full = texts_by_key.get(r["source_key"], "")
        if r.get("from") != "extraction" or is_real_code(r["code"], full) or not pages_text:
            continue
        on_pages = []
        for p in r.get("pages") or []:
            if isinstance(p, int) and 1 <= p <= len(pages_text):
                for m in CODE_RE.finditer(pages_text[p - 1].upper()):
                    c = m.group(1)
                    if "-" in c or (len(c) >= 5 and not LAMP_CODE_RE.match(c)):
                        on_pages.append(normalize_code(c))
        free = list(dict.fromkeys(c for c in on_pages if c and code_key(c) not in taken))
        if len(free) == 1:
            notes.append(f"{r['file']}: item {r['code']} sits on page(s) {r.get('pages')} whose only free item code "
                         f"is {free[0]}; renamed to {free[0]}.")
            taken.add(code_key(free[0]))
            _rename(r, free[0])
        elif len(free) > 1:
            # Several free codes on the page: the code whose printed block (from the code to the next code)
            # shares the most words with this row's description, when the winner is clear.
            text = "\n".join(pages_text[p - 1] for p in r.get("pages") or [] if isinstance(p, int)
                             and 1 <= p <= len(pages_text)).upper()
            spots = sorted((m.start(), c) for c in free for m in [re.search(_code_pattern(c), text, re.I)] if m)
            mine = _words_of(" ".join(str(sb.value(r["fx"], k) or "") for k in ("description", "fixture_type")))
            if not mine or len(spots) < 2:
                continue
            scores = []
            for i, (pos, c) in enumerate(spots):
                end = spots[i + 1][0] if i + 1 < len(spots) else len(text)
                scores.append((len(mine & _words_of(text[pos:end])) / len(mine), c))
            scores.sort(reverse=True)
            if scores[0][0] >= 0.5 and scores[0][0] - scores[1][0] >= 0.15:
                code = scores[0][1]
                notes.append(f"{r['file']}: item {r['code']} matches the text printed under {code} on its page; "
                             f"renamed to {code}.")
                taken.add(code_key(code))
                _rename(r, code)
    # 10 Oct 2026 (Cleveland Clinic): last resort — when ALL rows from a document still have
    # made-up codes (text is garbled CID, description lacks codes, page text unreadable), rename
    # them all to the same expected code. After this, _merge_same_code() in combine.py will merge
    # them into a single item. This handles PDFs where the text layer is garbage but the
    # filename or email named the item code.
    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        full = texts_by_key.get(r["source_key"], "")
        if r.get("from") != "extraction" or is_real_code(r["code"], full):
            continue
        by_doc.setdefault(r["source_key"], []).append(r)
    for key, doc_rows in by_doc.items():
        # 11 Oct 2026 (Hotel Vin Public Area / Four Seasons): this fallback used
        # to rename EVERY row in the document to the SAME code, so _merge_same_code
        # then fused them into one item. That is right for a one-item document
        # (Cleveland Clinic, the case it was written for) and catastrophic
        # otherwise: 17 distinct fixtures became one row, and 4 products on Four
        # Seasons were all stamped IH-LD-111. A guessed shared code is far worse
        # than an unofficial distinct name -- the factory quotes from this.
        if len(doc_rows) > 1:
            notes.append(f"{doc_rows[0]['file']}: {len(doc_rows)} items still carry made-up "
                         f"names. Refusing to give them all the same expected code, which "
                         f"would merge distinct fixtures into one row. Codes left as-is - "
                         f"check this document by hand.")
            for r in doc_rows:
                r["needs_review"] = True
            continue
        for c in expected:
            nc = normalize_code(c)
            if nc and code_key(nc) not in taken:
                r = doc_rows[0]
                notes.append(f"{r['file']}: item {r['code']} renamed to expected code {nc} "
                             f"(fallback: the document's only item had a made-up name).")
                _rename(r, nc)
                taken.add(code_key(nc))
                break
    return notes


def _words_of(text: str) -> set[str]:
    return {w for w in re.findall(r"[A-Z]{3,}", (text or "").upper())
            if w not in {"THE", "AND", "WITH", "FOR", "CUSTOM", "QTY", "TBD"}}


# ---------------------------------------------------------------- Claude checks each row
VERIFY_SYSTEM = """You check ONE item row of a lighting factory quote sheet against the item's own spec page
images. The row was filled by an automatic extractor that sometimes takes values from the wrong page, from the
neighbouring item, or copies a field LABEL as if it were the value (e.g. material "TRIM TYPE", shade "BOTTOM",
dimensions "Height"). Return ONLY JSON with the complete corrected row:
{"is_item": bool, "fixture_type": str|null, "description": str|null, "dimensions": str|null, "material": str|null,
 "finish": str|null, "lamping": str|null, "shade": str|null, "switch_type": str|null, "cord_color": str|null,
 "mounting": str|null, "notes": str|null, "wrong_fields": [str], "drawing_pages": [int]}
Rules: every value comes ONLY from the pages shown for this item code; null when the page does not state it (an
empty form field on the page means null). Keep a row value when it is right. A label, heading, fragment or value
from another item is wrong. fixture_type is a short noun (desk lamp, wall sconce, pendant, light shade...).
description is one line a factory understands. notes: only item-specific requirements a factory must know (samples
or shop drawings required, UL listing, sidemark), max 200 characters, never generic warranty/terms text; null if
none. NEVER write names of hotels, clients, projects, designers, procurement companies, manufacturers/suppliers,
people, addresses, phone numbers, websites or dates: specification content only. wrong_fields lists every row field
whose value you changed or cleared. is_item is false only when the pages show no quotable item.
drawing_pages: which of the page numbers shown carry a technical drawing of THIS item - an elevation, section, plan,
dimensioned sketch or shop drawing (it is saved as a whole-page image for the factory); a page of only text, a
photo or a rendering without dimension lines is not a drawing; [] when none."""
VERIFY_MAP = {"fixture_type": "fixture_type", "description": "description", "dimensions": "dimensions_spec",
              "material": "material", "finish": "finish", "lamping": "lamping", "shade": "shade",
              "switch_type": "switch_type", "cord_color": "cord_color", "mounting": "mounting", "notes": "notes"}


def render_pages(path: Path, pages: list[int], max_total: int, width: int = 1100) -> list[bytes]:
    import pypdfium2 as pdfium

    out, total = [], 0
    pdf = pdfium.PdfDocument(str(path))
    try:
        for p in pages:
            if not 1 <= p <= len(pdf):
                continue
            page = pdf[p - 1]
            try:
                w, h = page.get_size()
                pil = page.render(scale=min(width / max(w, h, 1), 2.0)).to_pil().convert("RGB")
            finally:
                page.close()
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=70)
            data = buf.getvalue()
            if total + len(data) > max_total:
                break
            out.append(data)
            total += len(data)
    finally:
        pdf.close()
    return out


def verify_rows(ctx: RunContext, rows: list[dict], doc_paths: dict[str, Path]) -> list[str]:
    """Claude checks every extraction row (and fills tag placeholders) from the item's page images."""
    from .llm import LLMError, ask_json

    s = ctx.settings
    notes: list[str] = []
    if not s.llm_enabled or not getattr(s, "verify_rows", True):
        for r in [r for r in rows if r.get("placeholder")]:
            rows.remove(r)
        return notes
    checked = changed = 0
    for r in list(rows):
        if r.get("from") not in (None, "extraction") and not r.get("placeholder"):
            continue
        path = doc_paths.get(r.get("source_key"))
        pages = [p for p in (r.get("pages") or []) if isinstance(p, int)][:8]
        if not path or not pages or checked >= s.verify_max_rows:
            if r.get("placeholder"):
                rows.remove(r)
            continue
        try:
            images = render_pages(path, pages, s.llm_max_image_bytes, width=1100 if len(pages) <= 3 else 850)
            pages = pages[:len(images)]  # the payload cap may drop the last pages
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{r['code']}: pages could not be rendered for the check ({exc}).")
            if r.get("placeholder"):
                rows.remove(r)
            continue
        current = {} if r.get("placeholder") else {k: sb.value(r["fx"], v) for k, v in VERIFY_MAP.items()}
        prompt = (f"Item code: {r['code']}\nPages shown: {', '.join(map(str, pages))}\n"
                  f"Row as extracted:\n{json.dumps(current, ensure_ascii=False, default=str)}")
        try:
            data = ask_json(s, VERIFY_SYSTEM, prompt, images, max_tokens=1200)
        except LLMError as exc:
            notes.append(f"{r['code']}: Claude could not check this row ({exc}); kept as extracted.")
            if r.get("placeholder"):
                rows.remove(r)
            continue
        checked += 1
        if isinstance(data.get("drawing_pages"), list):
            r["drawing_pages"] = sorted({int(p) for p in data["drawing_pages"] if isinstance(p, (int, float)) and int(p) in pages})
        if r.get("placeholder"):
            if not data.get("is_item"):
                rows.remove(r)
                continue
            values = {v: data.get(k) for k, v in VERIFY_MAP.items()}
            values["spec_number"] = r["code"]
            fx = sb.fixture_from_fields(r["code"], {k: v for k, v in values.items() if v not in (None, "")})
            idx = rows.index(r)
            new = {"fx": fx, "code": r["code"], "key": code_key(r["code"]), "source_key": r["source_key"],
                   "file": r["file"], "file_id": r["file_id"], "item_pdf": None, "item_image": None, "also_in": [],
                   "options": [], "conflict_with": None, "filled_from": [], "from": "extraction",
                   "pages": r["pages"], "folder": r["code"], "verified": "read by Claude from its pages",
                   "drawing_pages": r.get("drawing_pages") or []}
            dest = ctx.run_dir / "extraction" / r["source_key"] / "tags" / f"{r['code']}.pdf"
            try:
                if split_pdf(path, r["pages"], dest):
                    new["item_pdf"] = ctx.rel(dest)
            except Exception:  # noqa: BLE001
                pass
            rows[idx] = new
            notes.append(f"{r['code']}: added from its tagged pages, read by Claude.")
            continue
        fixed = []
        wrong = set(data.get("wrong_fields") or [])
        for k, v in VERIFY_MAP.items():
            nv = data.get(k)
            nv = None if nv in (None, "") else str(nv)[:500]
            ov = sb.value(r["fx"], v)
            if k in wrong or (ov in (None, "") and nv is not None):
                if str(ov or "").strip().upper() != str(nv or "").strip().upper():
                    sb.put(r["fx"], v, nv)
                    fixed.append(k if nv is not None else f"{k} (cleared)")
        r["verified"] = "checked by Claude" + (f"; corrected {', '.join(fixed)}" if fixed else "; no change")
        if fixed:
            changed += 1
            ctx.log(f"{r['code']}: Claude corrected {', '.join(fixed)} from the item's pages", stage="combine")
    if checked:
        ctx.log(f"Claude checked {checked} row(s) against their pages; {changed} corrected", stage="combine")
    return notes
