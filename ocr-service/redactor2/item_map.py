"""
Deterministic page -> item mapping for RFQ spec packages.

The rule that makes this possible, confirmed across two unrelated designer
templates: the item reference code is printed on EVERY page belonging to that
item. Anderson/Miller put it in a labelled field ("ITEM NUMBER: PF-400") with a
"page 1 of 2" footer. The Four Seasons package repeats it in a running header
and again in the drawing title block ("MR-LT-500 MODEL ROOM JULY 8, 2024").

So mapping needs no model call. Find the codes on each page, and a page belongs
to the item whose code it carries. Pages carrying no code -- lamp cut sheets,
vendor tearsheets -- attach to the item they follow.

No PyMuPDF: AGPL, against the source delivery obligation.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from typing import Any

import pdfplumber

# A code is 2 to 4 groups of letters/digits joined by - or . -- MR-LT-503.1,
# PF-400, COR-LT-502, KMDL-503.1-LT -- or a single run mixing letters and
# digits, like LT507BR or CD500LT. Deliberately loose: this only produces
# CANDIDATES, which are then filtered by where they appear and how often.
CODE_RE = re.compile(
    r"\b("
    r"[A-Z]{1,5}(?:[-.][A-Z0-9]{1,6}){1,3}"      # MR-LT-503.1, PF-400
    r"|[A-Z]{2,5}\d{2,4}[A-Z]{0,3}"               # LT507BR, CD500LT
    r")\b"
)

# Codes are announced by these on templates that label them.
LABELS = ("ITEM NUMBER", "ITEM NO", "ITEM #", "ITEM CODE",
          "SPEC NUMBER", "DRAWING NUMBER", "TAG")

# Labels that announce a DOCUMENT identifier, never an item. A job or project
# number repeats in the header of every page, which otherwise reads as the
# strongest possible running-header signal and wins the roster outright.
DOC_LABELS = ("JOB #", "JOB NO", "JOB NUMBER", "PROJECT NO",
              "PROJECT NUMBER", "DRAWING SET", "SERIES #")

# Tokens the shape regex catches that are never item codes.
STOPWORDS = {
    "LED", "UL", "ADA", "OFCI", "OFOI", "CFCI", "CFOI", "FFE", "COM", "COL",
    "CFA", "GC", "AML", "USA", "PDF", "OAW", "OAD", "OAH", "TYP", "MFR",
    "E26", "E12", "A19", "T8", "MR16", "PAR30", "PAR38", "G9", "AC", "DC",
    "CRI", "CCT", "DTW", "RGB", "IP65", "NO", "N/A", "TM30", "SKU", "US",
    "II", "III", "IV",
}

# A date matches the code shape exactly -- "Aug-12-26" is indistinguishable
# from "MR-LT-503" to the regex. Reject on the month prefix instead.
MONTHS = {"JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG",
          "SEP", "SEPT", "OCT", "NOV", "DEC"}

# A page carrying this many distinct codes is a schedule, not an item page.
SCHEDULE_CODE_FLOOR = 3
SCHEDULE_WORDS = ("SCHEDULE", "ITEM NUMBER ITEM NAME", "LIGHTING SCHEDULE",
                  "FIXTURE SCHEDULE", "INDEX")

# Some PDFs embed fonts with a broken or missing ToUnicode CMap. pdfplumber
# then emits glyph ids -- "(cid:80)(cid:82)(cid:79)" -- instead of characters.
# In every case seen so far the cid IS the ASCII codepoint, so substitution
# recovers the text. These pages are NOT scans: the AMERISTAR package returned
# 27,000 characters of cid noise per page, which is exactly why the needs_ocr
# length check never fired and six of thirteen pages silently yielded no codes.
_CID_RE = re.compile(r"\(cid:(\d+)\)")

_PREFIX_RE = re.compile(r"^([A-Z]+)")

# A code present on this share of pages is a document identifier, not an item.
DOC_CODE_PAGE_SHARE = 0.70

# Consecutive code-free pages attached to the preceding item before we decide
# this is a different document rather than a continuation.
CARRY_FORWARD_MAX = 2


def _decode_cid(text: str) -> tuple[str, bool]:
    """Return (text, was_decoded). Cheap no-op when there are no cids."""
    if "(cid:" not in text:
        return text, False
    decoded = _CID_RE.sub(
        lambda m: chr(int(m.group(1))) if 32 <= int(m.group(1)) < 127 else " ",
        text,
    )
    return decoded, True


def _prefix(code: str) -> str:
    m = _PREFIX_RE.match(code)
    return m.group(1) if m else ""


def _plausible(code: str) -> bool:
    # Compare stripped of separators: "E-26" is the same socket designation as
    # "E26", "MR-16" as "MR16".
    if code in STOPWORDS or re.sub(r"[-.]", "", code) in STOPWORDS:
        return False
    if _PREFIX_RE.match(code) and _PREFIX_RE.match(code).group(1) in MONTHS:
        return False
    if not any(c.isdigit() for c in code):
        return False          # every real code carries a number
    if len(code) < 4 or len(code) > 24:
        return False
    return True


def _page_text_and_header(page) -> tuple[str, str, bool]:
    """Full page text, the top 22% where headers live, and whether cids were decoded."""
    full = page.extract_text() or ""
    full, cid = _decode_cid(full)
    try:
        top = page.crop((0, 0, page.width, page.height * 0.22))
        header = top.extract_text() or ""
        header, _ = _decode_cid(header)
    except Exception:
        header = ""
    return full.upper(), header.upper(), cid


# Context that proves a shape-matching token is NOT an item code. Each of
# these was a real false positive: an email local part read as a code, a finish
# reference "#PSB-5339", the RFQ number in a page header, and the worked
# example in a spec preamble's item-mark legend.
_REJECT_BEFORE = re.compile(
    r"(?:EXAMPLE\s*:?\s*|RFQ\s*[-#:]\s*|QUOTE\s*(?:NO\.?|#)\s*|#)$"
)
_REJECT_AFTER = re.compile(r"^\s*@")          # email local part

# "LT-126 (DL-506)" is one fixture carrying an alternate reference. The code in
# brackets is an alias; only the one outside them is the item.
_ALIAS_BEFORE = re.compile(
    r"[A-Z]{1,5}(?:[-.][A-Z0-9]{1,6}){1,3}\s*\(\s*$"
)
_EXT = re.compile(r"\.(?:PDF|DWG|DOC[XM]?|XLS[XM]?|JPG|PNG|TIF+)$")


def _codes_in(text: str) -> list[str]:
    """Codes on this page, with shape-matching noise rejected by context."""
    out: list[str] = []
    for m in CODE_RE.finditer(text):
        code = _EXT.sub("", m.group(1))        # "EN-501.PDF" -> "EN-501"
        if not _plausible(code):
            continue
        if _REJECT_BEFORE.search(text[max(0, m.start() - 24):m.start()]):
            continue
        if _REJECT_AFTER.match(text[m.end():m.end() + 4]):
            continue
        if _ALIAS_BEFORE.search(text[max(0, m.start() - 30):m.start()]):
            continue
        out.append(code)
    return out


def _labelled_codes(text: str) -> list[str]:
    """Codes sitting immediately after an explicit label."""
    out = []
    for label in LABELS:
        for m in re.finditer(re.escape(label) + r"\s*:?\s*([A-Z0-9][A-Z0-9.\-]{2,23})", text):
            cand = m.group(1).rstrip(".-")
            if _plausible(cand):
                out.append(cand)
    return out


def _doc_codes(text: str) -> list[str]:
    """Codes announced as a job/project/drawing-set number."""
    out = []
    for label in DOC_LABELS:
        for m in re.finditer(re.escape(label) + r"\s*:?\s*([A-Z0-9][A-Z0-9.\-]{2,23})", text):
            out.append(m.group(1).rstrip(".-"))
    return out


def profile_pages(pdf_bytes: bytes) -> list[dict]:
    """Per page: codes found, where, and whether it looks like a schedule."""
    pages = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            full, header, cid = _page_text_and_header(page)
            labelled = _labelled_codes(full)
            in_header = _codes_in(header)
            anywhere = _codes_in(full)
            distinct = set(anywhere)
            looks_schedule = (
                len(distinct) >= SCHEDULE_CODE_FLOOR
                and any(w in full for w in SCHEDULE_WORDS)
            )
            pages.append({
                "page": i,
                "chars": len(full),
                "labelled": labelled,
                "header_codes": in_header,
                "all_codes": anywhere,
                "distinct": sorted(distinct),
                "doc_codes": _doc_codes(full),
                "is_schedule": looks_schedule,
                "needs_ocr": len(full) < 80,
                "cid_decoded": cid,
            })
    return pages


def _roster_from(pages: list[dict]) -> tuple[list[str], str]:
    """The authoritative item list, and where it came from."""
    n = len(pages) or 1
    schedule = [p for p in pages if p["is_schedule"]]
    if schedule:
        codes, seen = [], set()
        for p in schedule:
            for c in p["all_codes"]:
                if c not in seen:
                    seen.add(c)
                    codes.append(c)
        # A code that appears ONLY on the schedule and nowhere else is
        # usually a cross-reference, not an item in this package.
        elsewhere = Counter(c for p in pages if not p["is_schedule"]
                            for c in p["distinct"])
        kept = [c for c in codes if elsewhere[c] > 0]
        if kept:
            return kept, f"schedule page {schedule[0]['page']}"
        return codes, f"schedule page {schedule[0]['page']} (unconfirmed)"

    # How many pages does each code appear on?
    pages_with: Counter = Counter()
    for p in pages:
        for c in set(p["distinct"]):
            pages_with[c] += 1

    # Explicitly labelled document identifiers always go.
    doc_ids = {c for p in pages for c in p["doc_codes"]}

    # A code on most pages is USUALLY a job number -- but in a single-item RFQ
    # the item's own code is on every page too, which is exactly the same
    # signal. So only apply the frequency rule when dropping the pervasive
    # codes still leaves a real multi-item roster behind. Elene's B-LT-01B sits
    # on 4 of 5 pages and is the only item in the package.
    pervasive = {c for c, k in pages_with.items()
                 if n >= 4 and k / n >= DOC_CODE_PAGE_SHARE}
    if pervasive:
        remainder: dict[str, list[str]] = {}
        for c in pages_with:
            if c in doc_ids or c in pervasive:
                continue
            remainder.setdefault(_prefix(c), []).append(c)
        if any(len(v) >= 2 for v in remainder.values()):
            doc_ids |= pervasive

    # Item codes come in families sharing an alpha prefix -- LF-101..LF-106,
    # DF-100..DF-152, LT-507..LT-512. A job number, a finish code (PSB-5339)
    # and an email fragment (TLRW3155) are each singletons, so the largest
    # family is the roster. This is what finds codes printed in a table's ITEM
    # column, which are never labelled and never inside the header crop.
    families: dict[str, list[str]] = {}
    for c in pages_with:
        if c in doc_ids:
            continue
        families.setdefault(_prefix(c), []).append(c)

    # Take EVERY family, not just the largest. An RFQ commonly spans several
    # area prefixes -- CB (Central Bar), EN (Entry), RE (Restaurant) -- and
    # keeping only the biggest silently drops whole areas.
    candidates = [c for fam in families.values() for c in fam]
    biggest = max((len(v) for v in families.values()), default=0)
    if candidates and biggest < 2:
        # No family: a single-item package. Take the code that anchors the most
        # pages and drop the rest -- finish references (GLF-02), document
        # pointers (BLT01B) and stray callouts each appear once.
        top = max(candidates, key=lambda c: pages_with[c])
        if pages_with[top] >= 2:
            return [top], f"single item, code on {pages_with[top]} of {n} pages"
    if candidates:
        order: dict[str, int] = {}
        for p in pages:
            for c in p["distinct"]:
                order.setdefault(c, p["page"])
        candidates.sort(key=lambda c: order.get(c, 9999))
        fams = sorted({_prefix(c) for c in candidates})
        label = ", ".join(f"{f}-" for f in fams[:4]) + ("..." if len(fams) > 4 else "")
        return candidates, f"code families {label} across {len(candidates)} items"

    # Single-item packages and anything unfamilied: fall back to the original
    # labelled/header voting. A purely numeric labelled code scores low -- an
    # "Item #: 69190871" on a manufacturer row is a SKU, not a fixture tag.
    votes: Counter = Counter()
    for p in pages:
        for c in p["labelled"]:
            if c not in doc_ids:
                votes[c] += 1 if c.isdigit() else 3
        for c in set(p["header_codes"]):
            if c not in doc_ids:
                votes[c] += 2
    codes = [c for c, v in votes.items() if v >= 2]
    order = {}
    for p in pages:
        for c in p["labelled"] + p["header_codes"]:
            order.setdefault(c, p["page"])
    codes.sort(key=lambda c: order.get(c, 9999))
    return codes, "labelled or header codes, no family found"


def map_pages(pdf_bytes: bytes) -> dict[str, Any]:
    """Full mapping: roster, page assignments, and everything left over."""
    pages = profile_pages(pdf_bytes)
    roster, source = _roster_from(pages)
    roster_set = set(roster)

    assignment: dict[int, str | None] = {}
    reasons: dict[int, str] = {}

    for p in pages:
        n = p["page"]
        if p["is_schedule"]:
            assignment[n] = None
            reasons[n] = "schedule page"
            continue

        # Strongest signal first: an explicitly labelled code on this page.
        labelled = [c for c in p["labelled"] if c in roster_set]
        if len(set(labelled)) == 1:
            assignment[n] = labelled[0]
            reasons[n] = "labelled item number"
            continue

        # Next: a single roster code in the running header.
        head = [c for c in p["header_codes"] if c in roster_set]
        if len(set(head)) == 1:
            assignment[n] = head[0]
            reasons[n] = "code in page header"
            continue

        # Next: exactly one roster code anywhere on the page.
        anywhere = [c for c in p["distinct"] if c in roster_set]
        if len(anywhere) == 1:
            assignment[n] = anywhere[0]
            reasons[n] = "only code on page"
            continue

        if len(anywhere) > 1:
            # Several codes. Prefer whichever appears most often -- on a
            # continuation page the running header repeats, references do not.
            counts = Counter(c for c in p["all_codes"] if c in roster_set)
            top, second = counts.most_common(2) + [(None, 0)] * (2 - len(counts))
            if second is None or top[1] > second[1]:
                assignment[n] = top[0]
                reasons[n] = f"most frequent of {len(anywhere)} codes"
                continue
            first = min(anywhere, key=lambda c: p["all_codes"].index(c))
            assignment[n] = first
            reasons[n] = f"first of {len(anywhere)} codes on the page"
            continue

        assignment[n] = None
        reasons[n] = "no code found"

    # Cut sheets and tearsheets carry no code but sit inside an item's run.
    # Attach them to the item above, but only if the item continues below or
    # this is the tail of that item's run -- never across a schedule page.
    # A cut sheet or tearsheet carries no code but sits inside an item's run.
    # Cap the run: more than CARRY_FORWARD_MAX consecutive code-free pages is a
    # separate document appended to the RFQ -- a spec preamble, terms and
    # conditions -- not a continuation, and swallowing it would put fifteen
    # irrelevant pages in one item's folder.
    ordered = sorted(assignment)
    run = 0
    for idx, n in enumerate(ordered):
        if assignment[n] is not None or reasons[n] == "schedule page":
            run = 0
            continue
        if reasons[n] != "no code found":
            continue
        prev = next((assignment[m] for m in reversed(ordered[:idx])
                     if assignment[m] is not None), None)
        if prev is None:
            continue
        run += 1
        if run > CARRY_FORWARD_MAX:
            reasons[n] = "no code, beyond continuation run (separate document?)"
            continue
        assignment[n] = prev
        reasons[n] = "no code, follows " + prev

    items = []
    for code in roster:
        pg = sorted(n for n, c in assignment.items() if c == code)
        items.append({"anchor_code": code, "page_numbers": pg,
                      "page_count": len(pg)})

    unmapped = sorted(n for n, c in assignment.items() if c is None)

    return {
        "page_count": len(pages),
        "roster_source": source,
        "item_count": len(items),
        "items": items,
        "unmapped_pages": unmapped,
        "page_detail": [
            {"page": p["page"], "item": assignment[p["page"]],
             "why": reasons[p["page"]], "needs_ocr": p["needs_ocr"],
             "codes_seen": p["distinct"]}
            for p in pages
        ],
        "warnings": _warn(items, unmapped, pages),
    }


def _warn(items, unmapped, pages) -> list[str]:
    w = []
    empty = [i["anchor_code"] for i in items if not i["page_numbers"]]
    if empty:
        w.append(f"items on the roster with no pages: {', '.join(empty)}")
    if unmapped:
        w.append(f"pages assigned to no item: {unmapped}")
    ocr = [p["page"] for p in pages if p["needs_ocr"]]
    if ocr:
        w.append(f"pages with no usable text layer, need OCR: {ocr}")
    # Not a failure -- the decode works -- but it must be visible, because it
    # is the class of problem that produces confident wrong answers, not errors.
    cid = [p["page"] for p in pages if p.get("cid_decoded")]
    if cid:
        w.append(f"pages with broken font encoding, cid-decoded: {cid}")
    seen: Counter = Counter()
    for i in items:
        for n in i["page_numbers"]:
            seen[n] += 1
    dupes = [n for n, c in seen.items() if c > 1]
    if dupes:
        w.append(f"pages claimed by more than one item: {dupes}")
    if not items:
        w.append("no items detected at all")
    return w
