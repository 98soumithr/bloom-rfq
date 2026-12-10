"""
L3 DETECT -- find candidates. Nothing is painted here.

Every detector is tuned against a specific real failure from the 26-file
archive. The matcher deliberately runs loose: a false candidate costs one
adjudication call in L4, a missed candidate is a leak nobody catches.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict

from .read import Word


@dataclass
class Candidate:
    page: int
    text: str
    box: tuple[int, int, int, int]
    source: str          # register | pattern | label_value | image_logo | vision_logo
    kind: str            # entity type, pattern name, or "logo"
    entity_id: str = ""
    context: str = ""
    confidence: float = 1.0

    def dict(self) -> dict:
        d = asdict(self)
        d["box"] = list(self.box)
        return d


# ------------------------------------------------------------ normalisation

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _squash(words: list[Word]) -> str:
    return norm("".join(w.text for w in words))


def _near(a: Word, b: Word) -> bool:
    """Are two words on the same visual line and adjacent?"""
    if abs((a.y0 + a.y1) / 2 - (b.y0 + b.y1) / 2) > max(8, (a.y1 - a.y0) * 0.6):
        return False
    gap = b.x0 - a.x1
    return -5 <= gap <= max(40, (a.y1 - a.y0) * 2.5)


def _merge_box(words: list[Word]) -> tuple[int, int, int, int]:
    return (min(w.x0 for w in words), min(w.y0 for w in words),
            max(w.x1 for w in words), max(w.y1 for w in words))


def _lines(words: list[Word]) -> list[list[Word]]:
    """Rebuild visual rows from word geometry.

    OCR splits one printed row whenever a rule or a wide gap interrupts it, so
    grouping by the reported line number alone loses phrases that straddle a
    column rule.
    """
    rows: dict[int, list[Word]] = {}
    for w in words:
        key = round((w.y0 + w.y1) / 2 / 14)
        rows.setdefault(key, []).append(w)
    return [sorted(r, key=lambda w: w.x0) for _, r in sorted(rows.items())]


def _levenshtein_le1(a: str, b: str) -> bool:
    """True if a and b differ by at most one edit. For OCR slips."""
    if abs(len(a) - len(b)) > 1:
        return False
    if a == b:
        return True
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    for i in range(len(long)):
        if short == long[:i] + long[i + 1:]:
            return True
    return False


# -------------------------------------------------------------- 1. register

def match_register(words: list[Word], register: dict, page: int) -> list[Candidate]:
    """Find every register variant on the page.

    Matches exact, case/punctuation-insensitive, across line breaks, letter-spaced,
    squashed, one-character OCR slips, and inside URLs/emails.
    """
    out: list[Candidate] = []
    variants: list[tuple[str, str, str, str]] = []   # (normed, raw, entity_id, type)
    for e in register.get("entities", []):
        for v in e["variants"]:
            n = norm(v)
            if len(n) >= 4:                      # "RG" alone is too short to match safely
                variants.append((n, v, e["id"], e["type"]))
            elif len(n) >= 2:
                variants.append(("\x00" + n, v, e["id"], e["type"]))  # exact-token only

    rows = _lines(words)
    for row in rows:
        for i in range(len(row)):
            # windows of 1..6 adjacent words
            for j in range(i + 1, min(i + 7, len(row) + 1)):
                span = row[i:j]
                if j - i > 1 and not all(_near(span[k], span[k + 1])
                                         for k in range(len(span) - 1)):
                    break
                squashed = _squash(span)
                if len(squashed) < 2:
                    continue
                # A rotated title block and body text can land on the same
                # visual row, interleaving an unrelated token between the two
                # halves of a name ("ABIGAIL precedence RIVAS"). Also try the
                # span with one interior word dropped, so the name still
                # matches. Only the matched words are boxed.
                alts = [(squashed, span)]
                if 3 <= len(span) <= 4:
                    for drop in range(1, len(span) - 1):
                        sub = span[:drop] + span[drop + 1:]
                        alts.append((_squash(sub), sub))

                for n, raw, eid, etype in variants:
                    exact_only = n.startswith("\x00")
                    key = n[1:] if exact_only else n
                    matched = None
                    for cand_norm, cand_span in alts:
                        if exact_only:
                            ok = (len(cand_span) == 1 and cand_norm == key)
                        else:
                            ok = (cand_norm == key
                                  or key in cand_norm             # inside a URL/email
                                  or (len(key) >= 5
                                      and _levenshtein_le1(cand_norm, key)))
                        if ok:
                            matched = cand_span
                            break
                    if matched:
                        out.append(Candidate(
                            page=page, text=" ".join(w.text for w in matched),
                            box=_merge_box(matched), source="register",
                            kind=etype, entity_id=eid,
                            context=" ".join(w.text for w in row)[:200]))
                        break
    return _dedupe(out)


# --------------------------------------------------------------- 2. patterns

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
EMAIL_HEAD = re.compile(r"[A-Za-z0-9._%+\-]{2,}@[A-Za-z0-9.\-]*$")
URL = re.compile(r"(https?://|www\.)[^\s]{4,}|[A-Za-z0-9\-]{3,}\.(com|net|org|mx|ca|co|uk|au|io)\b",
                 re.I)
PHONE = re.compile(r"(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}")
PHONE_INTL = re.compile(r"\+\d[\d\s().\-]{7,}\d")
ZIP = re.compile(r"\b\d{5}(?:-\d{4})?\b|\b[A-Z]\d[A-Z][ ]?\d[A-Z]\d\b")
STREET = re.compile(r"\b\d{1,6}\s+[A-Z][A-Za-z.\-]*(\s+[A-Za-z.\-]+){0,4}\s+"
                    r"(St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|"
                    r"Way|Sq|Square|Pl|Place|Suite|Ste|Floor|Fl)\b", re.I)
PRICE = re.compile(r"\$\s?[\d,]+(?:\.\d{2})?")

LABELS = re.compile(
    r"^(vendor|manufacturer|mfr|mfg|source|supplier|contact|attn|attention|rep|"
    r"representative|email|e-mail|phone|tel|fax|website|web|address|prepared\s*by|"
    r"drawn\s*by|checked\s*by|designer|client|owner|project\s*name|property|firm|"
    r"consultant|purchasing\s*agent|point\s*of\s*contact)\s*[:#]?$", re.I)


def match_patterns(words: list[Word], page: int) -> list[Candidate]:
    out: list[Candidate] = []
    for row in _lines(words):
        line = " ".join(w.text for w in row)

        def mark(span_words, kind):
            if span_words:
                out.append(Candidate(page, " ".join(w.text for w in span_words),
                                     _merge_box(span_words), "pattern", kind,
                                     context=line[:200]))

        for w in row:
            t = w.text
            if EMAIL.search(t):
                mark([w], "email")
            elif URL.search(t) and len(t) > 6:
                mark([w], "url")
            elif PHONE_INTL.fullmatch(t.strip()) or PHONE.fullmatch(t.strip()):
                mark([w], "phone")
            elif PRICE.fullmatch(t.strip()):
                mark([w], "price")

        # phone split over 2-3 tokens: "704-765-2285" vs "(310) 989 9336"
        for i in range(len(row) - 1):
            for j in (2, 3):
                span = row[i:i + j]
                if len(span) < j or not all(_near(span[k], span[k + 1])
                                            for k in range(len(span) - 1)):
                    continue
                joined = "".join(w.text for w in span)
                if PHONE.fullmatch(joined) or PHONE_INTL.fullmatch(joined):
                    mark(span, "phone")

        # email broken across a line break: "tsandassociat" + "ed.com"
        if row and EMAIL_HEAD.search(row[-1].text):
            mark([row[-1]], "email")

    # Addresses last: a street line and its city/postcode line are often
    # stacked in a drawing title block, so requiring both on ONE line (as the
    # engine did) misses "811-823 W. MAIN STREET / LOUISVILLE, KENTUCKY"
    # entirely. Accept a street line on its own; a bare postcode still needs a
    # street nearby, or "MODEL NO" and finish codes start scoring as addresses.
    rows = _lines(words)
    for idx, row in enumerate(rows):
        line = " ".join(w.text for w in row)
        m = STREET.search(line)
        if not m:
            continue
        # Cover the whole matched run, from the street NUMBER to the suffix.
        # Character offsets have to be widened to WHOLE words first: the regex
        # matches "823 W. MAIN STREET" inside the token "811-823", so a naive
        # token index lands one word late and ships the street number in the
        # clear. Half an address is not a redaction.
        span = _words_spanning(row, line, m.start(), m.end()) or row
        out.append(Candidate(page, " ".join(w.text for w in span),
                             _merge_box(span), "pattern", "postal_address",
                             context=line[:200]))
        # the city/state/postcode line directly below
        for nxt in rows[idx + 1:idx + 3]:
            nline = " ".join(w.text for w in nxt)
            if ZIP.search(nline) or re.search(
                    r"^[A-Z][A-Za-z .]+,\s*[A-Z]{2}\b|^[A-Z][A-Za-z ]+,\s*[A-Z][a-z]+$",
                    nline.strip()):
                out.append(Candidate(page, nline, _merge_box(nxt), "pattern",
                                     "postal_address", context=nline[:200]))
                break
    return _dedupe(out)


# ------------------------------------------------------------ 3. label/value

def match_label_values(words: list[Word], page: int) -> list[Candidate]:
    """After 'Vendor:' or 'Contact:', mark the VALUE. The label stays.

    POLICY.md is explicit that form labels are the document's structure and must
    survive; only the value goes. Swish lost 'FOB:' and 'Ship Via:' because a box
    grew sideways into the next column, so the value stops at a column gap.
    """
    out: list[Candidate] = []
    for row in _lines(words):
        for i, w in enumerate(row):
            label = w.text.rstrip(":#").strip()
            if not LABELS.match(label + ":"):
                continue
            value: list[Word] = []
            prev = w
            for nxt in row[i + 1:]:
                gap = nxt.x0 - prev.x1
                if gap > max(60, (nxt.y1 - nxt.y0) * 4):     # column break
                    break
                if LABELS.match(nxt.text.rstrip(":#") + ":"):
                    break
                value.append(nxt)
                prev = nxt
                if len(value) >= 8:
                    break
            if value:
                out.append(Candidate(
                    page, " ".join(v.text for v in value), _merge_box(value),
                    "label_value", "label_value",
                    context=f"{w.text} " + " ".join(v.text for v in value)[:180],
                    confidence=0.6))
    return _dedupe(out)


def _words_spanning(row: list[Word], line: str, c0: int, c1: int) -> list[Word]:
    """Words that overlap the character range [c0, c1) of the joined line.

    Any word even partly inside the match is included whole -- a box that clips
    a token leaves the rest of it readable.
    """
    out, pos = [], 0
    for w in row:
        start, end = pos, pos + len(w.text)
        if start < c1 and end > c0:
            out.append(w)
        pos = end + 1                       # the single space used to join
    return out


def _dedupe(cands: list[Candidate]) -> list[Candidate]:
    seen, out = set(), []
    for c in cands:
        key = (c.page, c.source, c.kind, tuple(v // 6 for v in c.box))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def merge_overlaps(cands: list[Candidate]) -> list[Candidate]:
    """Collapse boxes that sit on top of each other, keeping the strongest."""
    rank = {"register": 3, "pattern": 3, "image_logo": 2, "vision_logo": 2,
            "label_value": 1}
    out: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -rank.get(c.source, 0)):
        keep = True
        for o in out:
            if o.page != c.page:
                continue
            ix = max(0, min(o.box[2], c.box[2]) - max(o.box[0], c.box[0]))
            iy = max(0, min(o.box[3], c.box[3]) - max(o.box[1], c.box[1]))
            area_c = max(1, (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]))
            if ix * iy / area_c > 0.7:
                keep = False
                break
        if keep:
            out.append(c)
    return out
