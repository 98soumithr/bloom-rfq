"""
L3 DETECT -- find candidates. Nothing is painted here.

Three independent signals, chosen because they fail in different places:

  MEANING     the register and the page structure call, from L2. Knows that
              "Vertie Estudio" is a studio and "Window Treatment" is not. Blind
              to what it cannot see.

  ROLE        where a phrase sits in the page's structure. Everything in a
              title block, letterhead, footer or vendor block is identity by
              construction. Blind to identity in body prose.

  REPETITION  the same mark in the same margin across most sheets is an
              identity whether or not it is an ordinary English word -- a maker
              may call itself Absolute, Menu or Bocci. Blind to one-offs.

Plus deterministic patterns, which have no opinion about meaning at all.

Every fix in this file traces to a specific failure in the Sunset Station
output:

  boxes are per-RUN, never one merged rectangle
      `_merge_box` over a bucketed row containing words from three columns is
      what painted a full-width bar through page 1's table and blanked the item
      code cell on page 14. A span that straddles a column gap now paints two
      small boxes.

  substring matching is restricted
      `key in cand_norm` was commented "inside a URL/email" but never checked
      that the candidate WAS a URL or email, so any 4-character register
      variant matched inside any longer word. That is how EDGES lost its middle
      in "SMOOTHED AND EASED".

  the address rule narrows its second line
      it used to paint `_merge_box(nxt)` over the ENTIRE following row, which
      in a table is edge to edge, unconditionally.

  label -> value looks BELOW as well as right
      these RFQs stack "Specified Vendor:" over the value. The old rule only
      walked rightwards along the same row, so on this layout it almost never
      fired, and whether a vendor was caught came down to luck in the register.

  the email TAIL is marked
      the old rule caught the head of a split address ("tsandassociat") and
      left the tail ("ed.com") readable on the next row, which is exactly what
      shipped on Sunset Station pages 1 and 8.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, asdict

from . import geom
from .read import Word


@dataclass
class Candidate:
    page: int
    text: str
    boxes: list[geom.Box]
    source: str          # register | pattern | label_value | region | repetition
                         # | image_logo | artwork_logo | unread | correction
    kind: str            # entity type, pattern name, or "logo"
    entity_id: str = ""
    context: str = ""
    confidence: float = 1.0
    words: list[int] = field(default_factory=list)
    reason: str = ""

    @property
    def box(self) -> geom.Box:
        """Hull of the runs. For reporting and overlap tests only, never painted."""
        return geom.union(self.boxes) if self.boxes else (0, 0, 0, 0)

    def dict(self) -> dict:
        d = asdict(self)
        d["boxes"] = [list(b) for b in self.boxes]
        d["hull"] = list(self.box)
        return d


def make(page: int, words: list[Word], source: str, kind: str, **kw) -> Candidate:
    """Build a candidate from matched words. Boxes come from word geometry."""
    return Candidate(page=page,
                     text=" ".join(w.text for w in words)[:200],
                     boxes=geom.boxes_for(words),
                     source=source, kind=kind,
                     words=[w.idx for w in words], **kw)


# ------------------------------------------------------------ normalisation

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _squash(words: list[Word]) -> str:
    return norm("".join(w.text for w in words))


def fuzzy_contains(haystack_norm: str, probe: str, window: int = 90) -> bool:
    """Is `probe` present in normalised text that OCR may have mangled?

    An exact substring test is not good enough for a leak check, and the first
    harness run proved it: "BOII Lighting" was plainly readable on the page and
    came back from OCR as "boll110glightingde", so `norm(probe) in text` said
    no and the leak went unreported. A check that misses the thing it exists to
    find is worse than no check, because it produces a clean score.

    So: exact first, then a token test with a proximity window. Every token of
    four characters or more must appear, and they must appear close together --
    without the window, "boii" anywhere plus the word "lighting" anywhere would
    flag every page in a lighting RFQ.
    """
    p = norm(probe)
    if not p:
        return False
    if p in haystack_norm:
        return True
    tokens = [norm(t) for t in re.split(r"\W+", probe) if len(norm(t)) >= 4]
    if len(tokens) < 2:
        return False

    # Fold characters OCR routinely confuses before comparing. "BOII Lighting"
    # came back from a redacted page as "boll110glightingde": the anchor token
    # matched, the other did not, and the leak scored zero. i/l/1 and o/0 are
    # the same ink at 300 dpi through a JPEG ladder.
    hay = _ocr_fold(haystack_norm)
    tokens = [_ocr_fold(t) for t in tokens]
    anchor = max(tokens, key=len)
    others = [t for t in tokens if t != anchor]
    start = 0
    while True:
        at = hay.find(anchor, start)
        if at < 0:
            return False
        lo = max(0, at - window)
        hi = min(len(hay), at + len(anchor) + window)
        chunk = hay[lo:hi]
        if all(t in chunk for t in others):
            return True
        start = at + 1


_FOLD = str.maketrans({"l": "i", "1": "i", "|": "i", "0": "o", "5": "s",
                       "8": "b", "9": "g", "q": "g", "2": "z"})


def _ocr_fold(s: str) -> str:
    return s.translate(_FOLD).replace("rn", "m")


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


# --------------------------------------------------------------- patterns

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
EMAIL_HEAD = re.compile(r"[A-Za-z0-9._%+\-]{2,}@[A-Za-z0-9.\-]*$")
EMAIL_TAIL = re.compile(r"^[A-Za-z0-9.\-]*\.(com|net|org|mx|ca|co|uk|au|io|us)\b",
                        re.I)
URL = re.compile(r"(https?://|www\.)[^\s]{4,}"
                 r"|[A-Za-z0-9\-]{3,}\.(com|net|org|mx|ca|co|uk|au|io)\b", re.I)
PHONE = re.compile(r"(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}")
PHONE_INTL = re.compile(r"\+\d[\d\s().\-]{7,}\d")
PHONE_LABEL = re.compile(r"^(p|t|f|tel|ph|phone|fax|mobile|cell|m|o|office|d|direct)[:.]?$",
                         re.I)
ZIP = re.compile(r"\b\d{5}(?:-\d{4})?\b|\b[A-Z]\d[A-Z][ ]?\d[A-Z]\d\b")
STREET = re.compile(r"\b\d{1,6}\s+[A-Z][A-Za-z.\-]*(\s+[A-Za-z.\-]+){0,4}\s+"
                    r"(St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|"
                    r"Way|Sq|Square|Pl|Place|Suite|Ste|Floor|Fl)\b", re.I)
CITY_LINE = re.compile(r"^[A-Z][A-Za-z .]+,\s*[A-Z]{2}\b"
                       r"|^[A-Z][A-Za-z ]+,\s*[A-Z][a-z]+$")
PRICE = re.compile(r"\$\s?[\d,]+(?:\.\d{2})?")
URLISH = re.compile(r"[@]|(https?://)|(www\.)|(\.[a-z]{2,4}\b)", re.I)

LABELS = re.compile(
    r"^(vendor|manufacturer|mfr|mfg|source|supplier|contact|attn|attention|rep|"
    r"representative|email|e-mail|phone|tel|fax|website|web|address|designer|"
    r"client|owner|property|firm|consultant|agent)\s*[:#]?$", re.I)

# Multi-word labels, matched across two adjacent tokens. "PROJECT NAME:" and
# "Specified Vendor:" could never match the single-token rule.
LABEL_PAIRS = {
    ("project", "name"), ("specified", "vendor"), ("prepared", "by"),
    ("drawn", "by"), ("checked", "by"), ("purchasing", "agent"),
    ("point", "of"), ("design", "firm"), ("sold", "to"), ("ship", "to"),
    ("lighting", "designer"), ("interior", "designer"),
}


def match_patterns(words: list[Word], page: int,
                   grid: "geom.CellGrid | None" = None) -> list[Candidate]:
    out: list[Candidate] = []
    all_rows = geom.rows(words)
    mh = geom.median_height(words)

    for ri, row in enumerate(all_rows):
        line = " ".join(w.text for w in row)

        def mark(span, kind, conf=1.0):
            if span:
                out.append(make(page, span, "pattern", kind,
                                context=line[:200], confidence=conf))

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

        # A phone split over 2-4 tokens: "(405) 413-8713", "704 765 2285".
        # Widened from 3 to 4 because "P: (405) 413-8713" puts the label in the
        # run and the old window stopped one token short.
        for i in range(len(row)):
            for j in (2, 3, 4):
                span = row[i:i + j]
                if len(span) < j:
                    continue
                if not all(geom.adjacent(span[k], span[k + 1], mh)
                           for k in range(len(span) - 1)):
                    continue
                joined = "".join(w.text for w in span)
                if PHONE.fullmatch(joined) or PHONE_INTL.fullmatch(joined):
                    mark(span, "phone")
                    break

        # "P:" / "T:" / "Phone:" followed by digits, where the digits alone did
        # not fullmatch because OCR split them oddly.
        for i, w in enumerate(row[:-1]):
            if not PHONE_LABEL.match(w.text.strip()):
                continue
            tail = [x for x in row[i + 1:i + 5]
                    if sum(c.isdigit() for c in x.text) >= 3]
            if tail and sum(sum(c.isdigit() for c in x.text) for x in tail) >= 7:
                mark(tail, "phone", conf=0.9)

        # An email broken across a line break. The old rule marked the HEAD
        # ("tsandassociat") and left the TAIL ("ed.com") readable on the next
        # row -- which is what shipped as "a.com" and "c.com" on Sunset Station.
        if row and EMAIL_HEAD.search(row[-1].text):
            mark([row[-1]], "email")
            if ri + 1 < len(all_rows) and all_rows[ri + 1]:
                nxt = all_rows[ri + 1][0]
                if EMAIL_TAIL.match(nxt.text):
                    out.append(make(page, [nxt], "pattern", "email",
                                    context=f"tail of {row[-1].text}"[:200]))

    # Addresses. A street line and its city/postcode line are usually stacked
    # in a title block, so requiring both on ONE line misses "811-823 W. MAIN
    # STREET / LOUISVILLE, KENTUCKY" entirely. A bare postcode still needs a
    # street nearby, or "MODEL NO" and finish codes start scoring as addresses.
    for idx, row in enumerate(all_rows):
        line = " ".join(w.text for w in row)
        m = STREET.search(line)
        if not m:
            continue
        # Character offsets are widened to WHOLE words: the regex matches
        # "823 W. MAIN STREET" inside the token "811-823", so a naive token
        # index lands one word late and ships the street number in the clear.
        span = _words_spanning(row, line, m.start(), m.end()) or row
        out.append(make(page, span, "pattern", "postal_address",
                        context=line[:200]))
        for nxt in all_rows[idx + 1:idx + 3]:
            nline = " ".join(w.text for w in nxt)
            if not (ZIP.search(nline) or CITY_LINE.search(nline.strip())):
                continue
            # Narrow to the matched part instead of painting the whole row.
            zm = ZIP.search(nline) or CITY_LINE.search(nline.strip())
            sub = _words_spanning(nxt, nline, 0, zm.end()) or nxt
            out.append(make(page, sub, "pattern", "postal_address",
                            context=nline[:200]))
            break
    return _clip_all(_dedupe(out), grid)


# ---------------------------------------------------------------- register

def match_register(words: list[Word], register: dict, page: int,
                   grid: "geom.CellGrid | None" = None) -> list[Candidate]:
    """Find every register variant on the page.

    Matches exact, case- and punctuation-insensitive, across adjacent words,
    letter-spaced, squashed, one-character OCR slips, and inside URLs or emails
    -- but substring matching is now restricted to tokens that actually look
    like a URL or an email, and needs six characters rather than four. The old
    unrestricted rule let a four-letter variant match inside any longer word.
    """
    out: list[Candidate] = []
    variants: list[tuple[str, str, str, str]] = []   # (normed, raw, id, type)
    for e in register.get("entities", []):
        for v in e.get("variants", []):
            n = norm(v)
            if len(n) >= 4:
                variants.append((n, v, e["id"], e["type"]))
            elif len(n) >= 2:
                # "RG" alone is too short to match safely: exact token only.
                variants.append(("\x00" + n, v, e["id"], e["type"]))

    if not variants:
        return []

    mh = geom.median_height(words)
    for row in geom.rows(words):
        # LONGEST match first. This loop used to try spans shortest-first and
        # stop at the first hit, so when the register held both "Bloom" and
        # "Bloom Lighting Group" it painted "Bloom" and left "Lighting Group"
        # readable -- a partial redaction, the same shape as "SUNSET ████ NV",
        # and it happens to every entity whose variants include a short form.
        # After a hit, the scan resumes PAST the matched words.
        i = 0
        while i < len(row):
            matched_to = None
            for j in range(min(i + 7, len(row)), i, -1):
                span = row[i:j]
                if j - i > 1 and not all(geom.adjacent(span[k], span[k + 1], mh)
                                         for k in range(len(span) - 1)):
                    continue
                squashed = _squash(span)
                if len(squashed) < 2:
                    continue
                # A rotated title block and body text can land on the same
                # visual row, interleaving an unrelated token between the two
                # halves of a name ("ABIGAIL precedence RIVAS"). Try the span
                # with one interior word dropped too. Only matched words box.
                alts = [(squashed, span)]
                if 3 <= len(span) <= 4:
                    for drop in range(1, len(span) - 1):
                        sub = span[:drop] + span[drop + 1:]
                        alts.append((_squash(sub), sub))

                hit = None
                for n, raw, eid, etype in variants:
                    exact_only = n.startswith("\x00")
                    key = n[1:] if exact_only else n
                    for cand_norm, cand_span in alts:
                        if exact_only:
                            ok = (len(cand_span) == 1 and cand_norm == key)
                        else:
                            ok = cand_norm == key
                            if not ok and len(key) >= 6:
                                token = "".join(w.text for w in cand_span)
                                if URLISH.search(token) and key in cand_norm:
                                    ok = True
                            if not ok and len(key) >= 5:
                                ok = _levenshtein_le1(cand_norm, key)
                        if ok:
                            hit = (cand_span, eid, etype, raw)
                            break
                    if hit:
                        break
                if hit:
                    cand_span, eid, etype, raw = hit
                    out.append(make(page, cand_span, "register", etype,
                                    entity_id=eid,
                                    context=" ".join(w.text for w in row)[:200],
                                    reason=f"register variant '{raw}'"))
                    matched_to = j
                    break
            i = matched_to if matched_to else i + 1
    return _clip_all(_dedupe(out), grid)


# ------------------------------------------------------------- label/value

def match_label_values(words: list[Word], page: int,
                       grid: "geom.CellGrid | None" = None) -> list[Candidate]:
    """After 'Vendor:' or 'Contact:', mark the VALUE. The label stays.

    POLICY.md is explicit that form labels are the document's structure and must
    survive; only the value goes.

    Two changes. Multi-word labels are matched across adjacent tokens, so
    "Specified Vendor:" and "PROJECT NAME:" work at all. And when nothing
    follows on the same row, the value is taken from the row BELOW, within the
    label's own column -- which is how every spec sheet in this archive is laid
    out, and why the old rightwards-only rule almost never fired on them.
    """
    out: list[Candidate] = []
    all_rows = geom.rows(words)
    mh = geom.median_height(words)

    for ri, row in enumerate(all_rows):
        i = 0
        while i < len(row):
            w = row[i]
            token = w.text.rstrip(":#").strip()
            span_len = 1
            matched = bool(LABELS.match(token + ":"))
            if not matched and i + 1 < len(row):
                pair = (token.lower(), row[i + 1].text.rstrip(":#").strip().lower())
                if pair in LABEL_PAIRS:
                    matched, span_len = True, 2
            if not matched:
                i += 1
                continue

            last = row[i + span_len - 1]
            value: list[Word] = []
            prev = last
            for nxt in row[i + span_len:]:
                gap = nxt.x0 - prev.x1
                if gap > mh * 4:                       # column break
                    break
                if LABELS.match(nxt.text.rstrip(":#") + ":"):
                    break
                value.append(nxt)
                prev = nxt
                if len(value) >= 8:
                    break

            if not value:
                # Stacked layout: the value sits under the label, inside the
                # label's own column.
                col = None
                if grid is not None and grid.has_columns:
                    col = grid.column_of((last.x0, last.y0, last.x1, last.y1))
                for below in all_rows[ri + 1:ri + 4]:
                    picked = [b for b in below
                              if (col is None or (col[0] <= b.x0 and b.x1 <= col[1]))
                              and abs(b.x0 - w.x0) < mh * 8]
                    picked = [b for b in picked
                              if not LABELS.match(b.text.rstrip(":#") + ":")]
                    if picked:
                        value.extend(picked[:8])
                        if len(value) >= 8:
                            break

            if value:
                out.append(make(page, value, "label_value", "label_value",
                                context=(f"{w.text} " + " ".join(
                                    v.text for v in value))[:200],
                                confidence=0.6,
                                reason=f"value of label '{w.text}'"))
            i += span_len
    return _clip_all(_dedupe(out), grid)


# ------------------------------------------------------------- region roles

def candidates_from_regions(pr, structure: dict,
                            identity_roles: set[str]) -> list[Candidate]:
    """Words inside an identity region, and the model's explicit identity spans.

    A vendor block goes as a BLOCK -- name, street, city, contact, email --
    rather than depending on which individual pattern happened to fire on which
    page. That is the direct fix for a manufacturer being painted on page 1 and
    readable on pages 4, 6, 10 and 12 of a document whose spec pages are
    identical in layout.
    """
    by_idx = pr.by_index()
    out: list[Candidate] = []

    for it in structure.get("identities", []) or []:
        ws = [by_idx[i] for i in it["words"] if i in by_idx]
        if ws:
            out.append(make(pr.page, ws, "region", it.get("type", "unknown"),
                            context=str(it.get("name", ""))[:120],
                            reason="named by page structure pass"))

    # A ROLE is a suspicion, not a verdict. The first build painted every word
    # in any region labelled title_block / letterhead / footer / vendor_block,
    # and on Four Seasons Telluride that was 87 of 211 boxes: the model called
    # the instructions area a "footer" and the fixture name a "title block",
    # so the form labels, "CUSTOM TO BID", the boilerplate and the fixture
    # description itself were all blacked out. A vendor block holds labels and
    # placeholder values as well as names.
    #
    # So words in an identity-role region become WEAK candidates that go to
    # adjudication, where the line they sit on is visible and "VENDOR CONTACT"
    # or "CUSTOM TO BID" is obviously not a party. The model's explicit
    # identity spans above stay strong.
    for r in structure.get("regions", []) or []:
        if r["role"] not in identity_roles:
            continue
        for run_ in geom.runs([by_idx[i] for i in r["words"] if i in by_idx]):
            out.append(make(pr.page, run_, "region_role", "region_" + r["role"],
                            context=" ".join(w.text for w in run_)[:200],
                            confidence=0.4,
                            reason=f"sits in a region the model called "
                                   f"{r['role']}"))
    return _clip_all(_dedupe(out), pr.grid)


def keep_boxes(pr, structure: dict, keep_roles: set[str]) -> list[geom.Box]:
    """Regions nothing may paint. Enforced later as a hard gate.

    Page 14 of the Sunset Station output lost its ITEM code cell, which makes
    that line unquotable. That should be structurally impossible rather than a
    judgment that happened to go the wrong way.
    """
    by_idx = pr.by_index()
    out: list[geom.Box] = []
    for k in structure.get("keeps", []) or []:
        ws = [by_idx[i] for i in k["words"] if i in by_idx]
        out += geom.boxes_for(ws)
    for r in structure.get("regions", []) or []:
        if r["role"] in keep_roles:
            ws = [by_idx[i] for i in r["words"] if i in by_idx]
            out += geom.boxes_for(ws)
    return out


# -------------------------------------------------------------- repetition

def repeated_marks(reads: dict, pages: list[int],
                   min_share: float = 0.6) -> dict[int, list[Candidate]]:
    """A phrase repeating in the same margin band across most sheets.

    POLICY.md had this and it did not survive into the rewrite. It is the only
    mechanism that catches a design firm called Absolute, Menu or Bocci: an
    ordinary English word, in the body vocabulary, that no dictionary and no
    shape rule will ever separate from specification. Repetition in a fixed
    margin position is the signal, and it needs no model call.

    Deliberately conservative: margin bands only (the outer eighteenth top and
    bottom, outer tenth left and right), at least four pages, and a phrase that
    is not purely numeric.
    """
    out: dict[int, list[Candidate]] = defaultdict(list)
    if len(pages) < 4:
        return out

    seen: dict[str, list[tuple[int, list]]] = defaultdict(list)
    for p in pages:
        pr = reads[p]
        W, H = pr.width, pr.height
        for row in geom.rows(pr.words):
            band = _margin_band(row, W, H)
            if not band:
                continue
            text = " ".join(w.text for w in row)
            key = f"{band}|{norm(text)}"
            if len(norm(text)) < 4 or norm(text).isdigit():
                continue
            seen[key].append((p, row))

    for key, hits in seen.items():
        on = {p for p, _ in hits}
        if len(on) / len(pages) < min_share or len(on) < 4:
            continue
        for p, row in hits:
            out[p].append(make(p, row, "repetition", "repeated_mark",
                               confidence=0.75,
                               context=" ".join(w.text for w in row)[:200],
                               reason=f"repeats in {key.split('|')[0]} on "
                                      f"{len(on)}/{len(pages)} pages"))
    return out


def _margin_band(row: list[Word], W: int, H: int) -> str | None:
    cy = sum((w.y0 + w.y1) / 2 for w in row) / len(row)
    cx = sum((w.x0 + w.x1) / 2 for w in row) / len(row)
    if cy < H / 18:
        return "top"
    if cy > H - H / 18:
        return "bottom"
    if cx < W / 10:
        return "left"
    if cx > W - W / 10:
        return "right"
    return None


# ------------------------------------------------------------------ helpers

def _words_spanning(row: list[Word], line: str, c0: int, c1: int) -> list[Word]:
    """Words overlapping the character range [c0, c1) of the joined line.

    Any word even partly inside the match is included whole: a box that clips a
    token leaves the rest of it readable, and half an address is not a
    redaction.
    """
    out, pos = [], 0
    for w in row:
        start, end = pos, pos + len(w.text)
        if start < c1 and end > c0:
            out.append(w)
        pos = end + 1                      # the single space used to join
    return out


def _clip_all(cands: list[Candidate],
              grid: "geom.CellGrid | None") -> list[Candidate]:
    """Clip every box to its own table cell. No box may cross a column rule."""
    if grid is None or not grid.has_columns:
        return cands
    for c in cands:
        clipped = [grid.clip(b) for b in c.boxes]
        c.boxes = [b for b in clipped if b[2] > b[0] and b[3] > b[1]]
    return [c for c in cands if c.boxes]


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
    """Collapse candidates sitting on top of each other, keeping the strongest.

    Rank puts evidence that KNOWS (register, page structure, patterns) above
    evidence that GUESSES (a label's value, a repeating mark), so when two
    detectors cover the same words the surviving record carries the better
    reason into the report.
    """
    rank = {"correction": 5, "region": 4, "register": 4, "pattern": 4,
            "image_logo": 3, "artwork_logo": 3, "unread": 3,
            "repetition": 2, "label_value": 1, "region_role": 0}
    out: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -rank.get(c.source, 0)):
        if any(o.page == c.page and geom.overlap_frac(c.box, o.box) > 0.7
               for o in out):
            continue
        out.append(c)
    return out
