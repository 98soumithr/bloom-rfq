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

from . import geom, locate, units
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
    corroborated: bool = False    # a second, independent source covers this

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


# ------------------------------------------- specification, not a contact

# Unit words a specification line carries. Matched with one edit of slack,
# because OCR mangles them -- "hours" came back as "bours" on BL686 p5 -- and
# a fix that only knows the garbles already seen will miss the next one.
_SPEC_UNIT_WORDS = frozenset({
    "hour", "hours", "hrs", "hour(s)", "lumen", "lumens", "watt", "watts",
    "kelvin", "cri", "cct", "volt", "volts", "vac", "vdc", "amp", "amps",
    "lamping", "rated", "life", "nits", "candela", "diameter", "dia",
    "lumens/watt", "temperature", "wattage", "voltage",
})
_SPEC_UNIT_NUM = re.compile(
    r"\b\d[\d,.]*\s?(?:mm|cm|lm|lbs?|kg|w|va|v|k|ma|hz|hrs?|hours?|ohm|"
    r"cri|ra|nits|lux|fc|deg)\b", re.I)
# What a contact detail has and a measurement does not. Abbreviations are in
# here as well as long forms: everything this matches only ever makes the
# measurement test say NO, so a wide list errs towards redacting.
_CONTACT_AFFORDANCE = re.compile(
    r"@[A-Za-z]|(?:https?://|www\.)|\.[a-z]{2,4}\b"
    r"|\b(phone|tel|telephone|fax|mobile|cell|email|e-mail|contact|attn|"
    r"office|address|suite|street|avenue|road|drive|boulevard|lane|"
    r"parkway|highway|court|place|circle|terrace|st|ste|ave|rd|dr|ln|blvd|"
    r"pkwy|hwy|ct|pl|sq|cir|ter)\.?\b"
    r"|\b[A-Z]{2},?\s+\d{5}\b", re.I)


# --------------------------------------------------------------- patterns

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# A token that is PART of an email: letters on at least one side of the "@".
# A bare "@" is not: these RFQs use it as "at" ("Each floor @", "@ each entry").
EMAIL_PART = re.compile(r"[A-Za-z0-9._%+\-]{2,}@|@[A-Za-z0-9\-]{3,}")
EMAIL_TAIL = re.compile(r"^[A-Za-z0-9.\-]*\.(com|net|org|mx|ca|co|uk|au|io|us)\b/?$", re.I)
URL = re.compile(r"(https?://|www\.)[^\s]{4,}"
                 r"|[A-Za-z0-9\-]{3,}\.(com|net|org|mx|ca|co|uk|au|io)\b", re.I)
PHONE = re.compile(r"(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}")
PHONE_INTL = re.compile(r"\+\d[\d\s().\-]{7,}\d")
PHONE_LABEL = re.compile(r"^(p|t|f|tel|ph|phone|fax|mobile|cell|m|o|office|d|direct)[:.]?$",
                         re.I)
ZIP = re.compile(r"\b\d{5}(?:-\d{4})?\b|\b[A-Z]\d[A-Z][ ]?\d[A-Z]\d\b")
STATE = re.compile(r"[,.:]\ *[A-Z]{2}\b(\s+\d{5})?")

# A street address. Deliberately strict after Orleans: "Floor" and "Fl" were
# accepted as street suffixes, case-insensitively, so "49 per floors" and
# "26 per floor" in a QTY column scored as addresses and were blacked out.
# Now: the street word must start with a capital, no floor suffix, and the
# match needs corroboration -- a long-form suffix (Street, Avenue, Drive...),
# or a ZIP or ", ST" on the same line or the lines below it in the same cell.
STREET = re.compile(r"\b\d{1,6}[A-Za-z]?\s+(?:[NSEW]\.?\s+)?[A-Z][A-Za-z.\-]*(?:\s+[A-Z][A-Za-z.\-]*){0,3}"
                    r"\s+(?i:st|street|ave|avenue|rd|road|blvd|boulevard|dr|drive|ln|lane|"
                    r"way|pkwy|parkway|hwy|highway|ct|court|pl|place|sq|square|suite|ste)\b\.?")
STRONG_SUFFIX = re.compile(r"\b(street|avenue|boulevard|drive|road|lane|parkway|highway|court)\b", re.I)
CITY_LINE = re.compile(r"^[A-Z][A-Za-z .]+[,.:]\ *[A-Z]{2}\b"
                       r"|^[A-Z][A-Za-z ]+[,.:]\ *[A-Z][a-z]+$")
PRICE = re.compile(r"\$\s?[\d,]+(?:\.\d{2})?")
URLISH = re.compile(r"[@]|(https?://)|(www\.)|(\.[a-z]{2,4}\b)", re.I)

BARE_DOMAIN = re.compile(
    r"[A-Za-z0-9][\w.-]*\.(com|net|org|co|io|biz|info|us|ca|uk|eu|de|fr|au|nz|jp)\b", re.I)

_GENERIC_MATCH_WORDS = frozenset({
    "design", "designs", "studio", "studios", "lighting", "light",
    "hotel", "hotels", "resort", "resorts", "group", "associates",
    "partners", "project", "international", "global", "interiors",
    "interior", "architects", "architecture", "procurement",
    "purchasing", "collection", "company",
})

# Dates. Policy (21 Sep): remove dates completely -- the VALUE, never the label.
MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
         r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
DATE_WORDS = re.compile(rf"\b{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*(?:19|20)\d{{2}}\b", re.I)
DATE_NUM = re.compile(r"\b(?:0?[1-9]|1[0-2])[/.](?:0?[1-9]|[12]\d|3[01])[/.](?:19|20)?\d{2}\b"
                      r"|\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")
DATE_LABEL = re.compile(r"^(date|issue\s*date|issued|dated|revision|rev|revised)\b", re.I)

# Job numbers. Removed ONLY after a job label -- never guessed from a number's
# shape, because a lone "1707" looks exactly like a quantity.
JOB_LABEL = re.compile(r"(?:consultant\s+)?(?:job|proj(?:ect)?\.?)\s*(?:#|no\.?|number|num)\s*:?\s*$"
                       r"|^job\s*:?$", re.I)

LABELS = re.compile(
    r"^(vendor|manufacturer|mfr|mfg|source|supplier|contact|attn|attention|rep|"
    r"representative|email|e-mail|phone|tel|fax|website|web|address|designer|"
    r"client|owner|property|firm|consultant|agent)\s*[:#]?$", re.I)

LABEL_PAIRS = {
    ("project", "name"), ("specified", "vendor"), ("prepared", "by"),
    ("drawn", "by"), ("checked", "by"), ("purchasing", "agent"),
    ("point", "of"), ("design", "firm"), ("sold", "to"), ("ship", "to"),
    ("lighting", "designer"), ("interior", "designer"),
}


def is_label_token(t: str) -> bool:
    """A form label: a short word ending in ':' ("DATE:", "Attn:", "P:", "#:")."""
    t = t.strip()
    return t.endswith(":") and 1 <= len(t) <= 22 and not any(c.isdigit() for c in t[:-1])


def _item_code_like(t: str) -> bool:
    return bool(re.match(r"^[A-Z]{1,4}[-.]?\d{2,4}(\.\d{1,2})?[A-Z]{0,3}$"
                         r"|^[A-Z]{1,3}-[A-Z]{1,3}-\d{1,4}(\.\d{1,2})?[A-Z]{0,3}$", t.strip(), re.I))


def spec_measurement_line(text: str) -> bool:
    """Does this line read as a measurement rather than as contact details?

    11 Oct 2026 (BL686 p5): an OCR-garbled lamp-life rating -- "30,000 hours"
    read as "30000 30808 bours" -- matched the phone pattern AND the postal
    address pattern and was painted out of a spec page. A factory quotes from
    a lamp-life rating, so losing it is a real loss, not an annoyance.

    A predicate on the OUTPUT, after the precedent of text_quality(): rather
    than enumerate the ways OCR can wreck "30,000 hours", ask whether the line
    carries a unit and lacks any contact affordance at all. That holds for the
    next garble as well as this one.
    """
    t = text or ""
    if _CONTACT_AFFORDANCE.search(t):
        return False
    if _SPEC_UNIT_NUM.search(t):
        return True
    for tok in re.split(r"[^A-Za-z/()]+", t.lower()):
        if len(tok) < 3:
            continue
        if tok in _SPEC_UNIT_WORDS:
            return True
        if len(tok) >= 4 and any(_levenshtein_le1(tok, u)
                                 for u in _SPEC_UNIT_WORDS):
            return True
    return False


def phone_grouping_ok(span: list) -> bool:
    """Do these tokens group the way a telephone number is printed?

    11 Oct 2026 (BL686 p5): "30000" and "30808" concatenate to ten digits, so
    PHONE.fullmatch said yes and a lamp-life rating was painted as a phone
    number. A phone printed across tokens is printed in PHONE GROUPS --
    "(954) 735 8223", "978 610 6591" -- never in blocks of five digits or
    more. The grouping is the evidence; the digit count alone is not.
    """
    if len(span) < 2:
        return True
    for w in span:
        if any(len(g) > 4 for g in re.findall(r"\d+", w.text)):
            return False
    return True


def email_evidence(tok: str) -> bool:
    """Does this token really carry part of an email address?

    11 Oct 2026 (BL686 p12): "O108mm" (a diameter, written with a slashed O)
    came through OCR as "@108mm", EMAIL_PART matched an "@" plus three
    characters, and the dimension was painted as an email. An "@" followed by
    a digit is a dimension or a quantity ("@108mm", "@ 4 1/4", "2 @ 120V"); an
    email address has letters around its "@".
    """
    t = tok or ""
    if EMAIL.search(t):
        return True
    if not EMAIL_PART.search(t):
        return False
    for m in re.finditer(r"@", t):
        before, after = t[:m.start()], t[m.end():]
        if re.match(r"^[\d.,/\-]", after):
            continue
        if re.search(r"[A-Za-z]", before) or re.match(r"^[A-Za-z]", after):
            return True
    return False


def _same_cell_above(line: list, all_lines: list[list],
                     max_up: int = 2) -> list[list]:
    """The lines directly above `line`, left-aligned in the same column.

    The mirror of geom.same_cell_below. 11 Oct 2026 (Turnberry Isle North p1):
    the street line sits ABOVE its city/state/postcode line, and every address
    rule here could only look downwards.
    """
    x0 = min(w.x0 for w in line)
    y0 = min(w.y0 for w in line)
    mh = max(1.0, geom.median_height(line))
    above = [l for l in all_lines
             if max(w.y1 for w in l) < y0 + mh * 0.3
             and y0 - max(w.y1 for w in l) < mh * 5.5 * max_up
             and abs(min(w.x0 for w in l) - x0) < mh * 2.5]
    above.sort(key=lambda l: -max(w.y1 for w in l))
    return above[:max_up]


def _street_number_line(line: list, text: str) -> bool:
    """A short line opening with a street number: "2818 Centerport Circle"."""
    if not line or not 2 <= len(line) <= 8:
        return False
    if not re.fullmatch(r"\d{1,6}[A-Za-z]?", line[0].text.strip()):
        return False
    if any(is_label_token(w.text) for w in line):
        return False
    if spec_measurement_line(text) or PRICE.search(text) or "%" in text:
        return False
    rest = [w.text.strip() for w in line[1:]]
    named = sum(1 for t in rest if t[:1].isalpha() and t[:1].isupper())
    lower = sum(1 for t in rest if t.isalpha() and t.islower())
    return named >= 1 and lower < 2


def match_patterns(words: list[Word], page: int,
                   grid: "geom.CellGrid | None" = None) -> list[Candidate]:
    """Emails, URLs, phones, prices, addresses, dates and job numbers.

    Every rule runs on CELL LINES (see geom.lines), so nothing a rule matches
    can join text from two table columns.
    """
    out: list[Candidate] = []
    all_lines = geom.lines(words, grid)
    mh = geom.median_height(words)

    def mark(span, kind, line_text, conf=1.0, reason=""):
        if span:
            out.append(make(page, span, "pattern", kind, context=line_text[:200],
                            confidence=conf, reason=reason))

    for li, line in enumerate(all_lines):
        text = " ".join(w.text for w in line)

        # ---- emails, as ONE unit ------------------------------------------
        # Orleans shipped "tyson@" and "d.com" readable because an email was
        # painted in pieces. Every token carrying part of an email is taken,
        # plus any token glued to it with no space, plus a line-wrapped tail
        # on the next line of the same cell.
        for i, w in enumerate(line):
            # 11 Oct 2026 (BL686 p12): EMAIL_PART on its own matched "@108mm",
            # the OCR of a slashed-O diameter, and the span was marked as an
            # email whether or not it ever held one. A token needs letters
            # around its "@" before any of this runs.
            if email_evidence(w.text):
                span = [w]
                j = i + 1
                while j < len(line) and line[j].x0 - line[j - 1].x1 < mh * 0.35:
                    span.append(line[j]); j += 1
                k = i - 1
                while k >= 0 and line[k + 1].x0 - line[k].x1 < mh * 0.35 \
                        and not is_label_token(line[k].text):
                    span.insert(0, line[k]); k -= 1
                if not EMAIL.search("".join(x.text for x in span)):
                    for nxt in geom.same_cell_below(line, all_lines, 1):
                        t0 = nxt[0].text.strip() if nxt else ""
                        # ".com" wrapped whole, or a stub like "OM" left when a
                        # column breaks "SAMUELANDSONS.C" / "OM".
                        if t0 and (EMAIL_TAIL.match(t0) or re.fullmatch(r"[A-Za-z]{1,4}\.?", t0)):
                            mark([nxt[0]], "email", text, reason="line-wrapped tail of an email")
                mark(span, "email", text)

        for w in line:
            t = w.text.strip()
            if EMAIL.search(t) or EMAIL_PART.search(t):
                continue
            if URL.search(t) and len(t) > 6:
                mark([w], "url", text)
            elif BARE_DOMAIN.search(t) and len(t) > 4:
                mark([w], "url", text, reason="bare domain name")
            elif PHONE_INTL.fullmatch(t) or PHONE.fullmatch(t):
                # 11 Oct 2026 (BL686 p5): a run of digits on a line of
                # ratings is a measurement, not a number anyone can call.
                if spec_measurement_line(text) and not any(
                        PHONE_LABEL.match(x.text.strip()) for x in line):
                    continue
                mark([w], "phone", text)
            elif PRICE.fullmatch(t):
                mark([w], "price", text)

        # ---- phones split over tokens ---------------------------------------
        for i in range(len(line)):
            for j in (2, 3, 4):
                span = line[i:i + j]
                if len(span) < j:
                    continue
                joined = "".join(x.text for x in span)
                if PHONE.fullmatch(joined) or PHONE_INTL.fullmatch(joined):
                    # 11 Oct 2026 (BL686 p5): "30000" + "30808" concatenated
                    # to ten digits and an OCR-garbled lamp-life rating was
                    # painted as a phone number. A phone split over tokens is
                    # split into phone groups, never into five-digit blocks.
                    if not phone_grouping_ok(span):
                        continue
                    mark(span, "phone", text)
                    break
        for i, w in enumerate(line[:-1]):
            if not PHONE_LABEL.match(w.text.strip()):
                continue
            tail = [x for x in line[i + 1:i + 5] if sum(c.isdigit() for c in x.text) >= 3]
            if tail and sum(sum(c.isdigit() for c in x.text) for x in tail) >= 7:
                mark(tail, "phone", text, conf=0.9)

        # ---- dates: the value, never the label ------------------------------
        for rx in (DATE_WORDS, DATE_NUM):
            for m in rx.finditer(text):
                span = _words_spanning(line, text, m.start(), m.end())
                span = [x for x in span if not is_label_token(x.text)]
                mark(span, "date", text, reason="date (policy: dates removed)")

        # ---- job numbers: label-anchored only --------------------------------
        for i in range(len(line)):
            head = " ".join(x.text for x in line[:i + 1])
            if not JOB_LABEL.search(head):
                continue
            val = []
            for x in line[i + 1:i + 3]:
                t = x.text.strip().strip(",;")
                if is_label_token(t) or not any(c.isdigit() for c in t) or len(t) > 16:
                    break
                if _item_code_like(t):
                    break
                val.append(x)
            if val:
                mark(val, "job_number", text, reason=f"value of job label '{head[-24:]}'")
                break
            # "Job" alone matched but its value began with "#:" -- keep going
            # so the longer label "Job #:" gets its turn.

    # ---- addresses, corroborated ------------------------------------------
    for li, line in enumerate(all_lines):
        text = " ".join(w.text for w in line)
        m = STREET.search(text)
        if not m:
            continue
        below = geom.same_cell_below(line, all_lines, 2)
        below_txt = [" ".join(w.text for w in l) for l in below]
        corroborated = (STRONG_SUFFIX.search(m.group(0)) or ZIP.search(text)
                        or STATE.search(text)
                        or any(ZIP.search(t) or STATE.search(t) or CITY_LINE.search(t.strip())
                               for t in below_txt))
        if not corroborated:
            continue
        # From the street number to the end of the CELL line: the suite or unit
        # after the street name ("SUITE B690") is part of the address. Safe now
        # that a line cannot run into the next column.
        # Continue past the regex match only through unit designators and their
        # numbers ("SUITE B690", "#A", "Unit 4"). On a table drawn with
        # whitespace instead of rules, "to the end of the line" ran into the
        # next column's phone number; a spec column would fare worse.
        span = _words_spanning(line, text, m.start(), m.end())
        rest = line[line.index(span[-1]) + 1:] if span else []
        for w in rest:
            if re.match(r"^(,|suite|ste\.?|unit|apt\.?|bldg\.?|room|rm\.?|#\w*|[A-Z]?\d{1,5}[A-Z]?,?)$",
                        w.text.strip(), re.I):
                span.append(w)
            else:
                break
        span = [w for w in span if not is_label_token(w.text)]
        mark(span, "postal_address", text)
        # Then every address-shaped line beneath it in the same cell: city,
        # state, ZIP, country. The old loop stopped at the first one, so
        # "LOS ANGELES, CA" went and "USA, 90069" shipped.
        for l, t in zip(below, below_txt):
            if ZIP.search(t) or STATE.search(t) or CITY_LINE.search(t.strip()) \
                    or re.match(r"^(usa|u\.s\.a\.|united states|canada|mexico)\b", t.strip(), re.I):
                mark([w for w in l if not is_label_token(w.text)], "postal_address", t)
            else:
                break

    # ---- the address block, corroborated by the line BELOW it -------------
    # 11 Oct 2026 (Turnberry Isle North p1): "2818 Centerport Circle" over
    # "Pompano Beach, FL 33064" shipped with the city and the state painted
    # and the street line and the ZIP still readable. STREET above wants a
    # suffix from a list and "Circle" is not on it -- and the next sheet will
    # print Terrace, Crescent or Loop. So this rule asks for no suffix at
    # all: a short line that opens with a street number and sits directly
    # above a city/state or postcode line in the same cell IS the street
    # line, whatever its suffix; and the postcode on that city line is part
    # of the address, not a number left behind.
    for li, line in enumerate(all_lines):
        text = " ".join(w.text for w in line)
        if spec_measurement_line(text):
            continue
        city_here = bool(CITY_LINE.search(text.strip()) or STATE.search(text))
        zip_here = bool(ZIP.search(text))
        if city_here and zip_here:
            mark([w for w in line if not is_label_token(w.text)],
                 "postal_address", text,
                 reason="postcode on a city and state line")
        if not (city_here or zip_here):
            continue
        for up in _same_cell_above(line, all_lines, 2):
            up_txt = " ".join(w.text for w in up)
            if not _street_number_line(up, up_txt):
                break
            mark([w for w in up if not is_label_token(w.text)],
                 "postal_address", up_txt,
                 reason="street line above a city, state or postcode line")
            break
    return _clip_all(_dedupe(out), grid)


# Words inside a party's own name that are places: "INDIANAPOLIS" inside
# "Westin Indianapolis Airport". Generic words never qualify.
_PLACE_STOP = {"hotel", "hotels", "resort", "inn", "airport", "casino", "spa",
               "group", "design", "studio", "the", "and", "lighting", "club",
               "tower", "plaza", "center", "centre", "house", "suites"}


def match_contact_blocks(words: list[Word], page: int,
                         grid: "geom.CellGrid | None" = None) -> list[Candidate]:
    """An identity label owns the lines beneath it, in its own column.

    Every miss of the last week was a FORMAT: a ZIP printed "75238-", a city
    line with no comma, a label glued to its value. Matching shapes means the
    next punctuation habit breaks it. A block does not have that problem: on
    these sheets the contact details sit under a label and run until the block
    ends, whatever punctuation they use.

    The hard part is the COLUMN. These pages set a manufacturer on the left
    and a vendor on the right, and a rule that takes "the rest of the row"
    swallows the neighbour -- and on a specification sheet it swallows the
    item name and the lamp wattage with it. So the block is bounded on the
    right by the next label on its own row, and continuation lines are only
    taken where they sit inside that column.
    """
    from .inventory import IDENTITY_LABEL, is_label
    out: list[Candidate] = []
    rows = geom.rows(words)
    for ri, row in enumerate(rows):
        if len(row) < 2:
            continue
        # the label may be one to three words: "Mfr:", "Contact Person:"
        label, span = "", 0
        for L in (3, 2, 1):
            if L > len(row):
                continue
            phrase = " ".join(w.text for w in row[:L]).strip()
            if is_label(phrase) and IDENTITY_LABEL.match(phrase.rstrip(":#").strip()):
                label, span = phrase, L
                break
        if not label:
            continue
        mh = max(1.0, geom.median_height(row))
        rest = row[span:]
        if not rest:
            continue
        # the block stops where the next label on this row begins
        right = None
        for k, w in enumerate(rest):
            if k and is_label(w.text.strip()):
                right = w.x0 - mh * 0.5
                rest = rest[:k]
                break
        if not rest:
            continue
        left = rest[0].x0 - mh
        right = right if right is not None else max(w.x1 for w in rest) + mh * 14
        take = list(rest)
        prev_bottom = max(w.y1 for w in row[:span])
        for nxt in rows[ri + 1:ri + 7]:
            inside = [w for w in nxt if w.x0 >= left and w.x1 <= right]
            if not inside:
                break
            if nxt[0].y0 - prev_bottom > mh * 1.9:
                break                          # a blank row ends the block
            # ANY label on the next row ends the block, not just another
            # contact's. A continuation line is an indented value and never
            # begins with a label; a row that starts "STYLE NAME:" or
            # "FINISH:" is the specification table beginning, and following a
            # "MANUFACTURER: TO BE BID" line into it would black out the
            # chandelier's own description.
            if is_label(nxt[0].text.strip()) or is_label(inside[0].text.strip()):
                break
            for L in (3, 2):
                if len(nxt) >= L and is_label(" ".join(w.text for w in nxt[:L])):
                    break
            else:
                take += inside
                prev_bottom = max(w.y1 for w in inside)
                continue
            break
        for run_ in geom.runs(take):
            out.append(make(page, run_, "label_value", "contact_block",
                            context=" ".join(w.text for w in take)[:200],
                            reason=f"inside the block belonging to "
                                   f"'{label.rstrip(':#')[:24]}'"))
    return _clip_all(_dedupe(out), grid)


def match_place_words(words: list[Word], register: dict, page: int,
                      located_ids: set, grid: "geom.CellGrid | None" = None,
                      index: "locate.Index | None" = None,
                      taken: set | None = None) -> list[Candidate]:
    """The city inside a client's name, wherever it appears on that page.

    A title block prints "WESTIN INDIANAPOLIS AIRPORT" and, on the line below,
    "INDIANAPOLIS, INDIANA". The hotel name goes; the city line survives,
    because the city rule wants a comma and a state and OCR on a drawing
    title block rarely gives it both. But the city is a word inside the
    client's own name, which policy removes -- so once that party is located
    on the page, its place words go there too, comma or no comma.

    Guarded: the entity must already be located on this page by a full match,
    the word must be six characters or more, and words like "Hotel" or
    "Airport" never qualify. A following state name is taken with it.
    """
    from . import units as _units
    idx = index or locate.Index(words, grid)
    taken = taken or set()
    out: list[Candidate] = []
    by_row = {}
    for row in geom.rows(words):
        for w in row:
            by_row[w.idx] = row
    for e in register.get("entities", []) or []:
        if e.get("id") not in located_ids:
            continue
        if e.get("type") not in ("client_hotel_owner", "project", "owner"):
            continue
        for tok in str(e.get("canonical", "")).split():
            t = tok.strip(".,&|-()")
            if len(t) < 6 or t.lower() in _PLACE_STOP:
                continue
            for h in idx.find(t, allow_single=True):
                ws = list(h.words)
                if any(w.idx in taken for w in ws):
                    continue                  # already inside a full-name hit
                row = by_row.get(ws[-1].idx, [])
                # A place word alone only counts where a place line would be:
                # a short caption or title-block row, or a row that also names
                # a state. Otherwise "Corner" from "Post Oak Corner Store"
                # starts painting the word corner wherever it appears.
                state_here = any(_units.STATE_NAME.match(w.text.strip())
                                 or (_units.STATE.match(w.text.strip())
                                     and w.text.strip().rstrip(",.").isupper())
                                 for w in row)
                if not state_here and len(row) > 6:
                    continue
                pos = [k for k, w in enumerate(row) if w.idx == ws[-1].idx]
                if pos:                       # take a trailing state name too
                    nxt = row[pos[0] + 1:pos[0] + 2]
                    if nxt and (_units.STATE_NAME.match(nxt[0].text.strip())
                                or _units.STATE.match(nxt[0].text.strip())):
                        ws.append(nxt[0])
                for run_ in geom.runs(ws):
                    out.append(make(page, run_, "register", e["type"],
                                    entity_id=e.get("id", ""), confidence=0.85,
                                    context=h.text,
                                    reason=f"place word inside "
                                           f"'{e['canonical'][:34]}', which is "
                                           f"removed on this page"))
    return _clip_all(_dedupe(out), grid)


def match_units(words: list[Word], page: int,
                grid: "geom.CellGrid | None" = None) -> list[Candidate]:
    """Dates and addresses as WHOLE units, whatever format they are written in.

    The shape rules they sit beside accept two date formats and need a street
    suffix from a list, so "Aug-12-26", "June 2026" and "5 Union Square West,
    8th Floor, New York NY 10003" all shipped readable while an "08/03/2026"
    two pages away was removed. These run alongside those rules, never
    instead of them, and the label always stays: only the value goes.
    """
    out: list[Candidate] = []
    lines = geom.lines(words, grid)
    # Include vertical text_rot columns so that rotated locality text like
    # "NAPA VALLEY, CA" running up a page edge can be matched as a unit.
    lines_with_vert = lines + geom.vertical_lines(words)
    for line_ in lines_with_vert:
        for run_ in units.find_dates(line_):
            if all(is_label_token(w.text) for w in run_):
                continue
            out.append(make(page, run_, "pattern", "date",
                            context=" ".join(w.text for w in line_)[:200],
                            reason="date (policy: dates removed, label kept)"))
    for run_ in units.find_localities(lines_with_vert):
        # 11 Oct 2026 (BL686 p5): a five-digit rating is also a ZIP shape, so
        # a line of lamp data could close an address unit. A line that carries
        # a unit and no contact affordance at all is specification.
        if spec_measurement_line(" ".join(w.text for w in run_)):
            continue
        for part in geom.runs(run_):
            out.append(make(page, part, "pattern", "locality",
                            context=" ".join(w.text for w in run_)[:200],
                            reason="city and state line"))
    for run_ in units.find_addresses(lines_with_vert):
        # 11 Oct 2026 (BL686 p5): "30000 bours" -- OCR's version of "30,000
        # hours" -- closed an address unit, because a five-digit number is
        # also a ZIP shape. A rating is specification; the factory quotes it.
        if spec_measurement_line(" ".join(w.text for w in run_)):
            continue
        for part in geom.runs(run_):
            out.append(make(page, part, "pattern", "postal_address",
                            context=" ".join(w.text for w in run_)[:200],
                            reason="postal address, whole unit "
                                   "(street number through postcode)"))
    return _clip_all(_dedupe(out), grid)


def match_register_located(words: list[Word], register: dict, page: int,
                           grid: "geom.CellGrid | None" = None,
                           index: "locate.Index | None" = None,
                           heads_for: set[str] | None = None) -> list[Candidate]:
    """Register matching through the locator.

    The line matcher below is kept -- it is exact, cheap and proven -- but it
    can only see a variant that sits as a run of words on one cell line. On
    Westin that was true on 6 pages of 9 and false on the other 3, which is
    the whole leak. This pass finds the same names when they are centred over
    two lines, scrambled by OCR, letter-spaced, rotated or longer than the old
    seven-word window.

    `heads_for` holds entity ids whose distinctive head word ("WESTIN") may be
    matched ALONE on this page, because the entity was already located
    elsewhere in the document. Without that corroboration a head is never
    searched: "Parts" and "Airport" are ordinary specification words.
    """
    idx = index or locate.Index(words, grid)
    out: list[Candidate] = []
    for e in register.get("entities", []):
        seen: set[int] = set()
        for v in sorted(set(e.get("variants", [])), key=len, reverse=True):
            if len(locate.fold(v)) < 4:
                continue
            for h in idx.find(v):
                ws = [w for w in h.words if w.idx not in seen]
                if not ws:
                    continue
                seen |= {w.idx for w in ws}
                for run_ in geom.runs(ws):
                    out.append(make(page, run_, "register", e["type"],
                                    entity_id=e.get("id", ""),
                                    confidence=round(h.score, 2),
                                    context=h.text,
                                    reason=f"register variant '{v}' "
                                           f"({h.how} match)"))
        if heads_for and e.get("id") in heads_for:
            for head in e.get("heads", []) or []:
                # Six characters and the start of its block. Five-letter heads
                # ("Parts", "Flick", "Stone") are too close to ordinary words:
                # a full-variant match finds those entities anyway.
                if len(locate.fold(head)) < 6:
                    continue
                for h in idx.find(head, allow_single=True, first_in_block=True):
                    ws = [w for w in h.words if w.idx not in seen]
                    if not ws:
                        continue
                    seen |= {w.idx for w in ws}
                    for run_ in geom.runs(ws):
                        out.append(make(page, run_, "register", e["type"],
                                        entity_id=e.get("id", ""),
                                        confidence=0.7,
                                        context=h.text,
                                        reason=f"'{head}' alone, corroborated "
                                               f"by {e['canonical']} elsewhere "
                                               f"in this package"))
    return _clip_all(_dedupe(out), grid)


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
    all_lines = geom.lines(words, grid)
    # text_rot words each land in their own single-word horizontal row, so
    # row-based matching can never see multi-word variants like "PARTS AND
    # LABOR". vertical_lines groups them into columns preserving reading order.
    all_lines.extend(geom.vertical_lines(words))
    for row in all_lines:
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
                if j - i > 1:
                    # text_rot words are vertically stacked, not horizontally
                    # adjacent. Use vertical adjacency for rotated spans.
                    all_rot = all(getattr(s, 'source', '') == 'text_rot'
                                 for s in span)
                    adj_fn = geom.v_adjacent if all_rot else (
                        lambda a, b: geom.adjacent(a, b, mh))
                    if not all(adj_fn(span[k], span[k + 1])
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
                                if _levenshtein_le1(cand_norm, key):
                                    span_words = {w.text.strip().lower() for w in cand_span}
                                    if not (span_words and span_words <= _GENERIC_MATCH_WORDS):
                                        ok = True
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
    all_rows = geom.lines(words, grid)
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
            # A label is a label because of WHERE it sits, not only what it
            # says. In "...obtained by the purchasing agent from the fabricator
            # or supplier." the word "supplier" is part of a sentence, and
            # treating it as a label blacked out the rest of the line. A real
            # label carries a colon, or begins its line or cell.
            if not (w.text.rstrip().endswith((":", "#")) or i == 0):
                i += 1
                continue
            # 7 Oct 2026 (Houston p33): a line-initial label word with no colon, followed by a lowercase word, is
            # prose wrapped onto a new line ("Designer via physical sample prior to purchase.", "Manufacturer to
            # ensure that ..."), not a form label.
            nxt_i = i + span_len
            if (not row[nxt_i - 1].text.rstrip().endswith((":", "#")) and nxt_i < len(row)
                    and row[nxt_i].text[:1].islower()):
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
                    # 7 Oct 2026 (Houston p33): "Source:" read with its value on the row below by OCR, and the
                    # search went on into the instructions paragraph -- "and PFAS-free. Stain treatment" sat under
                    # the label and was blacked out. A line that starts well left of the label AND runs on under it
                    # is the page's body text, not a value stacked in the label's column; the label's block ends
                    # there. A line that ends before the label is another column's text on that row: passed over.
                    if below and below[0].x0 < w.x0 - mh * 2:
                        if below[-1].x1 > w.x0:
                            break
                        continue
                    picked = [b for b in below
                              if (col is None or (col[0] <= b.x0 and b.x1 <= col[1]))
                              and abs(b.x0 - w.x0) < mh * 8]
                    picked = [b for b in picked
                              if not LABELS.match(b.text.rstrip(":#") + ":")]
                    if picked:
                        value.extend(picked[:8])
                        if len(value) >= 8:
                            break

            # A value never includes a nested label. "Consultant Job #: 1707"
            # used to yield "Job #: 1707" as the value -- the label painted
            # with its number. Everything up to the last label token goes.
            cut = max((k for k, v in enumerate(value) if is_label_token(v.text)), default=-1)
            value = [v for v in value[cut + 1:] if not is_label_token(v.text)]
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
    rank = {"correction": 5, "region": 4, "register": 4, "pattern": 4, "propagation": 4,
            "image_logo": 3, "artwork_logo": 3, "unread": 3,
            "repetition": 2, "label_value": 1, "region_role": 0}
    # Compare what each candidate actually PAINTS, not its outer hull. The old
    # test dropped a candidate whenever its hull sat 70% inside a stronger
    # one's hull -- even when the two covered different words. A region span
    # stretching across a title block would swallow the register match for
    # "ORLEANS" inside it and discard it, so the hotel name survived on some
    # pages and not others. A candidate is now dropped only if every box it
    # would paint is already painted.
    out: list[Candidate] = []
    painted: dict[int, list] = {}
    for c in sorted(cands, key=lambda c: -rank.get(c.source, 0)):
        have = painted.setdefault(c.page, [])
        if c.boxes and all(any(geom.overlap_frac(b, o) > 0.9 for o in have)
                           for b in c.boxes):
            continue
        out.append(c)
        have.extend(c.boxes)
    return out
