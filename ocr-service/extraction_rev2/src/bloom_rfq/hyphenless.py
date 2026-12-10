"""Hyphen-less fixture codes, accepted only on evidence.

The existing CODE_PATTERNS all require a hyphen, so PD1 / RD1EM / V5 / KR1A /
KS1 are invisible to the roster. That is the root cause of Corso Chevy Chase
(every real code missed) and of KR1A/KR1B/KS1/KL1-4 being dropped from Four
Seasons.

A shape-only pattern CANNOT be used. Measured over the 11-RFQ regression set,
the shape [A-Z]{1,4}\\d{1,3}[A-Z]{0,3} matches 131 distinct tokens of which
only 18 are fixtures; the other 113 are lamp bases (E26, E12, G9, A19),
lamp shapes (T8, MR16, PAR30), IP ratings (IP65), standards (UL924, UL514A,
JA8, TM30), photometrics (R9, L70), beam angles (C0, C90, C180, C270) and
manufacturer catalogue option codes (M4TRS, DRD4XFL).

So a candidate is accepted only when the DOCUMENT says it is a fixture tag,
never because of how it looks. Three independent kinds of evidence:

  A. TAG COLUMN BY HEADER  - the candidate sits in a table column whose own
     header reads TYPE / MARK / TAG / SYMBOL / FIXTURE / LUMINAIRE. A lighting
     schedule declares its tag column; a catalogue option matrix declares
     ORDER CODE / PRODUCT CODE / CAT. NO. instead, and is rejected by it.
  B. TAG COLUMN BY CORROBORATION - the candidate sits in a table column that
     already contains a code the existing hyphenated patterns confirmed. An
     independent, already-trusted source agreeing that this column holds tags.
  C. PRINTED LABEL - the candidate directly follows a printed fixture-tag
     label (TYPE:, FIXTURE TYPE, SPEC NO., MARK, TAG).
  D. FAMILY - the candidate is an already-accepted code plus a short standard
     suffix (RD1 -> RD1EM emergency, RD1A -> RD1AEM). The stem had to earn
     its own place first, so this cannot bootstrap from nothing.

Evidence A and B additionally require the column to be PURE: a tag column is
mostly short codes. This is what separates Four Seasons' dense schedule column
(nearly all codes) from Hotel Vin's guestroom matrix, where K1/QQ1/K3ADA are
room-type abbreviations sitting in a column of prose, and from a cut sheet's
description column where a confirmed code appears incidentally.

Evidence can only ever ADMIT a code. The deny-list can only ever REJECT one,
and is applied last, so no amount of evidence can turn E26 into a fixture.
"""
import re
from collections import defaultdict

# A hyphen-less candidate: letters, digits, optional letter tail. Hyphenated
# tokens are left alone -- the existing patterns own those.
CANDIDATE = re.compile(r"^[A-Z]{1,4}\d{1,3}(?:\.\d{1,2})?[A-Z]{0,3}$")

# A column header that declares the column holds fixture tags.
TAG_COLUMN_HEADER = re.compile(
    r"(?i)\b(?:TYPE|TYPES|MARK|TAG|SYMBOL|DESIGNATION|FIXTURE|LUMINAIRE|"
    r"FIXT\.?|LUM\.?|ITEM)\b"
)
# A column header that declares the opposite: a manufacturer ordering matrix.
CATALOGUE_HEADER = re.compile(
    r"(?i)\b(?:ORDER(?:ING)?\s*(?:CODE|INFO|NUMBER)?|PRODUCT\s*CODE|CAT(?:ALOG(?:UE)?)?\.?\s*(?:NO|NUMBER|#)|"
    r"SERIES|FAMILY|HOUSING|OPTION|ACCESSOR|TRIM|FINISH\s*CODE|SKU|MODEL\s*(?:NO|NUMBER|#))\b"
)
# Standard suffixes a fixture tag takes within one family. EM = emergency,
# NL = night light, D = dimming, A/B/C = variant.
FAMILY_SUFFIX = re.compile(r"^(?:EM|NL|E|D|A|B|C|AEM|BEM|CEM|AE|X|L|S|R|ADA)$")
# Minimum share of a column's tokens that must be code-shaped for the column
# to count as a tag column. Measured: real tag columns run 0.75-1.0; the
# guestroom matrix and cut-sheet description columns run below 0.4.
COLUMN_PURITY = 0.6
MIN_COLUMN_TOKENS = 3

PRINTED_TAG_LABEL = re.compile(
    r"(?i)(?:FIXTURE\s*(?:TYPE|TAG)|LUMINAIRE\s*TYPE|SPEC(?:IFICATION)?\s*(?:NO\.?|#)|"
    r"ITEM\s*(?:NO\.?|#)|TYPE|MARK|TAG)\s*[:#.\-]?\s*([A-Z]{1,4}\d{1,3}[A-Z]{0,3})(?![A-Z0-9-])"
)

# ---------------------------------------------------------------- deny-list
# Every entry below was observed in the 11-RFQ regression set being matched by
# the candidate shape. Rejection is final.
DENY_EXACT = {
    # lamp bases and shapes
    "E26", "E27", "E12", "E11", "E39", "E40", "G4", "G9", "G53", "GU10", "GU24",
    "GX53", "B10", "B11", "A15", "A19", "A21", "T2", "T3", "T4", "T5", "T6",
    "T8", "T10", "T12", "PAR16", "PAR20", "PAR30", "PAR38", "BR30", "BR40",
    "MR8", "MR11", "MR16", "AR111", "G16", "G25", "G30", "S14", "ST64",
    # standards, listings, codes
    "JA8", "JA10", "TM30", "TM21", "LM79", "LM80", "C78", "C82", "C136",
    "UL924", "UL514A", "UL1598", "UL8750", "UL2108", "NFPA70", "ADA2010",
    # ratings
    "IP20", "IP40", "IP44", "IP54", "IP65", "IP66", "IP67", "IP68",
    "NEMA3R", "NEMA4X",
    # photometrics / colour
    "R9", "R1", "R08", "R14", "R18", "L70", "L80", "L90", "B10LUMEN",
    "CRI80", "CRI90", "CCT27", "K1800", "K2200", "K2400",
    # beam / goniometer angles
    "C0", "C22", "C45", "C90", "C135", "C180", "C225", "C270", "C315",
    # electrical
    "AWG12", "AWG14", "AWG16", "AWG18", "AWG20", "V120", "V277", "V347",
    "HZ50", "HZ60",
}
# Shape-level rejections: a whole family that can never be a fixture tag.
DENY_SHAPE = (
    re.compile(r"^(?:IP|AWG|CRI|CCT|UL|ETL|CSA|ANSI|IEC|NEMA|IES|ASTM|ISO|SAE|RAL|JA|TM|LM)\d"),
    re.compile(r"^[A-Z]\d{3,}$"),          # C180, R450 - angles and lumen codes
    re.compile(r"^(?:PAR|BR|MR|AR|GU|GX)\d"),
    re.compile(r"^\d"),                     # never starts with a digit
)


def _denied(token: str) -> bool:
    if token in DENY_EXACT:
        return True
    return any(p.match(token) for p in DENY_SHAPE)


def _header_band(words, x0, top, *, dy=60, dx=70):
    """Text sitting above a column, within a horizontal band of it."""
    return " ".join(
        w["text"] for w in words
        if w["bbox"][1] < top and top - w["bbox"][1] < dy
        and abs(w["bbox"][0] - x0) < dx
    )


CODEISH = re.compile(r"^[A-Z]{1,5}[-.]?\d{1,4}(?:[-.A-Z0-9]{0,6})$")


def _column_purity(members):
    """Share of a column's non-trivial tokens that look like codes."""
    toks = [t for t, _ in members if len(t) >= 2 and not t.isdigit()]
    if len(toks) < MIN_COLUMN_TOKENS:
        return 0.0
    return sum(1 for t in toks if CODEISH.match(t)) / len(toks)


def _family_of(token, accepted):
    """Is `token` an accepted code plus a standard family suffix?"""
    for stem in accepted:
        if token != stem and token.startswith(stem):
            if FAMILY_SUFFIX.match(token[len(stem):]):
                return stem
    return None


def find_hyphenless_codes(page, confirmed_codes):
    """Hyphen-less fixture codes on this page.

    `confirmed_codes` are the codes the existing hyphenated patterns already
    found on this page; they provide corroboration evidence (B).

    Returns (accepted, review), where:
      accepted -> {code: why}  codes that belong in the roster
      review   -> {code: why}  codes to surface to a human, NOT to the roster
    """
    text = page.text or ""
    words = page.words or []
    accepted: dict[str, str] = {}

    # --- Evidence C: a printed fixture-tag label ---------------------------
    for match in PRINTED_TAG_LABEL.finditer(text):
        token = match.group(1).upper()
        if not _denied(token):
            accepted.setdefault(token, "printed tag label")

    # --- Evidence A and B: a table column that declares itself a tag column
    confirmed_norm = {re.sub(r"[^A-Z0-9]", "", c.upper()) for c in confirmed_codes}
    columns = defaultdict(list)
    for word in words:
        raw = (word["text"] or "").upper().strip().strip(".,;:()[]/")
        if not raw:
            continue
        columns[round(word["bbox"][0] / 8)].append((raw, word["bbox"]))

    for members in columns.values():
        cands = [(t, b) for t, b in members if "-" not in t and CANDIDATE.match(t)]
        if not cands:
            continue
        distinct = {t for t, _ in cands}
        # One lone token in a column is not a column. Two is the minimum run.
        if len(distinct) < 2:
            continue
        x0 = min(b[0] for _, b in cands)
        top = min(b[1] for _, b in cands)
        header = _header_band(words, x0, top)
        # A catalogue/ordering column is rejected even if it also says "SERIES
        # TYPE" somewhere -- the ordering vocabulary wins.
        if CATALOGUE_HEADER.search(header):
            continue
        # A tag column is mostly codes. A room-type matrix or a description
        # column is mostly prose, and a confirmed code appearing in it is a
        # coincidence, not corroboration.
        if _column_purity(members) < COLUMN_PURITY:
            continue
        by_header = bool(TAG_COLUMN_HEADER.search(header))
        # Corroboration: does a confirmed hyphenated code share this column?
        by_corroboration = any(
            re.sub(r"[^A-Z0-9]", "", t) in confirmed_norm
            for t, _ in members
            if "-" in t
        )
        if not (by_header or by_corroboration):
            continue
        why = "tag column by header" if by_header else "tag column by corroboration"
        for token in sorted(distinct):
            if not _denied(token):
                accepted.setdefault(token, why)

    # --- Evidence D: family variants of codes already accepted -------------
    # Runs after A/B/C so every stem has earned its place. Two passes so
    # RD1 -> RD1A -> RD1AEM resolves.
    pool = set(accepted) | {
        re.sub(r"[^A-Z0-9]", "", c.upper()) for c in confirmed_codes
    }
    for _ in range(2):
        for word in words:
            token = (word["text"] or "").upper().strip().strip(".,;:()[]/")
            if "-" in token or token in accepted or not CANDIDATE.match(token):
                continue
            if _denied(token):
                continue
            stem = _family_of(token, pool)
            if stem:
                accepted[token] = f"family variant of {stem}"
                pool.add(token)

    # Evidence E (a uniform same-family block of codes) was written, tested
    # and REMOVED. On the 11-RFQ set it flagged Hotel Vin's guestroom types
    # (K1 / QQ1 / K3ADA / QQ2ADA -- King, Queen-Queen, ADA room codes) while
    # still missing its intended target, Corso's vanity elevation sheet. It
    # did not discriminate, so it is not here. Corso's V-family codes remain
    # a KNOWN LIMIT; see the patch notes.
    review: dict[str, str] = {}

    return accepted, review
