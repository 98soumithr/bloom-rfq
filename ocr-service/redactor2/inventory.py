"""
L4a INVENTORY -- what the factory quotes from, worked out by rule.

Protection used to exist only where the page-structure call happened to list a
keep span. One model call decided BOTH what to remove and what to protect, so
when it was wrong you got a miss and a missing shield in the same stroke. On
the WAC cut sheet nothing listed the product title or the electrical line, so a
logo box grew over "Dimmable Remote Power Supply" and "60W/96W,
120-277VAC/24VDC" and the factory copy could not be quoted from.

This module answers the same question deterministically, from the page itself:

  item codes            the fixture's own identifier. Never removable.
  spec label values     the value beside or beneath a specification label
                        (FINISH:, LAMP TYPE:, VOLTAGE:, DIMENSIONS:)
  electrical tokens     60W, 120-277VAC, 24VDC, 3000K, 650 lumens, E12, GU10
  dimensions            8.66", 19-1/2" OAH, 120mm, 5'-0"
  quantities            the value of QTY / ITEM QTY
  placeholders          TO BE BID, BY OTHERS, TBD, N/A, CUSTOM
  form labels           the label itself always stays; only its value can go

Every one of these is a token pattern or a label relationship that every
lighting specification uses, not a layout. Nothing here is company-specific,
and nothing here depends on a model.

THE ASYMMETRY, from POLICY.md: protection must not become the hiding place. A
value the document ITSELF labels as an identity -- "MANUFACTURER: BOII
Lighting", "PROJECT NAME: The Elene" -- is not protected, however spec-like it
looks. A GUESS at an identity never overrides protection; a label does.
"""
from __future__ import annotations

import re

# Labels whose value is specification.
SPEC_LABEL = re.compile(
    r"^(finish|finishes|material|materials|shade|diffuser|lamp|lamping|lamp\s*type|"
    r"lamp\s*quantity|lamp\s*wattage|wattage|voltage|volts|switch|switching|dimmer|"
    r"dimming|colou?r\s*temp\w*|cct|lumens?|output|ul\s*listing|listing|certification|"
    r"dimensions?|size|width|depth|height|diameter|weight|overall|oah|oaw|oad|"
    r"canopy|cord\s*length|mounting|mounting\s*instructions?|installation|"
    r"quantity|qty|item\s*qty|areas?|location|style\s*name|"
    r"product\s*name|model\s*(number|#)?|catalog(ue)?\s*(number|#)?|sku|"
    r"shade/?diffuser\s*\w*|item\s*name|colou?r/?finish|type|install)\s*[:#]?$",
    re.I)
# "Description", "Notes" and "Special Instructions" are deliberately NOT here.
# Their values are free prose, and on these sheets that prose names the design
# firm ("Refer to Rockwell Group FF&E and Architectural Preamble"). Protecting
# it would shield the very identity the job exists to remove.

# Labels whose value is an IDENTITY. These override protection.
IDENTITY_LABEL = re.compile(
    r"^(manufacturer|mfr|mfg|vendor|specified\s*vendor|supplier|source|contact|"
    r"contact\s*person|attn|attention|rep|representative|agent|purchasing\s*agent|"
    r"designer|design\s*firm|interior\s*designer|lighting\s*designer|consultant|"
    r"client|owner|property|project|project\s*name|job|job\s*name|hotel|"
    r"prepared\s*by|drawn\s*by|checked\s*by|sold\s*to|ship\s*to|bill\s*to)\s*[:#]?$",
    re.I)

# Electrical and photometric values: the factory prices from these.
ELECTRICAL = re.compile(
    r"^\(?\d[\d.,/\-–]*\s*(w|kw|watts?|v|kv|vac|vdc|volts?|k|lm|lumens?|ma|amps?|a|hz|"
    r"cri|ra)\)?$|^\d[\d.,/\-–]*\s*(v|w)\s*[-–/]\s*\d[\d.,/\-–]*\s*(vac|vdc|v|w)$",
    re.I)
LAMP_BASE = re.compile(r"^(e\d{2}|gu\d{1,2}|g\d{1,2}|mr\d{2}|par\d{2}|t\d{1,2}|"
                       r"bi-?pin|candelabra|medium|mogul)$", re.I)
DIMENSION = re.compile(
    r"^\(?\d+[\d./\-–]*\s*(\"|''|”|in\.?|inch(es)?|mm|cm|m|ft|'|’)\s*"
    r"(oa[hwdl]?|dia\.?|d|w|h|l)?\)?[,.]?$|^\d+\s*[-–]\s*\d+/\d+\s*(\"|”|'|’)?$", re.I)
PLACEHOLDER = re.compile(
    r"^(tbd|t\.b\.d\.?|tba|n/?a|to\s*be\s*bid|by\s*others|per\s*bid|or\s*per\s*bid|"
    r"custom|custom\s*-?\s*n/?a|will\s*advise|mfg\.?\s*to\s*advise|refer\s*to\s*"
    r"attached\s*dwgs?|see\s*spec|as\s*noted|match\s*sample)$", re.I)
ITEM_CODE = re.compile(
    r"^[A-Z]{1,4}[-.]?\d{2,4}(\.\d{1,2})?[A-Z]{0,3}$"
    r"|^[A-Z]{1,3}-[A-Z]{1,3}-\d{1,4}(\.\d{1,2})?[A-Z]{0,3}$"
    r"|^\d{1,2}-[A-Z]{2,3}-\d{2,3}[A-Z]?$", re.I)

HARD = "hard"
_PRICE = re.compile(r"[$€£]\s?\d[\d,]*(?:\.\d{2})?")
# 10 Oct 2026 (Cleveland Clinic): address words and URLs are contact info, never spec values.
# A LAMP label on the same OCR row as "9801 CARNEGIE AVE., CLEVELAND, OHIO, USA, 44106" should
# NOT protect the address — it is an identity that must be redacted.
_ADDRESS_WORD = re.compile(
    r"(?:AVE|AVENUE|BLVD|BOULEVARD|ST|STREET|ROAD|RD|DR|DRIVE|LANE|LN|CT|COURT|WAY|PL|PLACE|"
    r"SUITE|STE|FLOOR|FL|HWY|HIGHWAY|PKWY|PARKWAY|CIR|CIRCLE)\.?$", re.I)
_ZIP_CODE = re.compile(r"^\d{5}(-\d{4})?$")
_URL_WORD = re.compile(r"(?:www\.|\.com|\.net|\.org|\.co\.|https?://|@\w+\.)", re.I)
# US states and common geographic words that appear in addresses, not in specs
_GEO_WORD = re.compile(
    r"^(ALABAMA|ALASKA|ARIZONA|ARKANSAS|CALIFORNIA|COLORADO|CONNECTICUT|DELAWARE|FLORIDA|"
    r"GEORGIA|HAWAII|IDAHO|ILLINOIS|INDIANA|IOWA|KANSAS|KENTUCKY|LOUISIANA|MAINE|MARYLAND|"
    r"MASSACHUSETTS|MICHIGAN|MINNESOTA|MISSISSIPPI|MISSOURI|MONTANA|NEBRASKA|NEVADA|"
    r"NEW\s*HAMPSHIRE|NEW\s*JERSEY|NEW\s*MEXICO|NEW\s*YORK|NORTH\s*CAROLINA|NORTH\s*DAKOTA|"
    r"OHIO|OKLAHOMA|OREGON|PENNSYLVANIA|RHODE\s*ISLAND|SOUTH\s*CAROLINA|SOUTH\s*DAKOTA|"
    r"TENNESSEE|TEXAS|UTAH|VERMONT|VIRGINIA|WASHINGTON|WEST\s*VIRGINIA|WISCONSIN|WYOMING|"
    r"USA|U\.S\.A\.?|CLEVELAND|CHICAGO|HOUSTON|MIAMI|DALLAS|SEATTLE|BOSTON|ATLANTA|DENVER|"
    r"PORTLAND|PHOENIX|AUSTIN|NASHVILLE|CHARLOTTE|DETROIT|MINNEAPOLIS|TAMPA|ORLANDO|"
    r"SAN\s*FRANCISCO|SAN\s*DIEGO|LOS\s*ANGELES|LAS\s*VEGAS|NEW\s*ORLEANS|FORT\s*WORTH|"
    r"SAINT\s*LOUIS|SALT\s*LAKE|KANSAS\s*CITY|OKLAHOMA\s*CITY|JACKSONVILLE|INDIANAPOLIS|"
    r"COLUMBUS|MILWAUKEE|SACRAMENTO|PITTSBURGH|RALEIGH|MEMPHIS|RICHMOND|BALTIMORE|"
    r"SAN\s*ANTONIO|SAN\s*JOSE|PHILADELPHIA|CINCINNATI|LOUISVILLE|BIRMINGHAM|BUFFALO|"
    r"VIRGINIA\s*BEACH|RENO|TULSA|TUCSON|FRESNO|MESA|OMAHA|OAKLAND|HONOLULU|ANCHORAGE)\.?,?$",
    re.I)
SOFT = "soft"

# Common English prose-continuation words. When a bare single-word label
# (no colon, span==1) is followed immediately by one of these, the word is
# being used in a sentence ("FINISH SAMPLES TO MARKZEFF") not as a column
# header ("FINISH: Antique Brass").  Skip the label match.
_PROSE_NEXT = frozenset(
    "a an the to of for from in at by with on is are was were be been "
    "and or but not nor so yet if as that this these those which who whom "
    "all any no per via its may can will shall should would must each "
    "samples sample submittal submittals approval schedule reference refer "
    "prior before after above below".split()
)


def is_label(t: str) -> bool:
    t = t.strip()
    if t.endswith(":") and 1 <= len(t) <= 28 and not any(c.isdigit() for c in t[:-1]):
        return True
    # Plenty of sheets drop the colon: the same page writes "Model #" and
    # "Switch Type:" but "Lamp Wattage" and "Lamp Quantity" bare. A word that
    # IS a known specification or identity label counts either way.
    core = t.rstrip(":#").strip()
    return bool(core) and len(core) <= 28 and bool(
        SPEC_LABEL.match(core) or IDENTITY_LABEL.match(core))


def _label_text(words, i, back=4) -> str:
    """The label run ending at word i-1, if there is one."""
    out = []
    j = i - 1
    while j >= 0 and len(out) < back:
        t = words[j].text.strip()
        out.insert(0, t)
        if t.endswith(":") or SPEC_LABEL.match(" ".join(out).rstrip(":#")) \
                or IDENTITY_LABEL.match(" ".join(out).rstrip(":#")):
            break
        j -= 1
    else:
        return ""
    return " ".join(out).strip()


def _after_identity_label(row: list, w) -> bool:
    """Is `w` the value of an identity label printed just before it ("Prepared By: SH", "DRAWN BY: PB")?

    5 Oct 2026 (Houston): two-letter initials are exactly the short tokens the "part of a protected value" fill
    shields, so the preparer's and draughtsman's initials were protected as specification and stayed readable
    on the factory copy while the register had named them as people.
    """
    try:
        j = next(k for k, v in enumerate(row) if v is w)
    except StopIteration:
        return False
    for n in (1, 2, 3):
        if j - n < 0:
            break
        phrase = " ".join(v.text.strip() for v in row[j - n:j]).rstrip(":#").strip()
        if phrase and IDENTITY_LABEL.match(phrase):
            return True
    return False


def _identity_forms(identities) -> set:
    """Register identities as one lowercase run of letters and digits each.

    "Mark Zeff", "MarkZeff" and "MARKZEFF" all collapse to the same form, so
    a page may print the firm's name any way it likes. Only the WHOLE name is
    matched: a token of a multi-word identity ("Lighting" out of "Better
    Designed Lighting") is an ordinary specification word and must stay
    protectable.
    """
    import re as _re

    out = set()
    for n in (identities or []):
        s = _re.sub(r"[^a-z0-9]+", "", str(n).lower())
        if len(s) >= 5:
            out.add(s)
    return out


def build(pr, grid=None, spec_refs: list | None = None, index=None,
          identities: list | None = None) -> dict:
    """Protected words on one page: {word index: (strength, why)}.

    Runs before anything is painted. Cheap: one pass over the page's words
    plus one pass over its cell lines.
    """
    from . import geom
    out: dict[int, tuple[str, str]] = {}
    _ident = _identity_forms(identities)

    def mark(w, strength, why):
        # 4 Oct 2026 (MonteCedro): a price is never specification. On a quote page the OCR line
        # "GLASS DISC DIFFUSERS. EACH DIFFUSER | 4 | $2,280.00 | $9,120.00" made the prices "values" of the
        # label DIFFUSER, and the protection gate kept them on the factory copy.
        if strength == HARD and "label" in why and _PRICE.fullmatch(w.text.strip()):
            return
        # 10 Oct 2026 (Cleveland Clinic): address words, zip codes, URLs, and geographic names
        # are NEVER specification values. A LAMP label on the same OCR row as an address must not
        # protect the address — it is contact/location info that must be redacted.
        if strength == HARD and "label" in why:
            txt = w.text.strip().rstrip(".,;:")
            if _ADDRESS_WORD.search(txt) or _ZIP_CODE.match(txt) or _URL_WORD.search(txt) or _GEO_WORD.match(txt):
                return
            # 11 Oct 2026 (Hotel Vin): a party the register named is never a
            # specification value. MARKZEFF followed a FINISH label on the
            # guestroom sheets and was protected as a finish, which kept the
            # design firm's name on the factory copy six times over -- and
            # made the wordmark untouchable underneath its own logo box, so
            # the logo box was trimmed around it too.
            if _ident:
                import re as _re2
                if _re2.sub(r"[^a-z0-9]+", "", txt.lower()) in _ident:
                    return
        prev = out.get(w.idx)
        if prev is None or (prev[0] == SOFT and strength == HARD):
            out[w.idx] = (strength, why)

    for w in pr.words:
        t = w.text.strip()
        if not t:
            continue
        if is_label(t):
            mark(w, HARD, "form label -- the label stays, only its value goes")
        elif ITEM_CODE.match(t):
            mark(w, HARD, "item or model code")
        elif ELECTRICAL.match(t) or LAMP_BASE.match(t):
            mark(w, HARD, "electrical or lamping value")
        elif DIMENSION.match(t):
            mark(w, HARD, "dimension")
        elif PLACEHOLDER.match(t):
            mark(w, HARD, "placeholder, not a party")

    # Label -> value. These sheets put the label in one column and its value in
    # another, so the search runs along the whole ROW, not just the cell line:
    # "SWITCH:" and "HARDWIRED" are in different cells on every Westin page,
    # and a cell-line rule protected neither the switch type nor the UL listing.
    # It stops at the next label, at a wide gap, or after a dozen words, so a
    # spec label cannot reach across a table into a vendor column.
    lines = geom.lines(pr.words, grid)
    for row in geom.rows(pr.words):
        mh = max(1.0, geom.median_height(row))
        i = 0
        while i < len(row):
            # Labels run to three words, with or without a colon: "Item Name",
            # "Shade/ Diffuser Material", "Lamp Quantity", "Model #". Testing
            # one word at a time missed every two-word label, which is why
            # "FLUSHMOUNT @ BAR CEILING" was unprotected while "01" beside
            # "Lamp Quantity" was fine.
            lab, span = "", 0
            for L in (3, 2, 1):
                if i + L > len(row):
                    continue
                phrase = " ".join(x.text for x in row[i:i + L]).strip()
                if is_label(phrase):
                    lab, span = phrase, L
                    break
            if not lab:
                i += 1
                continue
            w = row[i + span - 1]
            i += span
            core = lab.rstrip(":#").strip()
            if IDENTITY_LABEL.match(core):
                continue                      # its value is an identity
            if not SPEC_LABEL.match(core):
                continue
            # 8 Oct 2026 (Hotel Vin): a bare single-word label without a colon
            # used mid-sentence is prose, not a column header.  "FINISH SAMPLES
            # TO MARKZEFF" -- "FINISH" matches SPEC_LABEL but the next word
            # ("SAMPLES") is a prose continuation, so skip it.  A colon or a
            # multi-word label ("LAMP TYPE") is unambiguous and always counts.
            if span == 1 and not lab.rstrip().endswith(":"):
                nxt = row[i - span + 1].text.strip().lower() if i - span + 1 < len(row) else ""
                if nxt in _PROSE_NEXT:
                    continue
            # These sheets set labels in one column and values in another, so
            # the FIRST value may be a long way right of its label -- on the
            # Westin pages "SWITCH:" sits at x=161 and "HARDWIRED" at x=695.
            # After that first word the gap rule tightens again, so the run
            # stops before the next column's content.
            prev = w
            for k, v in enumerate(row[i:i + 14]):
                # A value can start with its own sub-label: "Model #  SKU:
                # 111579". Breaking on it left the model number unprotected.
                if is_label(v.text.strip()) and k > 0:
                    break
                gap_ok = (v.x0 - prev.x1) <= (mh * 30 if k == 0 else mh * 4)
                if not gap_ok:
                    break
                mark(v, HARD, f"value of specification label '{core[:24]}'")
                prev = v

    # (the while loop above advances past the label itself)

    # A label alone on its line takes the line below it in the same column.
    for k, line_ in enumerate(lines):
        if not line_ or not is_label(line_[-1].text.strip()):
            continue
        core = line_[-1].text.strip().rstrip(":")
        if IDENTITY_LABEL.match(core) or not SPEC_LABEL.match(core):
            continue
        for below in geom.same_cell_below(line_, lines, max_down=1):
            for v in below:
                if is_label(v.text.strip()):
                    break
                mark(v, HARD, f"value of specification label '{core[:24]}'")

    # Anything the register named as a SPEC REFERENCE -- a product name, a
    # catalogue model number, a finish reference, a material supplier's
    # product. Policy already says these stay; this makes them unpaintable
    # rather than merely allowed to stay. Located, not string-matched, so a
    # name wrapped across two lines is protected too.
    if spec_refs:
        from . import locate
        idx = index or locate.Index(pr.words, grid)
        for ref in spec_refs[:400]:
            t = str(ref).strip()
            if len(t) < 4:
                continue
            for h in idx.find(t):
                for w in h.words:
                    mark(w, HARD, f"specification reference '{t[:30]}'")

    # A SHORT token sitting between two protected ones belongs to the same
    # value: the "L", "x" and "H" in '30" L x 5.75" H', the "T" in "MEDIUM T
    # 10", the "#" in "Model #", the "9" in "14 LBS 9 OZ". These are what a
    # drifted box lands on, and each one leaves a black smudge in the middle
    # of a specification line. Three characters is the ceiling, so a company
    # name can never be shielded this way.
    for row in geom.rows(pr.words):
        marked = [k for k, w in enumerate(row) if w.idx in out]
        for a, b in zip(marked, marked[1:]):
            gap = row[a + 1:b]
            # up to three short tokens in a row: '30" L x 5.75" H' needs both
            # "L" and "x" filled in at once, which a neighbour-only test
            # cannot do because neither has two protected neighbours.
            if gap and len(gap) <= 3 and all(len(w.text.strip()) <= 3 for w in gap):
                for w in gap:
                    if not _after_identity_label(row, w):
                        mark(w, HARD, "part of a protected value")
        # and a short tail after the last protected token: the "H" that ends
        # '30" L x 5.75" H' has nothing protected after it to sit between.
        if marked:
            for w in row[marked[-1] + 1:marked[-1] + 3]:
                if _after_identity_label(row, w):
                    break
                if len(w.text.strip()) <= 2:
                    mark(w, HARD, "part of a protected value")
                else:
                    break

    # A bare symbol between two protected words is part of the same value:
    # "FLUSHMOUNT @ BAR CEILING", "14 LBS 9 OZ", "5-15-16\" DIA. | 12\"DIA".
    # Left alone, a stray box over the "@" is exactly the kind of mark that
    # makes a factory copy look mangled for no reason.
    for row in geom.rows(pr.words):
        for a, b, c in zip(row, row[1:], row[2:]):
            t = b.text.strip()
            if t and not any(ch.isalnum() for ch in t) and len(t) <= 2:
                if a.idx in out and c.idx in out:
                    mark(b, HARD, "separator inside a protected value")

    # Multi-word placeholders ("TO BE BID", "BY OTHERS", "MFG. TO ADVISE").
    for line_ in lines:
        for n in (2, 3):
            for i in range(len(line_) - n + 1):
                span = line_[i:i + n]
                phrase = " ".join(w.text for w in span).strip(" .,")
                if PLACEHOLDER.match(phrase):
                    for w in span:
                        mark(w, HARD, "placeholder, not a party")
    return out


def identity_labelled(pr, words_idx: set, grid=None) -> bool:
    """Is this span the value of a label the document calls an identity?

    "MANUFACTURER: BOII Lighting" -- the value goes even though a spec-shaped
    rule would protect it. This is the one thing that overrides protection.
    """
    from . import geom
    for line_ in geom.lines(pr.words, grid):
        idxs = [w.idx for w in line_]
        if not words_idx & set(idxs):
            continue
        first = min(k for k, w in enumerate(line_) if w.idx in words_idx)
        lab = _label_text(line_, first)
        if lab and IDENTITY_LABEL.match(lab.rstrip(":").strip()):
            return True
    return False


def summary(inv: dict) -> dict:
    hard = sum(1 for v in inv.values() if v[0] == HARD)
    return {"protected_words": len(inv), "hard": hard, "soft": len(inv) - hard}
