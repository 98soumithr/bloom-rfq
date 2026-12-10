from __future__ import annotations

import re

from . import hyphenless
from .schema import PageData


CODE_PATTERNS = (
    re.compile(r"\b[A-Z]{1,4}-(?:LT|LF|LP|SC|WL|TL|FL|PL|CH|FX)-\d{2,4}[A-Z]?\b", re.I),
    re.compile(r"\b(?:LT|LF|LP|SC|WL|TL|FL|PL|CH|FX)[- ]?\d{2,4}(?:[.-][A-Z0-9]+)*\b", re.I),
    re.compile(r"\b[A-Z]{2,8}\d{1,3}\s*[-/]\s*\d{2,5}[A-Z]?\b", re.I),
    # PDF text layers frequently concatenate a fixture title to a preceding
    # date/page number (for example ``12/8/2023DR-506``).  A traditional word
    # boundary before the code fails because both the digit and ``D`` are word
    # characters.  Reject only a preceding letter, while retaining a strict
    # token boundary at the end.
    re.compile(r"(?<![A-Z])[A-Z]{1,4}-\d{2,4}[A-Z]?(?:-[A-Z]{1,3}(?![A-Z0-9]))?(?![A-Z0-9])", re.I),
)

TYPE_SUFFIX_TAGS = ("LT", "LF", "LP", "SC", "WL", "TL", "FL", "PL", "CH", "FX")


NOISE_PREFIXES = {"UL", "ETL", "SKU", "MODEL", "PROJECT", "DATE", "REV", "DWG", "SHEET",
                  # standards bodies and rating systems: never an item
                  "ISO", "ANSI", "ASTM", "IEC", "NEMA", "NRTL", "IES", "SAE",
                  "IP", "AWG", "RAL", "CRI", "CCT",
                  # document references
                  "RFI", "ASI", "DTL", "ADDENDUM", "SECTION"}

# A measured value or rating that happens to share a fixture code's shape.
MEASURED_VALUE = re.compile(r"^(?:CRI|IP|AWG|RAL|CCT)[-\s]?\d+$|^\d+K[-\s]?\d*K?$", re.I)

# What a code-shaped token sits UNDER decides whether it is an item.
# "E-910" is a real Four Seasons fixture; "E-001" printed under SHEET: is a
# drawing reference. Shape cannot separate them, so only the preceding label
# is used -- and it is used only to REJECT, never to accept. Measured over 11
# real RFQs this removes 4 codes, all 4 verified non-fixtures in the source:
# MR-906 / MF-901 / MR-925 are "Material Reference" and "Material Finish"
# codes each printed after "Refer to", and CA-902 is "Refer to Spec Sheet
# CA-902 | Upper and Lower King Headboard Panels", a headboard.
NOT_AN_ITEM_CONTEXT = re.compile(
    r"(?i)\b(?:DRAWING|DWG|SHEET|DETAIL|SECTION|REFERENCE|REFER\s+TO|SEE|PER|"
    r"COORDINATED?\s+WITH|COORDINATE\s+WITH|MATCH(?:ES|ING)?|"
    r"ASTM|ANSI|ISO|IEC|NEMA|UL|CSA|ETL|STANDARD|RATED|RATING|CERTIFICATION|"
    r"REVISION|ADDENDUM|RFI|SUBMITTAL)"
    r"(?:\s+(?:NO\.?|NUMBER|#|TYPE))?\s*[:#.\-]?\s*$")
PRINTED_ITEM_PATTERN = re.compile(
    r"(?i)(?:ITEM\s*(?:NUMBER|NO\.?|#)|SPEC(?:IFICATION)?\s*(?:NUMBER|NO\.?|#)|FIXTURE\s*(?:TAG|TYPE))\s*[:#-]?\s*([A-Z0-9][A-Z0-9._/-]{2,40})"
)


def normalize_code(value: str) -> str:
    text = value.translate(str.maketrans({"‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"}))
    text = re.sub(r"\s+", " ", text.strip().upper())
    text = re.sub(r"\b(LT|LF|PF|LP|SC|WL|TL|FL|PL|CH|FX)\s+(?=\d)", r"\1-", text)
    text = re.sub(r"\s*([-/.])\s*", r" \1 " if " - " in text else r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def find_codes(text: str) -> list[str]:
    text = (text or "").translate(str.maketrans({"‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"}))
    hits: list[str] = []
    for pattern in CODE_PATTERNS:
        for match in pattern.finditer(text or ""):
            value = normalize_code(match.group(0))
            prefix = re.split(r"[- /\d]", value, maxsplit=1)[0]
            if prefix in NOISE_PREFIXES:
                continue
            if MEASURED_VALUE.match(value):
                continue
            # What the token sits under decides it, not what it looks like.
            if NOT_AN_ITEM_CONTEXT.search(text[max(0, match.start() - 40):match.start()]):
                continue
            if any(existing.endswith('-' + value) for existing in hits):
                continue
            if value not in hits:
                hits.append(value)
    return [h for h in hits
            if not any(o.startswith(h + "-") and o[len(h) + 1:] in TYPE_SUFFIX_TAGS for o in hits)]


def _near_label(text: str, code: str) -> bool:
    escaped = re.escape(code).replace(r"\ ", r"\s*")
    return bool(
        re.search(
            rf"(?i)(?:SPEC(?:IFICATION)?\s*(?:NO\.?|#)?|ITEM\s*(?:NO\.?|#)?|FIXTURE\s*(?:TAG|TYPE)?|TYPE)\s*[:#-]?\s*{escaped}",
            text,
        )
    )


_ITEM_CODE_SHAPE = re.compile(
    r"\b([A-Z]{1,4}[0-9]{0,2}\s*-?\s*[0-9]{2,4}(?:\s*-\s*[A-Z]{1,3})?)\b"
)


def _printed_item_code(text: str) -> str | None:
    """The specifier's item code from the page header, in pypdfium text order.

    The header value is the first fixture-code-shaped token appearing before the
    "Locations:" marker (location codes live after it; the manufacturer/model
    block later still). Interior spaces ("RC -301-L") are normalised away.
    Returns None when no such token is present.
    """
    if not text:
        return None
    # Only trust this on a single-item FF&E spec page, which prints an explicit
    # "Item Number"/"Item Quantity"/"Spec No" header. A real multi-row schedule
    # or bid form has no such per-item header, so it falls through untouched.
    if not re.search(r"(?i)\bitem\s*(?:number|no\.?|#|quantity)\b|\bspec(?:ification)?\s*(?:number|no\.?|#)\b", text):
        return None
    head = re.split(r"(?i)(?:item\s+quantity\s+)?locations?\s*:", text, maxsplit=1)[0]
    for m in _ITEM_CODE_SHAPE.finditer(head):
        s = re.sub(r"\s*-\s*", "-", m.group(1)).replace(" ", "").upper()
        if re.fullmatch(r"(?:19|20)[0-9]{2}", s):      # a year, not a code
            continue
        if s in NOISE_PREFIXES:
            continue
        if re.split(r"[- /0-9]", s, maxsplit=1)[0] in NOISE_PREFIXES:
            continue
        if not re.match(r"^[A-Z]{1,4}[0-9]?-?[0-9]", s):
            continue
        return s
    return None


def page_codes(page: PageData) -> list[str]:
    normalized_text = page.text.translate(str.maketrans({"‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"}))
    # The specifier's own printed item field (page header) is authoritative:
    # it beats location-list codes and manufacturer model numbers, which are
    # what page_codes otherwise latches onto on a per-page FF&E spec sheet.
    _printed = _printed_item_code(normalized_text)
    if _printed:
        return [_printed]
    codes = find_codes(normalized_text)
    # patch94: hyphen-less fixture codes. All four CODE_PATTERNS require a
    # hyphen, so PD1 / RD1EM / SD2 / V5 / KR1A / KS1 were invisible -- the
    # root cause of Corso Chevy Chase, where every real code was missed.
    # Admitted ONLY on document evidence, never on shape: measured over 11
    # real RFQs the bare shape matches 131 tokens of which only 18 are
    # fixtures (the rest are lamp bases E26/A19, lamp shapes T8/MR16, IP
    # ratings, standards UL924/JA8, photometrics R9/L70, goniometer angles
    # C0/C90/C180 and catalogue option codes M4TRS/DRD4XFL). See
    # hyphenless.py. Adds 21 real codes across the set and changes nothing
    # on the 9 RFQs that have no hyphen-less codes.
    _hl_accepted, _hl_review = hyphenless.find_hyphenless_codes(page, codes)
    for _code in _hl_accepted:
        if _code not in codes:
            codes.append(_code)
    if _hl_review:
        page.hyphenless_review = dict(_hl_review)
    fixture_tags = [
        code for code in codes
        if re.match(r"^(?:[A-Z]{1,4}-)?(?:LT|LF|LP|SC|WL|TL|FL|PL|CH|FX)-?\d", code, re.I)
    ]
    # A specification page may contain both the designer's fixture tag
    # (LF-106) and a manufacturer's item/SKU number (69190871). The fixture tag
    # is the roster identity; the manufacturer number remains source evidence.
    if fixture_tags and page.page_role != "schedule":
        return fixture_tags
    printed = []
    for match in PRINTED_ITEM_PATTERN.finditer(normalized_text):
        value = normalize_code(match.group(1))
        if not re.search(r"\d", value):
            continue
        if value not in printed:
            printed.append(value)
    if printed:
        return printed
    if page.page_role == "schedule":
        # A schedule page returned EVERY code-shaped token with no filter at
        # all, which is how standards and sheet references became fixtures --
        # Corso's 57 phantom DF- rows.
        return [c for c in codes
                if not MEASURED_VALUE.match(c)
                and re.split(r"[- /\d]", c, maxsplit=1)[0] not in NOISE_PREFIXES]
    scored: list[tuple[float, str]] = []
    for code in codes:
        score = 0.4
        if _near_label(page.text, code):
            score += 0.45
        escaped_code = re.escape(code).replace(r"\ ", r"\s*")
        if re.search(rf"(?im)^\s*{escaped_code}(?:\s|$)", normalized_text):
            # Designer specification pages conventionally place the fixture
            # tag as a page title.  This remains reliable when OCR supplied no
            # geometry/word boxes.
            score += 0.3
        elif 0 <= normalized_text.find(code) < 240:
            # Some PDF text layers prepend issue dates or headers directly to
            # the title (``12/8/2023DR-506``).  A code in the opening text is
            # still a strong page-anchor signal.
            score += 0.25
        code_token = re.sub(r"\s+", "", code)
        positions = []
        for word in page.words:
            if code_token in re.sub(r"\s+", "", str(word.get("text", "")).upper()):
                bbox = word.get("bbox")
                if bbox:
                    positions.append((bbox[1] + bbox[3]) / 2 / max(page.height, 1))
        if positions and min(positions) < 0.28:
            score += 0.25
        if re.match(r"^(LT|LF|CA|SC|WL|TL|FL|PL|CH)", code, re.I):
            score += 0.15
        scored.append((score, code))
    return [code for score, code in sorted(scored, reverse=True) if score >= 0.55]


def classify_page_role(page: PageData) -> str:
    text = page.text.upper()
    # A single-item FF&E spec page has the per-item "ITEM QUANTITY
    # LOCATIONS:" header and exactly one printed item code. That header is
    # unique to one-item spec sheets -- a real multi-item schedule TABLE
    # never has it -- so such a page is a spec, not a schedule, even though
    # its ITEM NUMBER / QUANTITY / FIXTURE TYPE labels would otherwise trip
    # the schedule counter below (fixes LT-18 / p53). Jordan's rule: only
    # run schedule logic on an actual item table.
    if "ITEM QUANTITY LOCATIONS" in text and _printed_item_code(page.text):
        return "spec"
    if "PRODUCTION QUANTIT" in text:
        return "schedule"
    if "RENDERING FOR DESIGN INTENT" in text or "DESIGN INTENT ONLY" in text:
        return "rendering"
    drawing = sum(token in text for token in ("DRAWING", "ELEVATION", "SECTION", "DETAIL", "SCALE", "TITLE BLOCK"))
    schedule = sum(token in text for token in ("SCHEDULE", "QTY", "QUANTITY", "ITEM NO", "ITEM #", "ITEM NUMBER", "FIXTURE TYPE"))
    # Bid forms and procurement summaries are schedules even when they use
    # table headers such as ITEM CODE / ITEM DESCRIPTION instead of the word
    # SCHEDULE.  These pages are the best source of the complete item roster.
    table_headers = sum(
        token in text
        for token in (
            "ITEM CODE",
            "ITEM DESCRIPTION",
            "DESCRIPTION",
            "QUANTITY",
            "QTY",
            "UOM",
            "UNIT",
            "AREA",
            "PRICE EACH",
            "EXTENSION",
        )
    )
    spec = sum(token in text for token in ("PRODUCT INFO", "DESCRIPTION", "FINISH", "DIMENSIONS", "LAMPING", "SPEC NOTES"))
    if drawing >= 2 and drawing > spec:
        return "drawing"
    if schedule >= 3 or ("ITEM CODE" in text and table_headers >= 3):
        return "schedule"
    if spec >= 2:
        return "spec"
    return "other"


def build_roster(pages: list[PageData]) -> list[tuple[str, list[int]]]:
    for page in pages:
        page.page_role = classify_page_role(page)
        page.fixture_codes = page_codes(page)
    all_codes = {c for p in pages for c in p.fixture_codes}
    canon = {}
    for c in all_codes:
        longer = [o for o in all_codes if o.startswith(c + "-") and o[len(c) + 1:] in TYPE_SUFFIX_TAGS]
        if len(longer) == 1:
            canon[c] = longer[0]
    for page in pages:
        merged = []
        for c in page.fixture_codes:
            c = canon.get(c, c)
            if c not in merged:
                merged.append(c)
        page.fixture_codes = merged

    schedule_pages = [page for page in pages if page.page_role == "schedule" and len(page.fixture_codes) >= 2]
    schedule_codes: list[str] = []
    for page in schedule_pages:
        for code in page.fixture_codes:
            if code not in schedule_codes:
                schedule_codes.append(code)

    ordered: list[str] = list(schedule_codes)
    first_page: dict[str, int] = {}
    explicit_by_page: dict[int, list[str]] = {}
    for page in pages:
        codes = list(page.fixture_codes)
        explicit_by_page[page.number] = codes
        for code in codes:
            if code not in first_page:
                first_page[code] = page.number
                if code not in ordered:
                    ordered.append(code)

    if not ordered:
        unnamed: list[tuple[str, list[int]]] = []
        for page in pages:
            text = page.text.upper()
            has_quantity = bool(re.search(r"\bQTY\.?\s*\d+|\bQUANTITY\s*[:#-]?\s*\d+", text))
            has_dimensions = bool(re.search(r"\b(?:WIDTH|HEIGHT|DIAMETER|FIXTURE HEIGHT|GRID TO FLOOR|CEILING TO FLOOR)\b", text))
            if has_dimensions and (has_quantity or page.number > 2):
                code = f"UNSPEC-{len(unnamed) + 1:03d}"
                page.fixture_codes = [code]
                context_pages = [page.number] + [number for number in (1, 2) if number != page.number and number <= len(pages)]
                unnamed.append((code, context_pages))
        return unnamed

    default_page = schedule_pages[0].number if schedule_pages else 1
    groups = {code: [first_page.get(code, default_page)] for code in ordered}
    for schedule_page in schedule_pages:
        for code in schedule_page.fixture_codes:
            if schedule_page.number not in groups[code]:
                groups[code].append(schedule_page.number)
    active: str | None = ordered[0] if schedule_pages else None
    for page in pages:
        codes = explicit_by_page[page.number]
        if page in schedule_pages:
            continue
        if codes:
            active = codes[0]
            for code in codes:
                if page.number not in groups[code]:
                    groups[code].append(page.number)
            continue
        if active and page.page_role != "schedule":
            next_anchor = min((p for c, p in first_page.items() if p > page.number), default=10**9)
            if page.number < next_anchor:
                groups[active].append(page.number)

    return [(code, sorted(set(groups[code]))) for code in ordered]
