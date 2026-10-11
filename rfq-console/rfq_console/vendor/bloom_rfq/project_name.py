"""Recover the project name printed on the RFQ header pages.

The factory template carries the project name in a single merged cell above the
line items, so this module only needs one confident string per document. It
reads the first few pages, prefers an explicitly labelled value, then falls back
to a property-style title line, then to the source filename.
"""

from __future__ import annotations

import re
from pathlib import Path

from .normalize import clean
from .schema import PageData


HEADER_PAGES = 3
HEADER_LINES = 40
MAX_LENGTH = 90

# Ordered by how specific the printed label is.
PROJECT_LABELS = (
    "PROJECT NAME",
    "PROJECT TITLE",
    "PROPERTY NAME",
    "PROPERTY",
    "PROJECT NO",
    "PROJECT NO.",
    "PROJECT NUMBER",
    "PROJECT #",
    "PROJECT",
    "JOB NAME",
)

PROPERTY_NOUNS = re.compile(
    r"(?i)\b(?:HOTEL|RESORT|CASINO|INN|SPA|LODGE|RESIDENCES?|TOWERS?|CLUB|"
    r"SUITES|APARTMENTS|RESTAURANT|TAVERN|MANOR|HOUSE|PLACE|PLAZA|CENTER|CENTRE)\b"
)

# Header noise that is never a project name.
REJECT = re.compile(
    r"(?i)\b(?:REQUEST FOR QUOTE|QUOTE REQUEST|BID FORM|SPECIFICATIONS?|LIGHTING SCHEDULE|"
    r"DECORATIVE LIGHTING|FF&E|THIS IS NOT AN ORDER|PAGE\s*\d|ATTN|CONTACT|E-?MAIL|PHONE|FAX|"
    r"SUITE|ALL RIGHTS RESERVED|MANUFACTURER|VENDOR|SUBMITTAL|DRAWING)\b|(?:https?://|www\.|@)"
)

# The next printed field label on the same line, e.g. "... , CA Item Number: PA-214L".
# Both halves are restricted to label vocabulary so a real word ("MO") is not eaten.
_LABEL_HEAD = (r"ITEM|PROJECT|CONSULTANT|ISSUE|ISSUED|FIRST|REVISION|REVISED|CO\.|COMPANY|MFG|"
               r"JOB|PROPERTY|SPEC|AREA|BULK|MODEL|SHIP|LEAD|POINT|QUOTE|DELIVERY|UNIT|CATEGORY")
_LABEL_TAIL = (r"NAME|NUMBER|NO\.?|DATE|CODE|ITEM|JOB|PHONE|FAX|ADDRESS|E-?MAIL|WEBSITE|CONTACT|"
               r"QTY|QUANTITY|AREA|LOCATION|DESCRIPTION|SOURCE|MANUFACTURER|SPECIFIER|DELIVERY|TIME|BY|TO")
# The tail may be glued to its prefix when the PDF drops spaces ("RequiredDelivery:").
NEXT_LABEL = re.compile(
    rf"(?i)\s+(?:(?:{_LABEL_HEAD})\s+){{0,2}}(?:{_LABEL_HEAD}|[A-Za-z]*?(?:{_LABEL_TAIL}))"
    rf"\s*(?:#\s*)?:(?=\s|$)"
)

# The quoting company is the vendor on these packages, never the project.
VENDOR_PREFIX = re.compile(r"(?i)^BLOOM(?:\s+LIGHTING)?(?:\s+GROUP)?\s+(?=\S)")

# Filename noise: process words and fixture codes that are not part of the project.
FILENAME_NOISE = re.compile(
    r"(?i)\b(?:RFQ|BID|PACKAGE|QUOTE|REQUEST|SPEC|SPECS|SPECIFICATIONS?|LIGHTING|DECORATIVE|"
    r"TO BID|FFE|FF&E|SUBMITTAL|REV|REVISION|FINAL|COPY|DRAFT)\b"
)
FIXTURE_CODE = re.compile(r"(?i)\b\d*-?[A-Z]{2}-?\d+\b")

CID = re.compile(r"\(cid:(\d+)\)")


def _decode_cid(text: str) -> str:
    """Some spec sheets extract as (cid:NN) glyph codes; those are cp1252 bytes."""
    if "(cid:" not in text:
        return text

    def replace(match: re.Match[str]) -> str:
        code = int(match.group(1))
        if 32 <= code <= 255:
            return bytes([code]).decode("cp1252", errors="replace")
        return " "

    return CID.sub(replace, text)


def _label_pattern() -> re.Pattern[str]:
    """Match labels that PDF extraction sometimes doubles ("PPrroojjeecctt::")."""
    alternatives = []
    for label in sorted(PROJECT_LABELS, key=len, reverse=True):
        parts = []
        for character in label:
            if character == " ":
                parts.append(r"\s+")
            else:
                parts.append(f"{re.escape(character)}{{1,2}}")
        alternatives.append("".join(parts))
    return re.compile(
        rf"(?i)(?:^|\s)(?:{'|'.join(alternatives)})\s*(?:#\s*)?:{{1,2}}\s*(?P<value>[^\n]*)"
    )


LABEL_PATTERN = _label_pattern()


def _header_text(pages: list[PageData]) -> list[str]:
    lines: list[str] = []
    for page in pages[:HEADER_PAGES]:
        text = _decode_cid(page.text or "")
        lines.extend(text.splitlines()[:HEADER_LINES])
    return lines


def _trim(value: str) -> str | None:
    """Cut a labelled value at the next printed label and tidy the remainder."""
    candidate = _decode_cid(value)
    match = NEXT_LABEL.search(candidate)
    if match:
        candidate = candidate[: match.start()]
    candidate = re.split(r"\s{3,}", candidate, maxsplit=1)[0]
    candidate = clean(candidate) or ""
    # Leading job numbers ("0275 The Elene") are recorded elsewhere in the RFQ.
    candidate = re.sub(r"^[#\d][\d\-./]*\s+(?=\D)", "", candidate).strip()
    candidate = VENDOR_PREFIX.sub("", candidate)
    candidate = re.sub(r"(?i)\s+(?:TO|AND|FOR|OF|THE|&|AT|IN)$", "", candidate)
    candidate = candidate.strip(" .,-–—|")
    return candidate or None


def _acceptable(candidate: str | None) -> bool:
    if not candidate or len(candidate) < 3 or len(candidate) > MAX_LENGTH:
        return False
    if REJECT.search(candidate):
        return False
    if not re.search(r"[A-Za-z]{3}", candidate):
        return False
    # A bare code or date is a project number, not a name.
    if re.fullmatch(r"(?i)[A-Z]{0,3}[\d\-./ ]+", candidate):
        return False
    return True


def _from_labels(lines: list[str]) -> str | None:
    for line in lines:
        for match in LABEL_PATTERN.finditer(line):
            candidate = _trim(match.group("value") or "")
            if _acceptable(candidate):
                return candidate
    return None


def _from_property_line(lines: list[str]) -> str | None:
    for line in lines:
        candidate = _trim(line)
        if candidate and PROPERTY_NOUNS.search(candidate) and _acceptable(candidate):
            return candidate
    return None


def _from_filename(source_pdf: str | Path) -> str | None:
    stem = Path(source_pdf).stem
    stem = re.sub(r"\([^)]*\)", " ", stem)
    stem = FIXTURE_CODE.sub(" ", stem)
    stem = re.sub(r"[_\-.]+", " ", stem)
    stem = FILENAME_NOISE.sub(" ", stem)
    stem = re.sub(r"\b\d[\d.]*\b", " ", stem)
    stem = re.sub(r"(?i)\s+(?:TO|AND|FOR|OF|THE|&|AT|IN)\s*$", "", clean(stem) or "")
    candidate = clean(stem)
    return candidate if candidate and len(candidate) >= 3 else None


def extract_project_name(pages: list[PageData], source_pdf: str | Path) -> str | None:
    """Best available project name, or None when nothing sensible is printed."""
    lines = _header_text(pages)
    for candidate in (_from_labels(lines), _from_property_line(lines), _from_filename(source_pdf)):
        if _acceptable(candidate):
            return candidate
    return None
