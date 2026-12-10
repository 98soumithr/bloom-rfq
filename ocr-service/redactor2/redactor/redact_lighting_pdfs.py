#!/usr/bin/env python3
"""Free/local lighting-spec PDF redactor.

Policy (latest user requirement)
REMOVE:
  - project name / project title
  - design/specifier/architect firm name or logo
  - original manufacturer / brand name or logo
  - rep/contact person names
  - phone numbers
  - email addresses
  - source/supplier website references
  - ALL physical/mailing addresses, including project/hotel/design/manufacturer addresses
  - design/manufacturer/source origin blocks or logos (often headers/footers)
KEEP:
  - project number, sheet number, dates/revisions
  - item/product/model names and numbers
  - dimensions, finish, material, electrical/lamp data, quantities
  - technical drawings and fixture images

No paid API key. Optional vision uses local Ollama + qwen3-vl:4b-instruct.
Output PDFs are image-only so hidden original text/objects are not preserved. Redactions are white. Final PDF is automatically compressed to <= 7 MB.

Install:
  python -m pip install pypdfium2 pytesseract pillow
  brew install tesseract
  ollama pull qwen3-vl:4b-instruct
"""

from __future__ import annotations

import argparse
import os
import base64
import csv
import io
import json
import math
import re
import difflib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pytesseract import Output

# ---------------------------- policy ---------------------------------

def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def toks(s: str) -> list[str]:
    return [x for x in norm(s).split() if x]

TECHNICAL_VOCAB = {
    "model", "models", "item", "items", "product", "products", "description",
    "dimensions", "dimension", "height", "width", "depth", "diameter", "length",
    "finish", "finishes", "material", "materials", "mounting", "mount", "weight",
    "lamp", "lamping", "bulb", "bulbs", "wattage", "watt", "watts", "voltage",
    "volt", "volts", "dimmer", "dimming", "socket", "cord", "canopy", "shade",
    "diffuser", "switch", "certification", "ul", "listed", "damp", "wet", "dry",
    "location", "qty", "quantity", "unit", "each", "category", "type", "notes",
    "note", "approval", "approvals", "spec", "specification", "specifications",
    "installation", "hardwired", "jbox", "junction", "box", "standoff",
    "standoffs", "glass", "metal", "brass", "bronze", "nickel", "chrome",
    "black", "white", "gold", "silver", "antique", "polished", "brushed",
    "satin", "matte", "custom", "fixture", "fixtures", "lighting", "light",
    "pendant", "sconce", "chandelier", "lamp", "table", "floor", "wall",
    "ceiling", "recessed", "surface", "rev", "revision", "revised", "issued",
    "date", "dated", "page", "sheet", "drawing", "drawings", "detail", "scale",
    "refer", "attached", "provide", "submit", "verify", "confirm", "field",
    "prior", "purchaser", "vendor", "supplier", "shall", "must", "to", "be",
    "is", "are", "and", "or", "the", "of", "for", "with", "per", "all",
    "kelvin", "lumens", "cri", "led", "incandescent", "halogen", "e26", "e12",
    # Column and field labels. These appear next to values, never as a company
    # name, and without them strings like "Model Number" get learned as firms.
    "number", "numbers", "no", "nos", "name", "names", "info", "information",
    "data", "size", "sizes", "color", "colour", "cct", "image", "photo",
    # Product-name nouns. "BLOSSI TABLE LAMP", "ODE DESK LAMP" and
    # "BRANCH PENDANT" are model names, which stay on the page - so they must
    # not be learned as manufacturer names and hunted across the document.
    "sconce", "pendant", "chandelier", "flushmount", "flush", "mount",
    "downlight", "spotlight", "luminaire", "desk", "arm", "single", "double",
    "mini", "large", "small", "short", "long", "round", "square", "linear",
    "cut", "sheet", "code", "ref", "reference", "total", "price", "cost",
    # Trade and commerce nouns that head a column or a note but never name a firm.
    "hardware", "supply", "supplies", "supplied", "element", "elements",
    "component", "components", "assembly", "accessory", "accessories",
    "shown", "licensed", "local", "smooth", "rough", "standard", "optional",
    "included", "excluded", "existing", "new", "typical", "similar", "equal",
    "rep", "reps", "representative", "contact", "attn", "attention",
    "wallsconce", "walllight", "bulk", "area", "room", "dining", "living",
    "bedroom", "bath", "kitchen", "entry", "hall", "stair", "measurement",
    "measurements",
    # Position and qualifier words that pair with a technical noun:
    # "Overall Dimensions", "Hang Height", "Main Dining" are all furniture.
    "overall", "hang", "main", "upper", "lower", "left", "right", "front",
    "back", "rear", "inner", "outer", "top", "bottom", "side", "center",
    "centre", "maximum", "minimum", "approx", "approximate", "nominal",
}

#: Column headings and section labels. A repeated margin string made only of
#: these is page furniture, not an identity.
HEADER_LABELS = {
    "project", "projects", "mfg", "mfr", "manufacturer", "info", "contact",
    "attributes", "attribute", "approvals", "approval", "general", "summary",
    "index", "contents", "legend", "schedule", "list", "package", "bid", "rfq",
    "issue", "drawn", "checked", "title", "block", "scale", "sheet", "rev",
    "quote", "request", "specifications", "specification", "prepared", "issued",
    "phase", "status", "room", "area", "level", "floor", "public", "space",
    "guestroom", "lobby", "corridor", "restaurant", "bar", "spa", "pool",
    "ffe", "ff", "e", "fixture", "decorative", "column", "row", "table",
}

#: Words that make a phrase look like a company, used to boost confidence.
COMPANY_SUFFIXES = {
    "studio", "studios", "design", "designs", "group", "associates", "partners",
    "architects", "architecture", "interiors", "collective", "workshop",
    "atelier", "inc", "llc", "ltd", "limited", "co", "company", "corp",
    "corporation", "plc", "gmbh", "srl", "bv", "pty", "lp", "llp",
}

#: Generic tokens that are not distinctive on their own.
GENERIC_TOKENS = COMPANY_SUFFIXES | {"lighting", "light", "lights", "the", "and"}

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+\s*@\s*[A-Z0-9.-]+\.[A-Z]{2,}\b")
# Half of an email or domain, as a wrapped column leaves it. Requires real
# characters either side of the "@" so a lone "@" used as "at" - "Pendant @
# Corridor" - is not mistaken for contact data.
CONTACT_FRAGMENT_RE = re.compile(
    r"(?i)(?:[A-Z0-9._%+-]{2,}@|@[A-Z0-9][A-Z0-9.-]{2,}"
    r"|\b[A-Z0-9-]{2,}\.(?:com|net|org|io|co|us)\b)")
URL_RE = re.compile(
    r"(?i)(?:https?://|www\.)\S+|\b[A-Z0-9][A-Z0-9.-]{2,}\.(?:com|net|org|co|io|us|biz|info|me|ai|ca|uk)\b"
)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?)?\d{3}[ .-]\d{3,4}(?:[ .-]\d{3,4})?(?:\s*(?:x|ext\.?)\s*\d+)?(?!\w)",
    re.I,
)


# A fully-formed phone number, delimited so that two of them printed side by
# side - "212.343.7024 212.343.1072" in a rotated sidebar - are read as two
# numbers rather than swallowed as one over-long digit run and rejected.
PHONE_STRICT_RE = re.compile(
    r"(?<!\d)(?:\+?1[ .-])?(?:\(\d{3}\)\s*|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)"
)


# A digit run is only a phone number if it counts like one. Without this,
# catalogue numbers - 5900-0041, AX-4419 - are redacted as phones, and those
# are exactly what the factory quotes from.
PHONE_LABEL_RE = re.compile(
    r"(?i)\b(?:phone|tel|telephone|mobile|cell|fax|direct|office|ph|f|t|o|c)\s*[:.#]?\s*$"
)

#: Context that means a digit run is technical data, not a phone number.
PHONE_VETO_RE = re.compile(
    r"(?i)\b(?:model|item|sku|part|cat(?:alog)?|series|no\.?|number|#|"
    r"volt|voltage|watt|wattage|lumen|kelvin|cct|cri|"
    r"dim(?:ension)?s?|width|height|depth|diameter|length|"
    r"rev(?:ision)?|drawing|sheet|scale|qty|quantity|ul|ip\d{2})\b"
)


def valid_phone(match: re.Match, line_text: str) -> bool:
    """Reject technical digit runs that merely look like a phone number."""
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw.split("x")[0].split("ext")[0])

    before = line_text[: match.start()]
    after = line_text[match.end():]
    labelled = bool(PHONE_LABEL_RE.search(before[-24:]))

    # North American numbers are 10 digits, or 11 with a leading 1.
    # International numbers arrive with a '+'.
    international = raw.strip().startswith("+")
    if international:
        if not 8 <= len(digits) <= 15:
            return False
    elif len(digits) == 11:
        if not digits.startswith("1"):
            return False
    elif len(digits) != 10:
        # A 7-digit local number is only credible next to an explicit label.
        if not (labelled and len(digits) == 7):
            return False

    # A run glued to more digits is part of a longer code.
    if re.search(r"\d\s*$", before) or re.match(r"^\s*\d", after):
        return False

    # Technical context vetoes an unlabelled match.
    if not labelled and PHONE_VETO_RE.search(line_text):
        return False

    # A date such as 05-30-2024 is not a phone number.
    if re.fullmatch(r"\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4}", raw.strip()):
        return False

    return True


ADDRESS_LABELS = [
    "address", "project address", "hotel address", "property address",
    "mailing address", "office address", "ship to", "bill to"
]

STREET_RE = re.compile(
    r"""(?ix)
    \b\d{1,6}[A-Z]?(?:[-/]\d{1,6})?\s+
    (?:[A-Z0-9#.'&/\-]+\s+){0,9}
    (?:STREET|ST|ROAD|RD|AVENUE|AVE|BOULEVARD|BLVD|DRIVE|DR|LANE|LN|COURT|CT|
       PARKWAY|PKWY|HIGHWAY|HWY|WAY|TERRACE|TER|CIRCLE|CIR|PLACE|PL|TRAIL|TRL|
       PLAZA|SQUARE|SQ|ROW|WALK|ROUTE|RTE|PIKE|TURNPIKE|TPKE|COURSE|CRESCENT|CRES|
       RUE|CALLE|VIA|STRASSE|STR|CHAUSSEE|QUAI|PROMENADE|
       BROADWAY|BOWERY|ESPLANADE|EMBARCADERO|WHARF|MEWS)\b\.?
    """
)

PO_BOX_RE = re.compile(r"(?i)\bP\.?\s*O\.?\s*BOX\s+\d+\b")

# City, ST 12345 - the ZIP and a real USPS state code are BOTH mandatory.
# The previous pattern made the ZIP optional, so "SHADE, WH" and "GLASS, CL"
# scored as addresses and were painted out of every spec sheet.
CITY_STATE_ZIP_RE = re.compile(
    r"""(?ix)
    \b[A-Z][A-Za-z.'\-]*(?:\s+[A-Z][A-Za-z.'\-]*){0,3}
    \s*,\s*
    (?:A[LKZR]|C[AOT]|D[EC]|FL|GA|HI|I[DLNA]|K[SY]|LA|M[EDAINSOT]|N[EVHJMYCD]|
       O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[TA]|W[AVIY])
    \.?\s*,?\s*\d{5}(?:-\d{4})?\b
    """
)

#: Spelled-out states and provinces. "Portland, Oregon, 97217" is an address as
#: plainly as "Portland, OR 97217", and only the two-letter form was recognised.
_STATE_NAMES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
    "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi",
    "missouri", "montana", "nebraska", "nevada", "hampshire", "jersey",
    "mexico", "york", "carolina", "dakota", "ohio", "oklahoma", "oregon",
    "pennsylvania", "island", "tennessee", "texas", "utah", "vermont",
    "virginia", "washington", "wisconsin", "wyoming", "ontario", "quebec",
    "alberta", "columbia", "manitoba", "scotia", "brunswick", "saskatchewan",
}

_CITY_STATENAME_ZIP_RE = re.compile(
    r"(?i),\s*(?P<state>[A-Za-z]+)\s*,?\s*\d{5}(?:-\d{4})?\b"
)


def has_spelled_state_zip(text: str) -> bool:
    m = _CITY_STATENAME_ZIP_RE.search(text or "")
    return bool(m and m.group("state").lower() in _STATE_NAMES)


# Case-sensitive, for the same reason as the British pattern below: read
# case-insensitively, "A1b 2c3" and similar OCR noise are valid postcodes.
CANADIAN_POSTAL_RE = re.compile(r"\b[A-Z]\d[A-Z][ -]?\d[A-Z]\d\b")
# Case-sensitive on purpose. Read case-insensitively this matches OCR noise -
# "Z22in" is a valid British postcode to that pattern - and a stray match here
# becomes a box painted across whatever it landed on. A real postcode on a
# specification is printed in capitals.
UK_POSTAL_RE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b")
US_ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
# A state code followed by a postcode, with no city in front of it. A title
# block set down the margin wraps mid-address - "... SAN FRANCISCO," on one
# line and "CA 94133." on the next - so the city is not there to be matched.
# Case-sensitive: a state code is printed in capitals, and requiring that is
# what separates "site CA 92262" from "ship in 30000" without needing to know
# anything about the words in front of it.
STATE_ZIP_RE = re.compile(
    r"\b(?:A[LKZR]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|"
    r"N[CDEHJMVY]|O[HKR]|PA|RI|S[CD]|T[NX]|UT|V[AT]|W[AVIY])\.?,?\s*\d{5}(?:-\d{4})?\b"
)
COUNTRY_RE = re.compile(
    r"(?i)\b(?:USA|UNITED STATES|CANADA|UNITED KINGDOM|UK|UAE|FRANCE|ITALY|SPAIN|"
    r"GERMANY|INDIA|AUSTRALIA|MEXICO)\b"
)

STREET_NUMBER_SUITE_RE = re.compile(
    r"""(?ix)
    ^\s*\d{1,6}[A-Z]?\s+
    [A-Z][A-Za-z.'&\-]*(?:\s+[A-Z][A-Za-z.'&\-]*){0,4}
    \s*,?\s*
    (?:SUITE|STE\.?|UNIT|APT\.?|FLOOR|BLDG\.?|BUILDING)\s*
    [A-Z0-9][A-Z0-9\-]{0,7}\b
    """
)

SUITE_RE = re.compile(
    r"(?i)\b(?:suite|ste\.?|unit|apt\.?|floor|fl\.?|building|bldg\.?|#)\s*[A-Z0-9\-]{1,8}\b"
)


def state_zip_spans(text: str) -> list[tuple[int, int]]:
    """Spans of "<STATE> <ZIP>" that a city name vouches for.

    The bare pattern is too eager on its own - "MODEL LT-01 IN 12345" contains
    Indiana and a five digit number - so the word in front of it must read like
    the end of a city name, or the match must follow a comma, as an address
    line does.
    """
    out = []
    for m in STATE_ZIP_RE.finditer(text or ""):
        before = text[:m.start()].rstrip()
        if before.endswith(","):
            out.append((m.start(), m.end()))
            continue
        prior = [t for t in re.split(r"[\s]+", before) if t][-2:]
        if not prior:
            continue
        # A city name is capitalised and is not technical vocabulary. Looking
        # two words back catches "Palm Springs site CA 92262", where OCR has
        # dropped a word in between; rejecting technical vocabulary keeps
        # "MODEL LT-01 IN 12345" - Indiana and a five digit number - out.
        # A *content* word from the technical vocabulary in front of the match
        # means this is a part number, not a city. A function word means
        # nothing either way - "FREIGHT TO SITE CA 92262" was refused because
        # "to" happens to sit in that vocabulary.
        if any(t in TECHNICAL_VOCAB or t in HEADER_LABELS
               for t in toks(" ".join(prior)) if t not in _FUNCTION_WORDS):
            continue
        # No capitalisation requirement on the word in front: OCR reads the
        # same line in mixed case from page to page, and "site CA 92262" is as
        # much an address as "SITE CA 92262". The capitals in the state code
        # and the absence of technical content are the evidence.
        out.append((m.start(), m.end()))
    return out


def looks_like_city_postal(text: str) -> bool:
    t = re.sub(r"\s+", " ", text or "").strip()
    if (CITY_STATE_ZIP_RE.search(t) or CANADIAN_POSTAL_RE.search(t)
            or UK_POSTAL_RE.search(t) or has_spelled_state_zip(t)):
        return True
    # A country name on a short line is not an address on its own - "United
    # States Dollar (USD)" and a finish's country of origin both read that way.
    # It counts only alongside an actual postal code.
    if COUNTRY_RE.search(t) and (US_ZIP_RE.search(t) or CANADIAN_POSTAL_RE.search(t)
                                 or UK_POSTAL_RE.search(t)):
        return True
    return False


def _is_product_phrase(text: str) -> bool:
    """A run of product/technical nouns is a fixture description, not an address."""
    # Bare numbers are neutral - "2 Light Bath Bar Unit 3" is a fixture whether
    # or not it is numbered, so they must not dilute the ratio.
    words = [w for w in toks(text) if not w.isdigit()]
    if not words:
        return False
    vocab = TECHNICAL_VOCAB | HEADER_LABELS
    return sum(w in vocab for w in words) / len(words) >= 0.5


def address_score(text: str) -> float:
    """How strongly a line looks like part of a postal address, 0..1."""
    text = text or ""
    score = 0.0
    if PO_BOX_RE.search(text):
        score += 0.65
    if STREET_RE.search(text):
        score += 0.60
    elif STREET_NUMBER_SUITE_RE.search(text) and not _is_product_phrase(text):
        score += 0.60
    if (CITY_STATE_ZIP_RE.search(text) or CANADIAN_POSTAL_RE.search(text)
            or UK_POSTAL_RE.search(text) or has_spelled_state_zip(text)):
        score += 0.60
    if SUITE_RE.search(text):
        score += 0.15
    if COUNTRY_RE.search(text) and (STREET_RE.search(text) or US_ZIP_RE.search(text)):
        score += 0.15
    return min(1.0, score)


def looks_like_address_line(s: str) -> bool:
    s = re.sub(r"\s+", " ", (s or "")).strip(" ,;")
    if not s:
        return False
    return address_score(s) >= 0.50 or looks_like_city_postal(s)

FIELD_LABELS = {
    "project_name": ["project name", "project title", "project", "job name",
                     "property name", "property", "hotel", "hotel name", "client"],
    "manufacturer_brand": ["manufacturer", "mfr", "mfg", "brand", "original manufacturer",
                           "vendor", "supplier", "source"],
    "design_firm": ["design firm", "designer", "lighting designer", "interior designer",
                    "architect", "specifier", "design", "consultant"],
    "rep_name": ["sales rep", "representative", "rep", "contact name", "contact",
                 "attn", "attention", "prepared by", "submitted by"],
}

DESIGN_CUES = [
    re.compile(r"(?i)\b(?:supplied|provided|furnished|fabricated|manufactured|specified)\s+by\s+"
               r"(?P<org>[A-Z][A-Za-z0-9&.'\u2019/\- ]{2,60}?)"
               r"(?=\s+(?:are|is|to|for|and|shall|will|per|prior|of)\b|[,;:.]|$)"),
    re.compile(r"(?i)\b(?:coordinate|confirm|verify)\s+with\s+"
               r"(?P<org>[A-Z][A-Za-z0-9&.'\u2019/\- ]{2,60}?)"
               r"(?=\s+(?:are|is|to|for|and|shall|will|per|prior|of)\b|[,;:.]|$)"),
    re.compile(r"(?i)\brefer\s+to\s+(?P<org>[A-Z][A-Z0-9&.'’/\- ]{1,80}?)(?=\s+(?:FF&E|FFE|specifications?|preamble|contract|standards?|drawings?|conditions?)\b|[,;:.])"),
    re.compile(r"(?i)\bnotify\s+(?P<org>[A-Z][A-Z0-9&.'’/\- ]{1,80}?)(?=\s+(?:of|for|regarding|about)\b|[,;:.])"),
]

GENERIC_HEADER = re.compile(
    r"(?i)^(?:product\s+info|attributes?|approvals?|spec\s+notes?|notes?|description|category|item\s+no|"
    r"mfg\s+info|contact|project\s+info|location|project\s+number|address|co\s+name|phone|fax|website|name|email|issued|revision|revised|date|"
    r"technical\s+data|specification|installation|lighting|detail\s+of\s+finishes)$"
)
TECHNICAL_LABEL = re.compile(
    r"(?i)^(?:product|description|model(?:\s*#|\s*name)?|dimensions?|finish|material|mounting|weight|dimmer|"
    r"lamp(?:\s+type|\s+quantity|\s+wattage)?|wattage|voltage|color\s+temperature|shade|diffuser|switch|"
    r"certification|ul\s+listing|socket|cord|hang\s+height|qty|quantity|unit|item|category|approvals?)\b"
)
COMPANY_GENERIC = {"lighting", "design", "designs", "group", "studio", "studios", "company", "co", "inc", "llc", "ltd", "limited"}
#: Ordinary English words that appear in specification prose. A firm or a person
#: is a proper noun and will not be in here, so a phrase built only from these
#: is language, not an identity. General vocabulary, not tied to any document.
COMMON_WORDS = {
    "source", "sources", "control", "controls", "system", "systems", "plan",
    "plans", "view", "views", "section", "future", "maintenance", "retail",
    "barn", "absolute", "procurement", "globe", "globes", "slack", "wire",
    "wires", "suspension", "eased", "lean", "clean", "open", "closed", "field",
    "order", "orders", "purchase", "delivery", "freight", "shipping", "storage",
    "warehouse", "receiving", "handling", "damage", "claim", "claims", "invoice",
    "payment", "terms", "lead", "time", "times", "week", "weeks", "day", "days",
    "month", "months", "year", "years", "final", "initial", "first", "second",
    "third", "last", "next", "previous", "current", "original", "copy", "copies",
    "set", "sets", "group", "groups", "level", "levels", "phase", "phases",
    "option", "options", "alternate", "alternates", "base", "bid", "bids",
    "scope", "budget", "cost", "costs", "value", "values", "quality", "safety",
    "access", "service", "services", "support", "supports", "structure",
    "structural", "mechanical", "electrical", "plumbing", "power", "circuit",
    "switchleg", "load", "loads", "capacity", "rating", "rated", "listed",
    "compliance", "warranty", "guarantee", "maintenance", "cleaning", "care",
    "note", "notes", "general", "special", "typical", "similar", "equal",
    "approved", "pending", "revised", "issued", "released", "complete",
    "partial", "full", "half", "single", "double", "triple", "multiple",
    "north", "south", "east", "west", "upper", "lower", "middle", "interior",
    "exterior", "indoor", "outdoor", "public", "private", "common", "shared",
    # Verb stems that head a specification instruction. A prose cue capture
    # ("refer to REQUIRE...") would otherwise learn one as a firm.
    "require", "requires", "ensure", "ensures", "include", "includes",
    "allow", "allows", "confirm", "confirms", "review", "reviews", "approve",
    "approves", "supply", "supplies", "install", "installs", "replace",
    "remove", "match", "matches", "select", "selects", "specify", "specifies",
    "contact", "contacts", "obtain", "furnish", "deliver", "inspect",
}


SEED_MANUFACTURERS = {
    "visual comfort", "circa lighting", "generation lighting", "tech lighting",
    "urban electric", "the urban electric co", "currey and company", "currey & co",
    "hudson valley lighting", "mitzi", "troy lighting", "corbett lighting",
    "arteriors", "regina andrew", "kichler", "hinkley", "quoizel", "elk lighting",
    "minka lavery", "wac lighting", "juno lighting", "lithonia", "acuity brands",
    "cooper lighting", "eaton", "signify", "philips lighting", "osram", "ledvance",
    "boyd lighting", "rbw", "roll and hill", "apparatus", "lambert et fils",
    "gabriel scott", "bocci", "flos", "artemide", "foscarini", "luceplan",
    "vibia", "marset", "santa and cole", "nuura", "louis poulsen", "and tradition",
    "gubi", "muuto", "menu", "audo copenhagen", "herman miller", "knoll",
    "restoration hardware", "rh", "west elm", "cb2", "lumens", "ylighting",
    "destination lighting", "shades of light", "rejuvenation", "schoolhouse",
    "cedar and moss", "allied maker", "workstead", "in common with",
    "dezmotif", "dezmotif studios", "meyer davis", "delta light", "erco",
    "modular lighting", "xal", "zumtobel", "iguzzini", "targetti", "reggiani",
    "moooi", "tom dixon", "lee broom", "pooky", "original btc", "astro lighting",
    "davey lighting", "cto lighting", "porta romana", "heathfield",
}

SEED_DESIGN_FIRMS = {
    "sims patrick studio", "dlr group", "gensler", "hba", "hirsch bedner",
    "wilson associates", "rockwell group", "yabu pushelberg", "aecom",
    "perkins and will", "perkins eastman", "hok", "skidmore owings and merrill",
    "som", "wimberly interiors", "wats", "stonehill taylor", "champalimaud",
    "bill bensley", "avroko", "parts and labor design", "studio munge",
    "meyer davis", "roman and williams", "kelly wearstler", "nicole hollis",
    "bhdm design", "the gettys group", "looney and associates", "forrest perkins",
    "cuningham", "cooper carry", "leo a daly", "jcj architecture",
    "kenneth ussenko design", "dezmotif studios", "dez motif",
}


#: Entries that are also ordinary English or an ordinary product word. These are
#: matched exactly and never by the looser rungs, or "RH elevation", "the menu"
#: and a lumens figure all get painted out of the specification.
STRICT_MATCH_ONLY = {
    "rh", "menu", "knoll", "lumens", "apparatus", "eaton", "signify", "mitzi",
    "hinkley", "muuto", "gubi", "flos", "bocci", "erco", "xal", "wats", "som",
    "hba", "hok", "arteriors", "workstead", "in common with", "and tradition",
    "restoration hardware", "west elm", "cb2",
}

#: A line that reads as an instruction is prose. A gazetteer name inside one is
#: being talked about, not printed as a mark: "Refer to the RH elevation drawing".
PROSE_MARKERS = re.compile(
    r"(?i)\b(?:refer|refers|see|per|shall|must|provide|verify|confirm|coordinate|"
    r"submit|approved|note|notes|typical|similar|equal|contractor|installer)\b"
)


def load_names_file(path) -> dict:
    """One name per line; '#' starts a comment.

    Prefix with 'mfr:' or 'firm:' to route it, or 'keep:' to allowlist it.
    Unprefixed lines are treated as sensitive names.
    """
    out = {"manufacturer_brand": set(), "design_firm": set(), "allow": set()}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("mfr:"):
            out["manufacturer_brand"].add(line[4:].strip().lower())
        elif low.startswith("firm:"):
            out["design_firm"].add(line[5:].strip().lower())
        elif low.startswith("keep:"):
            out["allow"].add(norm(line[5:]))
        else:
            out["manufacturer_brand"].add(low)
    return out


DEFAULT_DENY = True   # --no-default-deny turns the sweep off for bisecting

VISION_CATEGORIES = {
    "project_name", "design_firm", "manufacturer_brand", "rep_name",
    "phone", "email", "source_website", "address", "origin_block"
}

_ALL_FIELD_LABELS = (
    {norm(l) for labels in FIELD_LABELS.values() for l in labels}
    | {norm(l) for l in ADDRESS_LABELS}
    | {norm(l) for l in ("phone", "fax", "email", "website", "contact", "co name",
                          "company name", "date", "issued", "revision", "sheet",
                          "model", "item", "qty", "quantity", "finish", "material")}
)


# ---- identity classification (lifted from CLASSIFYING_v3) ----------
# These decide by morphology, casing and vocabulary. They contain no
# company names, so they work the same on a document never seen before.

PERSON_NAME_RE = re.compile(r"^[A-Z][a-z'\-]{1,20}(?:\s+[A-Z][a-z'\-]{1,20}){1,2}$")
ALL_CAPS_NAME_RE = re.compile(r"^[A-Z][A-Z'&.\-]{1,20}(?:\s+[A-Z][A-Z'&.\-]{1,20}){0,4}$")

SPEC_NOTE_VOCAB = {
    "dwg", "dwgs", "drawing", "drawings", "detail", "details", "diagram",
    "section", "elevation", "plan", "scale", "sheet", "sheets", "revision",
    "revisions", "issued", "checked", "drawn", "approved", "approval",
    "note", "notes", "noted", "remark", "remarks", "typ", "typical",
    "contractor", "subcontractor", "installer", "fabricator", "fabrication",
    "requirement", "requirements", "specification", "specifications", "spec",
    "specs", "certificate", "certification", "sample", "samples", "prototype",
    "mockup", "seaming", "slab", "grain", "map", "strike", "off", "shop",
    "site", "field", "verify", "verified", "confirm", "confirmed", "advise",
    "advised", "provide", "provided", "submit", "submitted", "coordinate",
    "coordination", "otherwise", "clarification", "constitute", "working",
    "codes", "code", "compliance", "compliant", "permit", "permits",
    "furniture", "image", "images", "reference", "location", "locations",
    "quantity", "quantities", "description", "category", "schedule",
    "general", "conditions", "instructions", "installation", "install",
    "date", "dated", "page", "pages", "title", "block", "legend", "key",
    "ada", "nts", "req", "reqd", "min", "max", "info", "project", "wood",
    "standard", "standards", "package", "packages", "document", "documents",
    "review", "conjunction", "accordance", "directed", "consultant",
    "consultants", "conditions", "fixture", "fixtures",
}


#: Words a name may not begin or end with. "TO DELANO HOTEL", "AND SPECIFIED",
#: "BY LOCAL", "CHECKED BY" are all sentence fragments, not identities.
_CONNECTOR_WORDS = {
    "and", "or", "to", "by", "for", "with", "per", "as", "of", "in", "on",
    "at", "from", "the", "a", "an", "is", "are", "be", "shall", "must",
    "all", "any", "if", "into", "onto", "via", "than", "that", "this",
    "not", "no", "nor", "they", "them", "it", "its", "which", "who", "when",
    "where", "was", "were", "been", "being", "have", "has", "had", "will",
    "would", "can", "may", "should", "such", "these", "those", "there",
}

#: Qualifiers and subordinators. A firm name never contains one of these, so a
#: phrase that does is a sentence fragment however it is capitalised.
_PROSE_ONLY_WORDS = {
    "where", "when", "while", "whereas", "applicable", "required", "necessary",
    "otherwise", "unless", "before", "after", "during", "above", "below",
    "between", "within", "without", "including", "except", "per", "prior",
    "accordance", "conjunction", "respective", "respectively", "herein",
}



#: Words that name a place people stay in or a building, rather than a business
#: that makes or specifies things. A project is a property; a vendor is a firm.
PROPERTY_WORDS = {
    "hotel", "hotels", "resort", "resorts", "inn", "motel", "lodge", "spa",
    "casino", "residences", "residence", "apartments", "condominium",
    "condominiums", "tower", "towers", "suites", "villas", "club", "house",
    "manor", "plaza", "centre", "center", "campus", "terminal", "airport",
    "hospital", "restaurant", "cafe", "bar", "lounge", "lobby", "ballroom",
    "guestroom", "guestrooms", "public", "space", "spaces", "renovation",
    "refurbishment", "development", "property", "estate", "resid",
}

#: Words a business puts in its own name.
FIRM_WORDS = COMPANY_SUFFIXES | {
    "lighting", "illumination", "luminaire", "luminaires", "lamps", "fixtures",
    "manufacturing", "industries", "products", "supply", "consultants",
    "engineering", "engineers", "contract", "furnishings", "decor",
    # Trade and business-type nouns. A firm names itself after what it does, and
    # "Absolute Procurement" says what it is as plainly as "Harlow Studio" does.
    "procurement", "purchasing", "sourcing", "hospitality", "interiors",
    "interior", "architecture", "architects", "consulting", "consultancy",
    "solutions", "resources", "enterprises", "ventures", "holdings",
    "international", "worldwide", "global", "trading", "imports", "exports",
    "distribution", "distributors", "specialties", "creative", "concepts",
    "collection", "collections", "editions", "atelier", "works", "workshop",
    "makers", "made", "forge", "foundry", "mill", "craft", "crafts",
}



def _unresolved_identity_role(name: str) -> str:
    """Guess the role of an identity the document never actually stated.

    A name that repeats in the running header is certainly an identity, and
    repetition alone says nothing about whose. Where a label or a grammatical
    role settles it, that answer is used and this is never consulted. Where
    nothing does, the name itself is the only evidence left - and names carry
    their role openly, because both sides have a reason to be recognised:

        HARLOW DESIGN GROUP, VERANTO LIGHTING     a firm
        NORTHSTAR HOTEL, AC AUBURN PUBLIC SPACE   a property

    Returns "vendor", "project", or "unknown". An unknown is removed, by
    explicit instruction: a leaked identity is the failure that matters, and an
    identity nothing in the document claims as the project is more often a firm
    or a maker than not. A project title that says what it is - and most do -
    is still kept, and so is one the document names in a field or a role
    anywhere, because that is stronger evidence than this and wins before this
    is ever consulted.
    """
    parts = set(toks(name))
    firm = bool(parts & FIRM_WORDS)
    project = bool(parts & PROPERTY_WORDS)
    if firm and not project:
        return "vendor"
    if project and not firm:
        return "project"
    return "unknown"


#: Finishes, materials and colours. A specification describes a fixture in
#: these words, and every one of them arrives as two capitalised tokens that
#: look exactly like a company: "Blackened Brass", "Satin Nickel", "Opal
#: Glass", "Wire Mesh". Nothing about their shape distinguishes them from


#: Finishes, materials and colours. A specification describes a fixture in
#: these words, and every one of them arrives as two capitalised tokens that
#: look exactly like a company: "Blackened Brass", "Satin Nickel", "Opal
#: Glass", "Wire Mesh". Nothing about their shape distinguishes them from
#: "Harlow Studio" - only what the words mean does, so the meaning has to be
#: written down. None of this is ever an identity, labelled or not.
FINISH_MATERIAL_VOCAB = {
    # metals and treatments
    "brass", "bronze", "nickel", "chrome", "chromed", "copper", "steel",
    "stainless", "aluminium", "aluminum", "iron", "brushed", "polished",
    "burnished", "blackened", "antiqued", "antique", "aged", "oiled",
    "rubbed", "hammered", "textured", "matte", "matt", "satin", "gloss",
    "glossy", "powdercoat", "powdercoated", "powder", "coated", "plated",
    "anodised", "anodized", "patina", "lacquer", "lacquered", "galvanised",
    "galvanized", "weathered", "distressed", "smoked", "frosted", "etched",
    "sandblasted", "painted", "stained", "unfinished", "raw", "natural",
    # materials
    "glass", "crystal", "acrylic", "polycarbonate", "resin", "ceramic",
    "porcelain", "stone", "marble", "granite", "concrete", "wood", "walnut",
    "oak", "ash", "maple", "teak", "bamboo", "rattan", "wicker", "leather",
    "fabric", "linen", "cotton", "silk", "velvet", "mesh", "wire", "rope",
    "paper", "parchment", "alabaster", "opal", "silicone", "plastic",
    # colours
    "black", "white", "grey", "gray", "silver", "gold", "golden", "bronze",
    "brown", "beige", "cream", "ivory", "charcoal", "graphite", "champagne",
    "amber", "clear", "smoke", "blue", "green", "red", "orange", "pink",
    "purple", "yellow", "tan", "taupe", "sand", "rust",
    # lamping and form words that pair with them
    "led", "incandescent", "halogen", "fluorescent", "dimmable", "integrated",
    "shade", "diffuser", "lens", "canopy", "bulb", "lamp", "socket", "cord",
    "finish", "finishes", "colour", "color", "material", "materials",
    # Forming and treatment processes, which pair with the materials above.
    "cast", "blown", "handblown", "woven", "handwoven", "spun", "forged",
    "wrought", "moulded", "molded", "extruded", "machined", "turned",
    "seeded", "ribbed", "fluted", "faceted", "beveled", "bevelled",
    "tempered", "laminated", "perforated", "solid", "hollow", "plated",
}


_DICTIONARY: set | None = None
_DICTIONARY_PATHS = ("/usr/share/dict/words", "/usr/dict/words")


def _dictionary() -> set:
    """Ordinary English words, read once from the system word list."""
    global _DICTIONARY
    if _DICTIONARY is None:
        words = set()
        for path in _DICTIONARY_PATHS:
            try:
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    # Keep the short ones: "on", "of", "to", "is". Dropping
                    # them left ordinary sentences looking part-coined, which
                    # is exactly the judgement this list exists to make.
                    words = {w.strip().lower() for w in fh if w.strip()}
                break
            except OSError:
                continue
        _DICTIONARY = words
    return _DICTIONARY


def is_dictionary_word(token: str) -> bool:
    t = (token or "").strip().lower()
    if not t or not t.isalpha():
        return False
    words = _dictionary()
    if not words:
        return False
    if t in words:
        return True
    # The word list holds base forms only, so undo ordinary English inflection:
    # quantities -> quantity, verified -> verify, provided -> provide,
    # coordinating -> coordinate, fittings -> fitting.
    stems = []
    if t.endswith(("ies", "ied")):
        stems.append(t[:-3] + "y")
    if t.endswith(("s", "es", "ed", "ing")):
        for suffix in ("ing", "ed", "es", "s"):
            if t.endswith(suffix):
                base = t[: -len(suffix)]
                stems += [base, base + "e"]
                if len(base) > 2 and base[-1] == base[-2]:
                    stems.append(base[:-1])     # dropped, stopping -> stop
                break
    return any(stem in words for stem in stems if len(stem) > 1)


# The closed class of English function words. A clause needs them; a name, a
# heading and a table cell do not.
_FUNCTION_WORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "by", "for", "with", "from",
    "and", "or", "but", "as", "is", "are", "be", "been", "was", "were", "shall",
    "must", "may", "will", "should", "can", "all", "any", "each", "per", "prior",
    "before", "after", "that", "this", "these", "those", "which", "who", "not",
    "no", "into", "onto", "upon", "unless", "if", "when", "while", "have", "has",
    "their", "its", "it", "there", "than", "such", "other", "also", "than",
}


def reads_as_sentence(text: str) -> bool:
    """Is this printed row a clause rather than a name, heading or cell?

    Judged by grammar, deliberately: whether a row is a sentence cannot depend
    on the words in it being familiar, because the one word that is *not*
    familiar is usually the name being removed from it. A test that asked "is
    this all ordinary language?" answered no for exactly the lines that needed
    protecting - the instruction that names the firm.

    Function words are the signal. An instruction is full of them; "URBAN
    ELECTRIC 2130 N. HOBSON AVE." and "DLR GROUP FFE SPECIFICATIONS" have none.
    """
    words = toks(text)
    if len(words) < 6:
        return False
    return sum(1 for w in words if w in _FUNCTION_WORDS) >= 2


def is_ordinary_language(text: str) -> bool:
    """Is this phrase made only of words the language already has?

    "Sealant guidelines", "manufacturer", "shop drawings" are things a spec
    says, not anyone's name, and a rule that removes them removes the
    instructions the factory works from. A coined name - Dezmotif, Zafferano,
    Veranto - is not in any dictionary, which is what makes it a name.

    Ordinary words can of course be a name too ("Absolute Procurement", "Urban
    Electric"), so this is never a verdict on its own. It says only that the
    phrase needs corroboration from somewhere else - a company suffix, a label,
    a title block, repetition in a margin - before it counts as an identity.
    """
    words = toks(text)
    if not words:
        return False
    if not _dictionary():
        return False                      # no word list, so no opinion
    # A company suffix marks a name, and names are short. Inside a clause the
    # same word is just a word - "PROVIDE ALL MANUFACTURERS AND SOURCES WITH
    # DLR GROUP FFE SPECIFICATIONS PREAMBLE" is a sentence that happens to
    # contain "GROUP", not a company called that.
    if len(words) <= 4 and COMPANY_SUFFIXES & set(words):
        return False
    # A phrase of five or more words is a clause, not a company name - firm
    # names are short. Its first word is sentence-initial, so its capitalisation
    # says nothing, and the word list is a 1934 dictionary with real gaps
    # ("coordinate" is simply absent). Letting one such word at the front decide
    # would call an ordinary instruction a name.
    if len(words) >= 5:
        words = words[1:]

    def ordinary(word: str) -> bool:
        if is_dictionary_word(word) or word in TECHNICAL_VOCAB \
                or word in FINISH_MATERIAL_VOCAB or word in COMMON_WORDS:
            return True
        # A short initialism is trade shorthand - GC, MFR, UL, ETL, ADA, RCP -
        # not a coined name. If one really is a firm's initials, a label, a
        # title block or a logo will say so and this rule never sees it.
        return len(word) <= 3 and word.isalpha()

    return all(ordinary(w) for w in words)


def is_material_or_finish(text: str) -> bool:
    """Does this phrase describe what a fixture is made of or looks like?

    Judged on meaning rather than on shape, because shape cannot tell these
    apart from company names - both are short runs of capitalised words. A
    phrase built entirely from finish, material and colour vocabulary is
    describing the product, and the specification exists to communicate it.
    """
    parts = toks(text)
    if not parts:
        return False
    return all(part in FINISH_MATERIAL_VOCAB for part in parts)


def _token_is_wordlike(token: str) -> bool:
    """Does this look like a word rather than OCR debris?

    Case matters. An ALL-CAPS run of consonants is an acronym and a perfectly
    ordinary way to write a firm - DLR Group, HBA, SOM, HOK. The same letters in
    mixed or lower case are OCR debris. Judging on the normalised token alone
    threw away real design firms.
    """
    letters = re.sub(r"[^A-Za-z0-9]", "", token or "")
    if not letters or letters.isdigit():
        return False
    if letters.isupper() and len(letters) <= 4:
        return True          # acronym styling: HBA, SOM, HOK, DLR
    lowered = letters.lower()
    vowels = sum(ch in "aeiouy" for ch in lowered)
    if not vowels:
        return False
    # "POZPDH" has a vowel but is not a word. Real names carry more of them:
    # GENSLER .29, CHAMPALIMAUD .33, SONNEMAN .38.
    if letters.isupper() and len(letters) >= 5 and vowels / len(letters) < 0.2:
        return False
    return True


def is_plausible_identity(text: str) -> bool:
    """Could this string be a real company name?

    The single most important gate in the tool. Everything learned here is
    hunted across every page of the document, so one bad entry does damage
    everywhere at once - and on drawing-heavy packages the raw candidates are
    overwhelmingly spec prose, title-block furniture and OCR debris rather than
    names. Being permissive here does not catch more firms; it buries the real
    one in noise and destroys technical content the factory needs.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    # Stray glyphs from table rules and OCR noise.
    if re.search(r"[|/\\()\[\]{}<>@_*=+^~#]", raw):
        return False
    words = toks(raw)
    if not (1 <= len(words) <= 5):
        return False
    if any(word in SPEC_NOTE_VOCAB for word in words):
        return False
    # "Blackened Brass" is a finish; "Opal Glass" is a diffuser. Neither is a
    # company, and no amount of looking at their shape will say so.
    if is_material_or_finish(raw):
        return False
    # A leading article is part of plenty of real firm names ("The Urban
    # Electric Co"); any other connector at either end means a sentence fragment.
    head = words[1] if (words[0] == "the" and len(words) > 1) else words[0]
    if head in _CONNECTOR_WORDS or words[-1] in _CONNECTOR_WORDS:
        return False
    # "GROUP MANUFACTURER'S ..." is a possessive in prose, not a name.
    if re.search(r"(?i)['\u2019]s\s*$", (text or "").strip()):
        return False
    display = [w for w in re.split(r"\s+", raw) if w]
    # Every token must read as a word. "mQ@", "ZSu", "wm Ww" do not.
    if not all(_token_is_wordlike(w) for w in display if re.search(r"[A-Za-z0-9]", w)):
        return False
    if not any(len(w) >= 3 for w in words):
        return False

    # Casing. A real name is Capitalised, ALL CAPS, or a known styling; OCR
    # debris like "cLASTIC" or an all-lowercase prose fragment is neither.
    for word in display:
        letters = re.sub(r"[^A-Za-z]", "", word)
        if len(letters) < 2:
            continue
        if letters.isupper() or letters.islower() or letters[0].isupper():
            continue
        return False
    if all(re.sub(r"[^A-Za-z]", "", w).islower() for w in display if len(w) > 2):
        return False
    # A lone short token is only a name when it is styled like one (HBA, SOM).
    if len(words) == 1 and len(words[0]) < 4:
        letters = re.sub(r"[^A-Za-z]", "", display[0])
        if not letters.isupper():
            return False
    return True


def trim_identity(text: str) -> str:
    """Cut spec vocabulary and connectors off the ends of a captured name.

    Semantic capture takes a span of prose - "read in conjunction with VANTA
    STUDIO DRAWINGS" yields "VANTA STUDIO DRAWINGS". Judging that span whole
    throws the firm away because of a trailing drawing word, which is how a
    genuine design firm ended up never being learned at all. Trimming the ends
    recovers the name; only the ends, so an interior word is never dropped and
    "Roman and Williams" stays intact.
    """
    words = [w for w in re.split(r"\s+", (text or "").strip()) if w]
    while words:
        first = norm(words[0])
        if first in SPEC_NOTE_VOCAB or first in _CONNECTOR_WORDS or not first:
            words.pop(0)
            continue
        break
    while words:
        last = norm(words[-1].rstrip(".,;:"))
        if last in SPEC_NOTE_VOCAB or last in _CONNECTOR_WORDS or not last:
            words.pop()
            continue
        break
    return " ".join(words).strip(" ,.;:")


def looks_like_organisation(text: str) -> bool:
    """Filter learned strings down to things that could be a company name."""
    if not is_plausible_identity(text):
        return False
    words = toks(text)
    if not words or len(words) > 10:
        return False

    # Anything made only of technical vocabulary is a spec note, not a name.
    if all(word in TECHNICAL_VOCAB for word in words):
        return False
    # Column headings and section labels: "PROJECT INFO", "MFG INFO",
    # "CO. NAME". These repeat in the margin on every page and would otherwise
    # sail through the repeat detector as a firm identity.
    furniture = TECHNICAL_VOCAB | HEADER_LABELS | GENERIC_TOKENS
    # A numeric token carries no identity. "Page 1", "Sheet 3 of 12" and
    # "Revision 2" are furniture, not firms.
    if all(word in furniture or word.isdigit() for word in words):
        return False
    # A bare field label ("ADDRESS", "CO. NAME", "CONTACT") is never an
    # identity, whichever column it heads.
    if norm(text) in _ALL_FIELD_LABELS:
        return False
    # More than half technical vocabulary is almost always a spec note too.
    technical = sum(word in (TECHNICAL_VOCAB | HEADER_LABELS) for word in words)
    if technical / len(words) > 0.5:
        return False

    distinctive = [w for w in words if w not in GENERIC_TOKENS]
    if not distinctive:
        return False

    stripped = text.strip()
    if len(stripped) < 3 or len(stripped) > 60:
        return False
    # A string that is mostly digits is a number, not a name.
    if sum(character.isdigit() for character in stripped) > len(stripped) * 0.3:
        return False
    # A postal address line is part of an origin block, not a name. The block
    # detector owns it; learning it here would mislabel it as a design firm and
    # then hunt for it in the body of every page.
    if address_score(stripped) >= 0.5:
        return False
    # A bare website or email is handled by the pattern detectors.
    if EMAIL_RE.search(stripped) or URL_RE.search(stripped) or PHONE_RE.search(stripped):
        return False
    # Sentences are not names.
    if stripped.rstrip().endswith((".", ":")) and len(words) > 3:
        return False
    if re.search(r"(?i)\b(?:shall|must|to be|refer to|provide|verify|approved)\b", stripped):
        return False
    return True


def looks_like_person(text: str) -> bool:
    stripped = re.sub(r"\s+", " ", text).strip()
    if not 4 <= len(stripped) <= 40:
        return False
    words = stripped.split()
    if not 2 <= len(words) <= 3:
        return False
    if any(word.lower() in (TECHNICAL_VOCAB | HEADER_LABELS | SPEC_NOTE_VOCAB) for word in words):
        return False
    return bool(PERSON_NAME_RE.match(stripped) or ALL_CAPS_NAME_RE.match(stripped))


_CITY_STATE_RE = re.compile(r"(?i),\s*[A-Z]{2}\.?\s*(?:\d{5}(?:-\d{4})?)?$")

def is_place_not_company(text: str) -> bool:
    """"LOS ANGELES, CA" is where a vendor is, not who it is."""
    t = (text or "").strip()
    if _CITY_STATE_RE.search(t):
        return True
    words = toks(t)
    # "NAPA VALLEY, CALIFORNIA" - a comma and a state name spelled out.
    return bool(words and "," in t and words[-1] in _STATE_NAMES)



def reads_as_identity(text: str, positional: bool = False) -> bool:
    """Does this phrase name a company or a person, with nothing protecting it?

    The single question the default-deny sweep asks. Order matters: the
    protections are checked before the identity test, because a finish and a
    firm are both short runs of capitalised words and only meaning separates
    them.

    `positional` is set when the page itself vouches for the phrase - a mark
    repeating in the same margin on most sheets. That repetition is stronger
    evidence than any word list, so the "ordinary English word" veto is lifted:
    a maker is perfectly entitled to call itself Absolute, Menu or Bocci, and
    vetoing on the dictionary is how a brand printed on every page survives.
    """
    t = (text or "").strip()
    if not t:
        return False
    if is_placeholder_value(t):
        return False          # names nothing
    if is_place_not_company(t):
        return False          # where a vendor is, not who it is
    if is_material_or_finish(t):
        return False          # describes the product
    if re.search(r"(?i)['’]s\s*$", t):
        return False          # a possessive in prose, not a name
    words = toks(t)
    if not words:
        return False
    if all(w in (TECHNICAL_VOCAB | HEADER_LABELS | GENERIC_TOKENS) or w.isdigit()
           for w in words):
        return False          # page furniture whichever test would claim it
    if all(w in PROPERTY_WORDS for w in words):
        return False          # a room or space label: "PUBLIC SPACE", "LOBBY"
    if any(w in _PROSE_ONLY_WORDS for w in words):
        return False          # a sentence fragment, not a name
    # A lone verb form is spec prose: "HANDED", "MOUNTED", "SHOWING".
    if len(words) == 1 and re.search(r"(?i)(?:ed|ing)$", words[0]) and len(words[0]) > 4:
        return False
    if not positional and len(words) == 1 and words[0] in COMMON_WORDS:
        return False
    # A short lone token is only a name when it is styled like an acronym.
    # "HBA" and "SOM" are firms; "Ligh" is a word OCR cut in half.
    if len(words) == 1 and len(words[0]) < 5:
        letters = re.sub(r"[^A-Za-z]", "", t)
        if not (letters.isupper() and 2 <= len(letters) <= 4):
            return False
    if not is_plausible_identity(t):
        return False
    if positional and len(words) <= 3:
        # Repetition in a fixed margin is the evidence. Plausibility still had to
        # hold, so connectors, spec vocabulary and OCR debris are already gone -
        # what is lifted is only the "ordinary English word" veto.
        return True
    return looks_like_organisation(t) or looks_like_person(t)


# ---------------------------- geometry --------------------------------

@dataclass(frozen=True)
class Box:
    x0: int; y0: int; x1: int; y1: int
    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)
    def pad(self, px: int) -> "Box":
        return Box(self.x0-px, self.y0-px, self.x1+px, self.y1+px)
    def clamp(self, w: int, h: int) -> "Box":
        return Box(max(0,self.x0), max(0,self.y0), min(w,self.x1), min(h,self.y1))

@dataclass
class Word:
    text: str
    box: Box
    conf: float
    rotation: int
    line_key: tuple

@dataclass
class Line:
    words: list[Word]
    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words).strip()
    @property
    def box(self) -> Box:
        return union_boxes([w.box for w in self.words])
    @property
    def rotation(self) -> int:
        return self.words[0].rotation if self.words else 0

@dataclass
class Candidate:
    box: Box
    category: str
    reason: str
    confidence: float = 0.98


def union_boxes(boxes: Iterable[Box]) -> Box:
    bs = list(boxes)
    return Box(min(b.x0 for b in bs), min(b.y0 for b in bs), max(b.x1 for b in bs), max(b.y1 for b in bs))



def clean_entity(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" -:;,.")
    s = re.sub(r"(?i)\s+(?:general|otherwise|specifications?|preamble|conditions?|standards?)\s*$", "", s).strip()
    return s


PLACEHOLDER_VALUES = {"tbd", "n a", "na", "none", "unknown", "custom", "not applicable", "to be determined"}

def is_placeholder_value(text: str) -> bool:
    """TBD / BY OTHERS / NOT INCLUDED name nothing and are never identities."""
    n = norm(text)
    if not n:
        return True
    return n in {
        "tbd", "tba", "t b d", "n a", "na", "none", "n a n a", "unknown", "custom",
        "not applicable", "to be determined", "to be confirmed", "by others",
        "not included", "not used", "existing", "as noted", "see above", "same as above",
        "x", "xx", "xxx", "varies", "various", "open", "hold", "pending",
    }


def useful_entity(s: str) -> bool:
    n = norm(s)
    return bool(n) and n not in PLACEHOLDER_VALUES and len(n) >= 2

def label_matches(raw_text: str, label: str) -> bool:
    """Match actual field labels, not prose like 'Manufacturer to provide...'."""
    s = raw_text.strip()
    escaped = re.escape(label).replace(r"\ ", r"\s+")
    # Require a field separator. This intentionally prefers a missed field (REVIEW/vision)
    # over falsely redacting ordinary technical prose.
    return bool(re.match(rf"(?i)^\s*{escaped}\s*[:#-]\s*\S+", s))



def label_only(raw_text: str, label: str) -> bool:
    """A bare label with no value beside it: "MANUFACTURER:" alone in a cell."""
    escaped = re.escape(label).replace(r"\ ", r"\s+")
    return bool(re.match(rf"(?i)^\s*{escaped}\s*[:#-]?\s*$", raw_text.strip()))


_SENTENCE_TAIL_RE = re.compile(r"[a-z0-9)\]\"'%]$")


def word_is_used_as_label(horiz: list[Line], index: int) -> bool:
    """Is this word a form label, or just a word inside a sentence?

    A spec is full of sentences about the manufacturer, the vendor and the
    designer - "Manufacturer to provide shop drawings", "No vendor logos on any
    pieces", "confirm with the designer". None of them names anybody, and none
    of them may be removed: they are the instructions the factory works to.

    A label carries a separator, so a line ending in ":" needs no argument. The
    hard case is a bare word, because a paragraph set in a narrow column wraps
    and can leave "Manufacturer" alone on a line, looking exactly like a column
    heading. What tells them apart is what surrounds it: prose runs on, so the
    line before it ends mid-sentence or the line after it begins in lower case,
    whereas a heading is followed by values.
    """
    line = horiz[index]
    text = line.text.strip()
    if re.search(r"[:#]\s*$", text):
        return True                       # a separator settles it

    lb = line.box
    line_h = max(1, lb.y1 - lb.y0)

    def overlaps(other: Line) -> bool:
        ob = other.box
        return min(lb.x1, ob.x1) - max(lb.x0, ob.x0) > 0

    # Does the line above run into this one?
    if index > 0:
        prev = horiz[index - 1]
        if overlaps(prev) and 0 <= lb.y0 - prev.box.y1 <= line_h * 1.6:
            prev_text = prev.text.strip()
            if len(toks(prev_text)) >= 3 and _SENTENCE_TAIL_RE.search(prev_text):
                return False              # mid-paragraph, not a heading

    # Does the line below continue a sentence out of it?
    if index + 1 < len(horiz):
        nxt = horiz[index + 1]
        nb = nxt.box
        if overlaps(nxt) and 0 <= nb.y0 - lb.y1 <= line_h * 1.6:
            nxt_text = nxt.text.strip()
            first = nxt_text.split()[0] if nxt_text.split() else ""
            starts_lower = bool(first) and first[:1].islower()
            # A value may legitimately be lower case when it is an address or a
            # web address, so those do not count as running prose.
            contactish = bool(EMAIL_RE.search(nxt_text) or URL_RE.search(nxt_text)
                              or CONTACT_FRAGMENT_RE.search(nxt_text))
            if starts_lower and not contactish and len(toks(nxt_text)) >= 2:
                return False
    return True


def value_for_bare_label(horiz: list[Line], index: int, multi: bool = False) -> tuple[str, list[Box]]:
    """Take the value of a label that stands alone in its own cell.

    A form puts the label in one cell and the value in the next, and OCR emits
    them as two separate lines - side by side in a table row, or stacked in a
    narrow column. `label_matches` only ever sees the label, so the value was
    never extracted and never redacted. That is the most common way a populated
    manufacturer or rep field survived into the delivered PDF.

    The right-hand cell is tried first because that is how a form row reads.
    """
    label = horiz[index]
    lb = label.box
    label_h = max(1, lb.y1 - lb.y0)

    # Right-hand cell: same row band, to the right, nearest first.
    row = []
    for other in horiz:
        if other is label:
            continue
        ob = other.box
        centre = (ob.y0 + ob.y1) / 2
        if not (lb.y0 - label_h * 0.6 <= centre <= lb.y1 + label_h * 0.6):
            continue
        if ob.x0 < lb.x1:
            continue
        row.append((ob.x0 - lb.x1, other))
    ordered = [other for _, other in sorted(row, key=lambda z: z[0])]
    if ordered:
        if not multi:
            if ordered[0].box.x0 - lb.x1 > label_h * 14:
                return "", []
            value = clean_entity(ordered[0].text)
            if value and not TECHNICAL_LABEL.match(norm(value)):
                return value, [w.box for w in ordered[0].words]
            return "", []
        # An address is fragmented across the row - "ADDRESS: | 1030 Edgebrook
        # Lane | Glencoe, IL | 60022" is four OCR cells and one field. Take the
        # whole row band, stopping at anything that heads another column.
        # Chain cell to cell: the gap that matters is to the previous piece,
        # not to the label, or a wide table drops the city and the ZIP.
        texts, boxes = [], []
        edge = lb.x1
        for other in ordered:
            if other.box.x0 - edge > label_h * 20:
                break
            piece = clean_entity(other.text)
            if not piece or TECHNICAL_LABEL.match(norm(piece)):
                break
            texts.append(piece)
            boxes.extend(w.box for w in other.words)
            edge = other.box.x1
        if texts:
            return " ".join(texts), boxes
        return "", []

    # Stacked cell: directly underneath, horizontally overlapping the label.
    for other in horiz[index + 1: index + 4]:
        ob = other.box
        gap = ob.y0 - lb.y1
        if gap < -label_h or gap > label_h * 3.5:
            break
        overlap = min(lb.x1, ob.x1) - max(lb.x0, ob.x0)
        if overlap <= 0 or overlap < min(label_h, ob.x1 - ob.x0) * 0.3:
            continue
        value = clean_entity(other.text)
        if not value or TECHNICAL_LABEL.match(norm(value)):
            return "", []
        return value, [w.box for w in other.words]
    return "", []


def line_segments(line: Line) -> list[tuple[str, Box]]:
    """Split a Tesseract line at large horizontal gaps (e.g. left header vs sheet no.)."""
    if line.rotation != 0 or not line.words:
        return [(line.text, line.box)]
    hs = sorted(max(1,w.box.y1-w.box.y0) for w in line.words)
    med = hs[len(hs)//2]
    gap_cut = max(60, med * 7)
    groups=[]; cur=[line.words[0]]
    for prev,w in zip(line.words,line.words[1:]):
        if w.box.x0 - prev.box.x1 > gap_cut:
            groups.append(cur); cur=[w]
        else:
            cur.append(w)
    groups.append(cur)
    return [(" ".join(w.text for w in g).strip(), union_boxes([w.box for w in g])) for g in groups]


def distinctive_aliases(entity: str) -> list[str]:
    ts = [t for t in toks(entity) if t not in GENERIC_TOKENS]
    out = [entity]
    # A four-letter root is still a brand ("Boyd", "Flos", "Gubi"). Guarded by
    # the ordinary-English list so this cannot reach into prose.
    if len(ts) == 1 and len(ts[0]) >= 4 and ts[0] not in COMMON_WORDS:
        out.append(ts[0])
    elif len(ts) >= 2:
        short = " ".join(ts)
        if len(short) >= 5:
            out.append(short)
    return list(dict.fromkeys(out))

# ----------------------------- OCR ------------------------------------

def render_page(page, dpi: int) -> Image.Image:
    return page.render(scale=dpi/72.0).to_pil().convert("RGB")


def unrotate_box(b: Box, rotation: int, ow: int, oh: int) -> Box:
    if rotation == 0:
        return b
    if rotation == 90:   # OCR image = original rotated clockwise 90
        return Box(b.y0, oh-b.x1, b.y1, oh-b.x0)
    if rotation == 270:  # OCR image = original rotated clockwise 270
        return Box(ow-b.y1, b.x0, ow-b.y0, b.x1)
    raise ValueError(rotation)


def ocr_words(image: Image.Image, vertical: bool = True) -> list[Word]:
    rotations = [0, 90, 270] if vertical else [0]
    ow, oh = image.size
    found: list[Word] = []
    for rot in rotations:
        img = image if rot == 0 else image.rotate(-rot, expand=True)
        d = pytesseract.image_to_data(img, output_type=Output.DICT, config="--psm 11")
        for i, raw in enumerate(d["text"]):
            text = (raw or "").strip()
            if not text:
                continue
            try: conf = float(d["conf"][i])
            except Exception: conf = -1
            if conf < 18:
                continue
            x,y,w,h = (int(d[k][i]) for k in ("left","top","width","height"))
            b = unrotate_box(Box(x,y,x+w,y+h), rot, ow, oh).clamp(ow,oh)
            key = (rot, d["block_num"][i], d["par_num"][i], d["line_num"][i])
            found.append(Word(text,b,conf,rot,key))

    # A second page-segmentation mode over the upright page. "--psm 11" reads
    # sparse text well, which is what a schedule table mostly is, but it and
    # the default full-page mode disagree about which blocks exist at all - a
    # wordmark beside an icon is read by one and not seen by the other. This is
    # not a refinement: a word no mode extracts is absent from every later
    # pass, and nothing downstream can remove what was never read.
    try:
        d = pytesseract.image_to_data(image, output_type=Output.DICT)
        for i, raw in enumerate(d["text"]):
            text = (raw or "").strip()
            if not text:
                continue
            try: conf = float(d["conf"][i])
            except Exception: conf = -1
            if conf < 18:
                continue
            x,y,w,h = (int(d[k][i]) for k in ("left","top","width","height"))
            b = Box(x,y,x+w,y+h).clamp(ow,oh)
            key = (600, d["block_num"][i], d["par_num"][i], d["line_num"][i])
            found.append(Word(text,b,conf,0,key))
    except Exception:
        pass

    # Fourth pass: text knocked out of dark panels, which the three rotations
    # above never see because layout analysis discards the block.
    try:
        found.extend(ocr_reversed_panels(image))
    except Exception:
        pass

    # Fifth pass: pale text, which is absent from the passes above rather than
    # misread by them.
    try:
        found.extend(ocr_faint_text(image))
    except Exception:
        pass

    # Deduplicate same OCR word from multiple orientations.
    kept: list[Word] = []
    for w in sorted(found, key=lambda z: -z.conf):
        dup = False
        for k in kept:
            if norm(w.text) != norm(k.text):
                continue
            ix0,iy0=max(w.box.x0,k.box.x0),max(w.box.y0,k.box.y0)
            ix1,iy1=min(w.box.x1,k.box.x1),min(w.box.y1,k.box.y1)
            inter=max(0,ix1-ix0)*max(0,iy1-iy0)
            if inter/max(1,min(w.box.area,k.box.area)) > .72:
                dup=True; break
        if not dup:
            kept.append(w)
    return kept



# ---- reversed-out panels (adapted from CLASSIFYING_v3) ----------------
# A wordmark knocked out of a dark header bar is not misread by Tesseract - page
# layout analysis discards the block before recognition, so the mark is absent
# from the word list rather than wrong in it. No matcher can find what was never
# extracted. Cropped and read on its own, with polarity inverted, the same
# engine gets it right.
#
# Coordinates here are pixels on the rendered page, so all of v3's point
# conversion is dropped.

REVERSED_GRID_WIDTH = 200
REVERSED_DARK = 140
#: How far above a panel's own fill a pixel must sit to count as ink on it.
#: Relative, not absolute: makers set their marks in gold and bronze as often as
#: in white, and a fixed cut-off tuned for white declares the bar empty.
REVERSED_INK_MARGIN = 55
LIGHT_THRESHOLD = 95
REVERSED_MIN_AREA = 0.0012
REVERSED_MAX_AREA = 0.60
#: A panel is a filled rectangle; scattered ink from a dense drawing is not.
REVERSED_MIN_SOLIDITY = 0.62
#: Dark on average, or it is a product photograph on a pale ground.
REVERSED_MAX_MEAN = 150
#: ...and carrying something light, or it is a plain rule with nothing on it.
REVERSED_LIGHT_MIN = 0.004
REVERSED_LIGHT_MAX = 0.45
#: Sheets carry a header bar and a footer bar, not thirty.
REVERSED_MAX_PANELS = 6


def _grey_pixels(image: Image.Image) -> list[int]:
    if image.mode != "L":
        image = image.convert("L")
    return list(image.tobytes())


def _dark_components(mask: list[bool], gw: int, gh: int):
    """4-connected components over a coarse mask. Iterative: a full-page dark
    region recurses deeper than Python allows."""
    seen = [False] * len(mask)
    for start in range(len(mask)):
        if not mask[start] or seen[start]:
            continue
        seen[start] = True
        stack = [start]; cells = []
        while stack:
            index = stack.pop(); cells.append(index)
            y, x = divmod(index, gw)
            for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if 0 <= nx < gw and 0 <= ny < gh:
                    n = ny * gw + nx
                    if mask[n] and not seen[n]:
                        seen[n] = True; stack.append(n)
        yield cells


def find_reversed_panels(image: Image.Image) -> list[tuple[Box, float]]:
    """Solid dark panels that plausibly carry light-on-dark text.

    Returns (box in pixels, ink level) pairs.
    """
    grey = image.convert("L")
    try:
        gw = min(REVERSED_GRID_WIDTH, max(1, grey.width))
        gh = max(1, int(round(gw * grey.height / max(1, grey.width))))
        small = grey.resize((gw, gh), Image.Resampling.BILINEAR)
        mask = [v < REVERSED_DARK for v in _grey_pixels(small)]
        small.close()

        page_area = float(gw * gh)
        sx = grey.width / float(gw); sy = grey.height / float(gh)
        found: list[tuple[int, tuple[Box, float]]] = []

        for cells in _dark_components(mask, gw, gh):
            if len(cells) / page_area < REVERSED_MIN_AREA:
                continue
            xs = [c % gw for c in cells]; ys = [c // gw for c in cells]
            cx0, cx1 = min(xs), max(xs) + 1
            cy0, cy1 = min(ys), max(ys) + 1
            bbox_cells = (cx1 - cx0) * (cy1 - cy0)
            if bbox_cells / page_area > REVERSED_MAX_AREA:
                continue
            if len(cells) / float(bbox_cells) < REVERSED_MIN_SOLIDITY:
                continue
            px0, py0 = int(cx0 * sx), int(cy0 * sy)
            px1 = min(grey.width, int(cx1 * sx)); py1 = min(grey.height, int(cy1 * sy))
            if px1 - px0 < 8 or py1 - py0 < 8:
                continue
            crop = grey.crop((px0, py0, px1, py1))
            try:
                hist = crop.histogram()
                total = max(1, crop.width * crop.height)
                mean = sum(i * n for i, n in enumerate(hist)) / total
                # The fill is whatever tone the panel is mostly made of; its ink
                # is whatever sits clearly above that. A gold mark on black and a
                # white one on charcoal become the same measurement.
                fill = max(range(256), key=lambda v: hist[v])
                level = max(LIGHT_THRESHOLD, fill + REVERSED_INK_MARGIN)
                light = sum(hist[int(level):]) / total
            finally:
                crop.close()
            if mean > REVERSED_MAX_MEAN:
                continue
            if not (REVERSED_LIGHT_MIN <= light <= REVERSED_LIGHT_MAX):
                continue
            found.append((len(cells), (Box(px0, py0, px1, py1), level)))

        found.sort(key=lambda pair: -pair[0])
        return [panel for _, panel in found[:REVERSED_MAX_PANELS]]
    finally:
        grey.close()


def ocr_reversed_panels(image: Image.Image) -> list[Word]:
    """Crop each dark panel, invert it, and read it on its own."""
    out: list[Word] = []
    for i, (box, level) in enumerate(find_reversed_panels(image)):
        crop = image.crop((box.x0, box.y0, box.x1, box.y1)).convert("L")
        try:
            # Inside a panel the ink is the light pixels, so threshold at the
            # panel's own level and invert before recognition.
            binary = crop.point(lambda v, lv=level: 0 if v >= lv else 255)
            if binary.width < 16 or binary.height < 16:
                continue
            scale = max(1, int(round(48 / max(1, binary.height))))
            if scale > 1:
                binary = binary.resize((binary.width * scale, binary.height * scale),
                                       Image.Resampling.LANCZOS)
            d = pytesseract.image_to_data(binary, output_type=Output.DICT, config="--psm 11")
        except Exception:
            continue
        finally:
            crop.close()
        for j, raw in enumerate(d["text"]):
            text = (raw or "").strip()
            if not text:
                continue
            try: conf = float(d["conf"][j])
            except Exception: conf = -1
            if conf < 30:
                continue
            x, y, ww, hh = (int(d[k][j]) for k in ("left", "top", "width", "height"))
            b = Box(box.x0 + x // scale, box.y0 + y // scale,
                    box.x0 + (x + ww) // scale, box.y0 + (y + hh) // scale)
            # A distinct region id so build_lines does not merge panel text into
            # the body lines that surround the bar.
            out.append(Word(text, b, conf, 0, (700 + i, d["block_num"][j],
                                               d["par_num"][j], d["line_num"][j])))
    return out



def ocr_faint_text(image: Image.Image) -> list[Word]:
    """Read pale text that ordinary OCR reports as absent.

    A logo set in light grey - and a letter-spaced one especially - carries too
    little contrast for Tesseract to segment, so it does not come back wrong, it
    does not come back at all. "ABSOLUTE PROCUREMENT" printed as the largest
    thing on a title page was invisible to every pass and survived into the
    delivered file.

    Stretching the contrast and thresholding hard makes pale ink black. Ordinary
    black text is read again too and simply deduplicates against the first pass.
    """
    grey = ImageOps.autocontrast(image.convert("L"), cutoff=1)
    binary = grey.point(lambda v: 0 if v < 225 else 255)
    try:
        d = pytesseract.image_to_data(binary, output_type=Output.DICT, config="--psm 11")
    except Exception:
        return []
    finally:
        grey.close()

    out: list[Word] = []
    for i, raw in enumerate(d["text"]):
        text = (raw or "").strip()
        if not text:
            continue
        try: conf = float(d["conf"][i])
        except Exception: conf = -1
        if conf < 30:
            continue
        x, y, ww, hh = (int(d[k][i]) for k in ("left", "top", "width", "height"))
        out.append(Word(text, Box(x, y, x + ww, y + hh), conf, 0,
                        (800, d["block_num"][i], d["par_num"][i], d["line_num"][i])))
    return out


def build_lines(words: list[Word]) -> list[Line]:
    groups: dict[tuple,list[Word]] = {}
    for w in words:
        groups.setdefault(w.line_key, []).append(w)
    # Reading order depends on the rotation the words were found at. Sorting a
    # rotated line by x puts a side-margin wordmark back to front - "DLR GROUP"
    # becomes "GROUP DLR" - and every exact match against it then fails.
    def order(rotation):
        if rotation == 90:
            return lambda z: (-z.box.y0, z.box.x0)
        if rotation == 270:
            return lambda z: (z.box.y0, z.box.x0)
        return lambda z: (z.box.x0, z.box.y0)

    lines = [Line(sorted(ws, key=order(ws[0].rotation))) for ws in groups.values() if ws]
    return sorted(lines,key=lambda l:(l.rotation,l.box.y0,l.box.x0))


def word_spans(line: Line):
    pos=0
    for i,w in enumerate(line.words):
        if i: pos += 1
        s=pos; pos += len(w.text)
        yield s,pos,w


def boxes_for_span(line: Line, start: int, end: int) -> list[Box]:
    return [w.box for s,e,w in word_spans(line) if e>start and s<end]


def boxes_for_phrase(words: list[Word], phrase: str) -> list[Box]:
    target=toks(phrase)
    if not target: return []
    flat=[]
    for i,w in enumerate(words):
        for t in toks(w.text): flat.append((t,i))
    vals=[t for t,_ in flat]
    for i in range(len(vals)-len(target)+1):
        if vals[i:i+len(target)] == target:
            idx=sorted({flat[j][1] for j in range(i,i+len(target))})
            return [words[j].box for j in idx]
    return []


def extract_after_label(line: Line, label: str) -> tuple[str,list[Box]]:
    """Take only the spatially adjacent value after a horizontal label."""
    if line.rotation != 0:
        return "",[]
    label_tokens=toks(label)
    flat=[]
    for i,w in enumerate(line.words):
        for t in toks(w.text): flat.append((t,i))
    vals=[t for t,_ in flat]
    end_word=None
    for i in range(len(vals)-len(label_tokens)+1):
        if vals[i:i+len(label_tokens)] == label_tokens:
            end_word=flat[i+len(label_tokens)-1][1]
            break
    if end_word is None: return "",[]
    chosen=[]
    prev=line.words[end_word].box.x1
    median_h=sorted([max(1,w.box.y1-w.box.y0) for w in line.words])[len(line.words)//2]
    max_gap=max(28,int(median_h*4))
    for w in line.words[end_word+1:end_word+10]:
        gap=w.box.x0-prev
        if gap > (max_gap*2 if not chosen else max_gap): break
        if chosen and TECHNICAL_LABEL.match(norm(w.text)): break
        chosen.append(w); prev=w.box.x1
    return clean_entity(" ".join(w.text for w in chosen)), [w.box for w in chosen]

# ------------------- semantic regions: value vs specification -----------

_MONTHS = {"january","february","march","april","may","june","july","august",
           "september","october","november","december"}

_DIMENSION_RE = re.compile(r"""(?ix)
    \d+(?:[./]\d+)?\s*(?:"|''|in\b|inch|inches|'|ft\b|feet|mm\b|cm\b|
    w\b|h\b|d\b|dia\b|diam\b|lbs?\b|kg\b|k\b|w\b)""")


def is_spec_text(text: str) -> bool:
    """Is this printed row specification content the factory quotes from?

    Descriptions, dimension strings, finish call-outs and installation notes
    are the reason the package exists. They are never a party's identity, so
    nothing inside them may be widened into and only a literal contact detail
    may be removed from them.

    The test is about the shape of the writing, not about any document: spec
    text carries units and technical vocabulary and is written in sentences,
    whereas an identity is a short, capitalised noun phrase.
    """
    t = (text or "").strip()
    if not t:
        return False
    words = toks(t)
    if not words:
        return False
    # A street address is identity wherever it is printed. It also reads as a
    # dimension - "950 W Mesquite Blvd" is a number followed by a W - so it has
    # to be settled before the unit test, or postal addresses stop being
    # redacted at all.
    if looks_like_address_line(t) or SUITE_RE.search(t) or has_spelled_state_zip(t):
        return False
    if EMAIL_RE.search(t) or URL_RE.search(t):
        return False
    if _DIMENSION_RE.search(t):
        return True
    technical = sum(1 for w in words if w in TECHNICAL_VOCAB or w in FINISH_MATERIAL_VOCAB)
    # Two technical words, not one: a maker called "<Name> Lighting" is half
    # technical by that count, and calling it a description would protect the
    # very thing that has to go.
    if technical >= 2 and technical / len(words) >= 0.34:
        return True
    # Sentence-style prose: lower-case function words carrying the line.
    lower = sum(1 for w in re.findall(r"[A-Za-z]{2,}", t) if w[0].islower())
    if len(words) >= 6 and lower >= max(3, len(words) * 0.4):
        return True
    return bool(_PROSE_ONLY_WORDS & set(words))


def spec_regions(lines: list["Line"]) -> list["Box"]:
    """Boxes of every printed *cell* that reads as specification content.

    Per cell, not per row. A spec sheet prints the description beside the
    vendor's contact details on the same line, so judging a whole OCR line
    spec-or-not lets a description in one column vouch for a rep's name in
    another - which is how a contact block came to be left standing next to an
    item description it has nothing to do with.
    """
    out = []
    for line in lines:
        if line.rotation != 0:
            continue
        segments = line_segments(line)
        for text, box in (segments or [(line.text, line.box)]):
            if is_spec_text(text):
                out.append(box)
    return out


def _inside_spec(box: "Box", regions: list["Box"], share: float = 1.0) -> bool:
    """Does this box sit in specification content, taking up `share` of it?

    `share` is what separates the two things a box inside a description can be.
    A narrow box is removing a firm named in a sentence - "all quantities
    provided by Pierre & Co" - and the sentence survives it. A wide one is
    swallowing the description itself, which is the thing the factory quotes
    from. Only the second is refused.
    """
    for r in regions:
        ox = min(box.x1, r.x1) - max(box.x0, r.x0)
        oy = min(box.y1, r.y1) - max(box.y0, r.y0)
        if ox > 0 and oy > 0:
            area = max(1, (box.x1 - box.x0) * (box.y1 - box.y0))
            if (ox * oy) / area < 0.6:
                continue
            width = max(1, r.x1 - r.x0)
            if (box.x1 - box.x0) / width >= share:
                return True
    return False


# Categories that are identity by their own evidence, not by a guess about
# which cell they sit in, and so are never withheld to protect a description.
# --------------------------------------------------------------------------
# What kind of printed row is this, and what in it may be removed?
#
# Every pass in this file used to answer that question for itself, in its own
# words, and they disagreed. The block pass decided a note was vendor details;
# the growth pass decided a sentence was a name that had been broken up; the
# sweep decided an instruction was an organisation. Each was patched where it
# showed, and each kept its own private idea of what a row is.
#
# So the question is asked once, here, and every pass obeys the answer. That is
# the difference between a rule and a patch: a new document cannot present a
# shape that some passes understand and others do not.
# --------------------------------------------------------------------------

ROW_SENTENCE = "sentence"       # an instruction, note or description
ROW_ADDRESS = "address"         # a postal address
ROW_CODE = "code"               # catalogue number, dimension, technical value
ROW_CELL = "cell"               # a short cell: a name, a label, a place


def classify_row(text: str) -> str:
    """What the document is doing with this row."""
    t = (text or "").strip()
    if not t:
        return ROW_CELL
    if looks_like_address_line(t):
        return ROW_ADDRESS
    if reads_as_sentence(t):
        return ROW_SENTENCE
    if is_spec_text(t):
        return ROW_CODE
    return ROW_CELL


# Where each pass's finding comes from. The distinction that matters is between
# evidence the document itself supplies and an inference drawn from the words.
# A postcode or street matched by pattern is evidence the document supplies,
# in the same class as an email address or a telephone number. Painting a whole
# row because nothing else explained it is a guess. Those are different kinds
# of finding and the row policy has to tell them apart, so the span scans file
# under their own prefix.
_PROVENANCE_CONTACT = ("regex:", "contact-fragment:", "address-span:")
_PROVENANCE_CORROBORATED = ("entity:", "gazetteer:", "wordmark set at",
                            "masthead mark", "repeated mark", "mark carried across",
                            "lettering in a title block")
_PROVENANCE_LABELLED = ("field:", "address-field:", "address:", "address-row:",
                        "address-rotated:", "address-continuation:", "under '")
_PROVENANCE_INFERRED = ("unprotected identity", "whole value", "whole identity block")


def _provenance(reason: str) -> str:
    for group, name in ((_PROVENANCE_CONTACT, "contact"),
                        (_PROVENANCE_CORROBORATED, "corroborated"),
                        (_PROVENANCE_LABELLED, "labelled"),
                        (_PROVENANCE_INFERRED, "inferred")):
        if reason.startswith(group):
            return name
    return "inferred"


#: What each kind of row will give up.
_ROW_POLICY = {
    # A sentence yields a contact detail, or a name the document corroborated
    # somewhere else - on a logo, in a title block, beside a label. It never
    # yields to a guess, and never gives up more than the name itself: the
    # words around it are the instruction, and the factory works to them.
    ROW_SENTENCE: {"contact", "corroborated"},
    # A description or a technical value is why the package was sent. Only a
    # literal contact detail is identity wherever it is printed.
    ROW_CODE: {"contact", "corroborated"},
    ROW_ADDRESS: {"contact", "corroborated", "labelled", "inferred"},
    ROW_CELL: {"contact", "corroborated", "labelled", "inferred"},
}


def enforce_row_policy(cands: list["Candidate"], lines: list["Line"]) -> list["Candidate"]:
    """Hold every finding to what the row it landed in is willing to give up."""
    # Per cell, not per printed row. A schedule table prints an instruction
    # beside a vendor's name on the same row, and judging the row as a whole
    # lets the instruction in column three speak for the name in column one -
    # which withdrew the vendor block entirely.
    kinds = []
    for line in lines:
        for text, box in (line_segments(line) or [(line.text, line.box)]):
            kinds.append((box, classify_row(text)))
    if not kinds:
        return cands

    kept = []
    for c in cands:
        allowed = None
        for box, kind in kinds:
            ox = min(c.box.x1, box.x1) - max(c.box.x0, box.x0)
            oy = min(c.box.y1, box.y1) - max(c.box.y0, box.y0)
            if ox > 0 and oy > 0:
                area = max(1, (c.box.x1 - c.box.x0) * (c.box.y1 - c.box.y0))
                if (ox * oy) / area >= 0.5:
                    allowed = _ROW_POLICY[kind]
                    break
        if allowed is None or _provenance(c.reason) in allowed:
            kept.append(c)
    return kept


# --------------------------------------------------------------------------
# Semantic judgement
#
# Whether a phrase names a party is a question about meaning, and meaning is
# not something a word list can hold. Lists were tried here and each one failed
# the same way: "manufacturer" is a role in one line and part of a maker's name
# in another, and no list knows which. So the question is put to a language
# model running locally, with the line the phrase was printed in as context.
#
# The division of labour matters. The document's own structure - a label, a
# column heading, a logo set three times the body size - is *evidence*, and the
# model does not overrule it: asked about a bare wordmark with no context, a
# model reasonably says it cannot tell, while the typography already settled
# it. The model is asked where the risk is over-redaction: a phrase inferred
# from the words alone, or anything proposed inside a sentence, which is where
# instructions live.
#
# If no model is reachable the deterministic rules stand on their own and the
# report says so. Nothing here requires the model to be present.
# --------------------------------------------------------------------------

# Chosen by measurement, on 54 invented cases built to separate a party from a
# role and a name from a description. Both this and the 14B answered all 54
# correctly when asked one question at a time; this one is half the size, which
# matters on a laptop already doing OCR and image work. Apache 2.0, verified
# from the licence shipped with the weights - a genuinely open licence with a
# patent grant and no restriction on use, which rules out the models that ship
# under bespoke terms for a tool that handles other people's confidential work.
SEMANTIC_MODEL = "qwen2.5:7b"
SEMANTIC_URL = "http://localhost:11434/api/chat"
# One question per request. Packing several into one prompt is far faster and
# measurably wrong: asked 54 judgements six at a time this model scored 74%,
# and one at a time it scored 100% on the same cases. The errors batching
# produces are not random - it loses track of which answer belongs to which
# item, so role words come back marked as identity and real firms come back
# marked ordinary. Speed here is bought with the only thing that matters.
SEMANTIC_BATCH = 1

_SEMANTIC_SYSTEM = """You check proposed redactions on lighting specification documents that are sent to overseas factories. The factory must still be able to read the specification; the client's identity must not survive.

For each numbered item you get a PHRASE and the LINE it was printed in.
Decide whether the PHRASE is IDENTITY - something that identifies who is involved:
- a named company, brand, manufacturer, vendor, design firm or supplier
- a person's name
- a postal address, or any part of one (street, city, state, postcode)
- a telephone number, email address or web address

It is NOT identity when it is:
- a role or job title: manufacturer, vendor, designer, purchasing agent, contractor, architect
- a product description, dimension, finish, material, wattage, colour temperature
- a catalogue, item or model number
- an instruction, requirement or note, even one that mentions a role
- a generic document name: specifications, preamble, drawings, contract documents
- ordinary English naming no one in particular

Reply with JSON only, one key per item number:
{"1": true, "2": false, ...}"""


class SemanticJudge:
    """Asks a local language model whether a phrase names a party."""

    def __init__(self, model: str = SEMANTIC_MODEL, url: str = SEMANTIC_URL,
                 enabled: bool = True, timeout: int = 300):
        self.model, self.url, self.timeout = model, url, timeout
        self.enabled = enabled
        self.cache: dict[tuple[str, str], bool] = {}
        self.available: bool | None = None
        self.calls = 0
        self.failures = 0

    def _post(self, payload: dict):
        data = json.dumps(payload).encode()
        req = urllib.request.Request(self.url, data,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as fh:
            return json.load(fh)

    def check(self) -> bool:
        """Is a model actually reachable? Asked once."""
        if not self.enabled:
            self.available = False
        if self.available is None:
            try:
                self._post({"model": self.model, "stream": False,
                            "options": {"num_predict": 1},
                            "messages": [{"role": "user", "content": "ok"}]})
                self.available = True
            except Exception:
                self.available = False
        return self.available

    def judge(self, items: list[tuple[str, str]]) -> dict[tuple[str, str], bool]:
        """Map each (phrase, line) to whether it identifies a party.

        Anything the model cannot answer is reported as identity, so a failure
        to reach it leaves a redaction in place rather than removing one.
        """
        out: dict[tuple[str, str], bool] = {}
        pending = []
        for key in items:
            if key in self.cache:
                out[key] = self.cache[key]
            elif key not in pending:
                pending.append(key)
        if not pending or not self.check():
            for key in pending:
                out[key] = True
            return out

        for start in range(0, len(pending), SEMANTIC_BATCH):
            chunk = pending[start:start + SEMANTIC_BATCH]
            user = "\n".join(
                f"{i + 1}. PHRASE: {phrase}\n   LINE: {line}"
                for i, (phrase, line) in enumerate(chunk))
            try:
                reply = self._post({
                    "model": self.model, "stream": False, "format": "json",
                    "options": {"temperature": 0},
                    "messages": [{"role": "system", "content": _SEMANTIC_SYSTEM},
                                 {"role": "user", "content": user}]})
                answer = json.loads(reply["message"]["content"])
                self.calls += 1
            except Exception:
                self.failures += 1
                answer = {}
            for i, key in enumerate(chunk):
                value = answer.get(str(i + 1))
                verdict = True if value is None else bool(value)
                self.cache[key] = verdict
                out[key] = verdict
        return out


def line_context(box: "Box", lines: list["Line"]) -> str:
    """The printed line a box sits in, as the model's context."""
    best, best_overlap = "", 0
    for line in lines:
        lb = line.box
        ox = min(box.x1, lb.x1) - max(box.x0, lb.x0)
        oy = min(box.y1, lb.y1) - max(box.y0, lb.y0)
        if ox > 0 and oy > 0 and ox * oy > best_overlap:
            best, best_overlap = line.text.strip(), ox * oy
    return best


def _phrase_of(c: "Candidate") -> str:
    """The text a candidate is about, taken out of its reason."""
    reason = c.reason
    for marker in (": ", ":"):
        if marker in reason:
            return reason.split(marker, 1)[1].strip()
    return reason.strip()


def apply_semantic_judgement(cands: list["Candidate"], lines: list["Line"],
                             judge: "SemanticJudge") -> tuple[list["Candidate"], list[str]]:
    """Drop findings a language model says name nobody.

    Only findings that are at risk of over-redaction are put to the model: one
    inferred from the words alone, or any proposal inside a sentence. A value
    the document labelled, a column it headed, a mark it set as a logo, and a
    literal contact detail are evidence, and are kept without asking.
    """
    if not cands:
        return cands, []

    at_risk, keys = [], []
    for c in cands:
        provenance = _provenance(c.reason)
        # Only a finding inferred from the words is put to the model. A name
        # the document corroborated - on a logo, under a column heading,
        # beside a label - is that party's name wherever it is printed,
        # including inside a sentence, and the model does not get to overrule
        # the document about it. Asking anyway cost eight pages: shown "dlr
        # group" in lower case with a sentence around it, the model said no,
        # and a firm the title block had already identified went back onto the
        # page.
        if provenance != "inferred":
            continue
        context = line_context(c.box, lines)
        phrase = _phrase_of(c)
        if not phrase or len(phrase) > 120:
            continue
        # Two independent tests must agree before a redaction is withdrawn.
        # The model alone withdrew CARPYEN, a maker, and the project name -
        # asked about a bare token with little context it can decide either
        # way, and every such decision puts something back on the page. So it
        # may only withdraw a phrase that is *also* ordinary English by the
        # word-list test: "manufacturer" and "attic stock" qualify, a coined
        # name never does.
        if not is_ordinary_language(phrase):
            continue
        # The project's own name is removed by policy, whatever it is made of.
        if c.category == "project_name":
            continue
        at_risk.append(c)
        keys.append((phrase, context or phrase))

    if not at_risk:
        return cands, []

    verdicts = judge.judge(keys)
    dropped, notes = set(), []
    for c, key in zip(at_risk, keys):
        if verdicts.get(key, True) is False:
            dropped.add(id(c))
            notes.append(f"kept as ordinary language: {key[0][:48]}")
    if not dropped:
        return cands, notes
    return [c for c in cands if id(c) not in dropped], notes


_HARD_CATEGORIES = {"email", "phone", "source_website", "address"}

# Reasons produced by passes that infer an identity rather than being told one:
# the default-deny sweep, and the pass that grows a hit out to its whole value.
# These are the two that can eat an item description, so these are the two the
# specification is protected from.
_GUESS_PROVENANCE = ("unprotected identity", "whole value", "whole identity block")


def protect_specification(cands: list["Candidate"], lines: list["Line"]) -> list["Candidate"]:
    """Drop identity guesses that landed inside specification content.

    A brand name and a product description are made of the same letters; what
    separates them is which cell they were printed in. A guess that has strayed
    into a description is removing the very thing the factory was sent the
    package to read, so it is refused there - while an email address or a
    telephone number, which is identity wherever it appears, is not.
    """
    regions = spec_regions(lines)
    if not regions:
        return cands
    kept = []
    for c in cands:
        # Only guesses are refused here. A value the document labelled, headed a
        # column with, or named in a sentence is evidence, and the vocabulary
        # test does not get to overrule it - a rep called Stone reads as a
        # finish, and a maker called "<Name> Lighting" reads as half technical,
        # so protecting those would turn the description into a hiding place.
        if not c.reason.startswith(_GUESS_PROVENANCE):
            kept.append(c)
            continue
        if _inside_spec(c.box, regions, share=0.4):
            continue
        kept.append(c)
    return kept


def label_value_boxes(line: "Line", label: str) -> tuple[str, list["Box"]]:
    """Every word of a labelled field's value, to the end of its cell.

    The unit that has to disappear is the *value*, not the words in it that
    happened to be recognised. Redacting recognised words leaves

        ADDRESS: Mesquite, NV 89027   ->   ADDRESS: |||||||||| NV 89027

    which still says where the company is. So the span runs from the end of the
    label to whatever starts the next cell - the following label on the row, or
    a horizontal gap wide enough to be a column break - and everything in
    between goes, recognised or not. The label itself stays: it is the
    document's structure, and the factory reads the form by it.
    """
    if line.rotation != 0 or not line.words:
        return "", []
    label_tokens = toks(label)
    flat = []
    for i, wd in enumerate(line.words):
        for t in toks(wd.text):
            flat.append((t, i))
    vals = [t for t, _ in flat]
    end_word = None
    for i in range(len(vals) - len(label_tokens) + 1):
        if vals[i:i + len(label_tokens)] == label_tokens:
            end_word = flat[i + len(label_tokens) - 1][1]
            break
    if end_word is None:
        return "", []

    heights = sorted(max(1, wd.box.y1 - wd.box.y0) for wd in line.words)
    median_h = heights[len(heights) // 2]
    column_gap = max(32, int(median_h * 5))

    chosen = []
    prev = line.words[end_word].box.x1
    for wd in line.words[end_word + 1:]:
        if wd.box.x0 - prev > column_gap:
            break                      # the next cell along
        if _is_bare_label(wd.text) or TECHNICAL_LABEL.match(norm(wd.text)):
            break                      # the next field's label
        chosen.append(wd)
        prev = wd.box.x1
    if not chosen:
        return "", []
    return clean_entity(" ".join(wd.text for wd in chosen)), [wd.box for wd in chosen]


_POSTAL_FRAGMENT_RE = re.compile(r"\A\d{5}(?:-\d{0,4})?\Z")


def is_code_value(text: str) -> bool:
    """Is this a catalogue, item or sheet code rather than anybody's name?

    Bare labels take their value from the neighbouring cell, and on a dense
    sheet the neighbour is sometimes the item column - "HOTEL :" picking up
    "CD-500-LT". No party is called that, and the code is exactly what the
    factory quotes against, so it is refused as a value for every field.
    """
    t = (text or "").strip()
    if not t:
        return False
    if _MODEL_NUMBER_RE.match(t):
        return True
    parts = t.split()
    if len(parts) <= 2 and any(ch.isdigit() for ch in t) and \
            all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/.#]*", p) for p in parts):
        return True
    return False


def worth_learning(value: str) -> bool:
    """Reject the things a form yields that are not anybody's name."""
    n = norm(value)
    if not n:
        return False
    words = toks(value)
    if not words:
        return False
    if all(w in _MONTHS for w in words):
        return False
    if is_spec_text(value):
        return False
    if len(words) == 1 and (words[0] in TECHNICAL_VOCAB or len(words[0]) <= 3):
        return False
    # A role is not a name. "Manufacturer", "vendor", "designer" name the part
    # somebody plays, and learning one means hunting that word through every
    # sentence that gives an instruction about them.
    if n in _ALL_FIELD_LABELS or n in _BLOCK_LABELS:
        return False
    return True


# ------------------------ document learning ----------------------------

def plausible_repeated_identity(text: str) -> bool:
    """A string repeating in the running header/footer that reads as an identity."""
    n = norm(text)
    if not n or GENERIC_HEADER.match(n) or TECHNICAL_LABEL.match(n):
        return False
    if not worth_learning(text):
        return False
    if len(toks(text)) > 10:
        return False
    return reads_as_identity(text, positional=True)


#: Words a file name wraps around the project it names.
_FILENAME_NOISE = {
    "rfq", "rfp", "bid", "bids", "package", "quote", "quotation", "request",
    "spec", "specs", "specification", "specifications", "lighting", "light",
    "decorative", "custom", "final", "draft", "rev", "revised", "revision",
    "copy", "updated", "new", "old", "pdf", "issue", "issued", "for", "and",
    "the", "of", "to", "list", "schedule", "sheet", "form", "ffe", "guestroom",
    "model", "room", "public", "space", "area", "areas", "project",
}


def project_name_from_filename(pdf_path, page_cache) -> set[str]:
    """The project a document is named after, when the sheets bear it out.

    A package is named for its project - and the project's name is then set as
    a device on the cover, where no rule that reads words can reach it. Taking
    the name from the file is not a guess about any company: it is what this
    document calls itself, and it is only kept when the pages actually print it.
    """
    stem = re.sub(r"[_\-]+", " ", Path(pdf_path).stem)
    stem = re.sub(r"\([^)]*\)", " ", stem)
    stem = re.sub(r"\b\d[\d.\-/]*\b", " ", stem)
    words = [t for t in toks(stem)
             if t not in _FILENAME_NOISE and t not in TECHNICAL_VOCAB
             and t not in HEADER_LABELS and t not in GENERIC_TOKENS
             and len(t) >= 3]
    if not words:
        return set()
    name = " ".join(words)
    if len(norm(name)) < 5:
        return set()
    # Only if the sheets themselves print it.
    for image, ws, lines in page_cache:
        every = [wd for l in lines for wd in l.words]
        if match_ladder(every, lines, name):
            return {name}
    return set()


def learn_document(page_cache):
    learned={k:set() for k in ("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity")}
    # A mark struck in the same place at the head of every sheet, which no
    # single page can recognise as anything but a large word. The regions are
    # painted directly; the words join what the document knows, so that the
    # same name is taken wherever else it is printed.
    _regions,_marks = repeated_wordmarks(page_cache)
    learned["wordmark_regions"]=_regions
    learned["manufacturer_brand"] |= _marks

    # A firm names itself in its own web and mail addresses. That name then
    # belongs to it everywhere on the sheet, including where it is drawn as a
    # mark that no reader can make sense of.
    learned["design_firm"] |= domain_identities(page_cache)
    top_count: dict[str,int]={}; bot_count: dict[str,int]={}
    total=len(page_cache)

    for image,words,lines in page_cache:
        h=image.height
        horiz=[l for l in lines if l.rotation==0]
        for line_index,line in enumerate(horiz):
            nt=norm(line.text)
            for category,labels in FIELD_LABELS.items():
                for label in labels:
                    nl=norm(label)
                    if ((label_matches(line.text, label) or label_only(line.text, label))
                        and word_is_used_as_label(horiz, line_index)):
                        if label_matches(line.text, label):
                            value,_=extract_after_label(line,label)
                        else:
                            value,_=value_for_bare_label(horiz, line_index)
                        value = trim_identity(value)
                        if (useful_entity(value) and not TECHNICAL_LABEL.match(norm(value))
                                and not is_placeholder_value(value) and worth_learning(value)
                                and not is_code_value(value)
                                and (category == "project_name" or reads_as_identity(value))):
                            learned[category].add(value)
                        break

            # Explicit address fields. The label itself can remain; the full value must go.
            for label in ADDRESS_LABELS:
                if ((label_matches(line.text, label) or label_only(line.text, label))
                        and word_is_used_as_label(horiz, line_index)):
                    if label_matches(line.text, label):
                        value,_ = extract_after_label(line, label)
                    else:
                        value,_ = value_for_bare_label(horiz, line_index, multi=True)
                    if value:
                        learned["address"].add(value)
                    break

            # Standalone postal-address lines (e.g. design-firm header/footer addresses).
            if looks_like_address_line(line.text):
                learned["address"].add(re.sub(r"\s+", " ", line.text).strip())

        # A mark identified by its typography on one page is that maker's name
        # on every page. The wordmark pass is per page and depends on how the
        # logo happens to be set there - smaller in a running header, read with
        # less confidence over a busy image - so on its own it clears the logo
        # from some pages and leaves it on others. Learning the text makes the
        # ordinary matching passes hunt it across the whole document.
        for cand in oversized_wordmarks(image, lines):
            mark = clean_entity(cand.reason.partition(": ")[2])
            if mark and useful_entity(mark) and worth_learning(mark):
                learned["manufacturer_brand"].add(mark)

        # Wrapped prose cues for design/specifier firm.
        joined=[]
        for i,l in enumerate(horiz):
            joined.append(l.text)
            if i+1<len(horiz): joined.append(l.text+" "+horiz[i+1].text)
        for text in joined:
            for pat in DESIGN_CUES:
                for m in pat.finditer(text):
                    # Prose capture takes a span; trim spec words off the ends so
                    # "refer to VANTA STUDIO DRAWINGS" yields the firm, not the span.
                    v=trim_identity(clean_entity(m.group("org")))
                    if (3<=len(v)<=80 and reads_as_identity(v) and worth_learning(v)
                            and not is_ordinary_language(v)):
                        # A cue like "provided by X" is a grammatical guess, so
                        # it may not take a phrase that is only ordinary words -
                        # "per SEALANT GUIDELINES" yielded a firm called Sealant
                        # Guidelines, which was then painted out of every page.
                        learned["design_firm"].add(v)

        # Repeated top/bottom identities: project title, design firm name, footer brand, etc.
        # Split wide OCR lines first so "AC AUBURN PUBLIC SPACE     LT-03" becomes two segments.
        for l in horiz:
            for t,b in line_segments(l):
                t=re.sub(r"\s+"," ",t).strip()
                # Reject only what the digits actually make: a sheet/revision
                # token or a date. A blanket digit skip threw away any header
                # that happened to share a line with a sheet number.
                if re.fullmatch(r"(?i)[a-z]{0,4}[-. ]?\d{1,4}(?:\.\d+)?", t.strip()):
                    continue
                if re.search(r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", t) \
                        or re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", t):
                    continue
                if looks_like_address_line(t):
                    continue
                if not plausible_repeated_identity(t): continue
                if b.y0 < h*.16: top_count[t]=top_count.get(t,0)+1
                if b.y0 > h*.82: bot_count[t]=bot_count.get(t,0)+1

    threshold=max(2, math.ceil(total*.35))
    for table in (top_count,bot_count):
        for text,count in table.items():
            if count>=threshold:
                learned["repeated_identity"].add(text)

    # Last, because it needs every name the passes above worked out: wherever a
    # known identity turned up in a margin, mark that region so it is painted on
    # every sheet of that shape - including the ones where the reader made
    # nothing of the mark at all.
    learned["wordmark_regions"] |= identity_margin_regions(page_cache, learned)
    learned["wordmark_regions"] |= repeated_ink_marks(page_cache)
    return learned

# ----------------------- deterministic redaction -----------------------

def sane_box(b: Box, w: int, h: int, category: str) -> bool:
    if b.area <= 0: return False
    frac=b.area/(w*h)
    if category=="origin_block": return frac<=.07
    if frac>.035: return False
    bw=max(1,b.x1-b.x0); bh=max(1,b.y1-b.y0)
    # Prevent catastrophic tall/skinny bars from bad rotated OCR.
    if bh/bw>10 and bh>h*.14: return False
    if bw/bh>35 and bw>w*.65: return False
    return True


def split_line_boxes(boxes: list[Box], w: int, h: int, category: str) -> list[Box]:
    if not boxes: return []
    groups=[]
    for b in sorted(boxes,key=lambda z:(z.y0,z.x0)):
        put=False
        for g in groups:
            gh=max(1,g[0].y1-g[0].y0)
            if abs(g[0].y0-b.y0) < max(8,gh*1.3): g.append(b); put=True; break
        if not put: groups.append([b])
    out=[]
    for g in groups:
        u=union_boxes(g).pad(3).clamp(w,h)
        if sane_box(u,w,h,category): out.append(u)
    return out



#: Column headers whose entire block below is identity, whatever it says.
# Labels that appear *within* a vendor or contact block rather than ending it.
_BLOCK_CONTINUATION_LABELS = {
    "attn", "attention", "contact", "contact name", "rep", "sales rep",
    "representative", "phone", "tel", "telephone", "mobile", "cell", "fax",
    "direct", "office", "email", "e mail", "web", "website", "url", "address",
    "p", "t", "f", "e", "c", "o", "m", "d",
}

_BLOCK_LABELS = {
    "vendor", "manufacturer", "mfr", "mfg", "supplier", "source", "brand",
    "vendor rep contact", "manufacturer contact", "rep contact", "sales rep",
    "representative", "rep", "contact", "designer", "design firm", "architect",
    "specifier", "consultant", "prepared by", "submitted by", "distributor",
    "showroom", "agent", "purchasing agent", "vendor contact", "supplier contact",
}


def label_governed_block(horiz: list[Line], index: int, w: int, h: int) -> list[Candidate]:
    """Redact the block of cells a sensitive column header governs.

    This is what makes the tool work on a document it has never seen without
    anyone curating a name list first. A spec sheet does not only put
    "MANUFACTURER:" beside its value - it heads a column with it and stacks the
    maker, its street, its city and its postcode underneath:

        VENDOR                    VENDOR REP CONTACT
        URBAN ELECTRIC            CALI WRIGHT
        2130 N. HOBSON AVE.       843-723-8140
        NORTH CHARLESTON, SC      CALI.WRIGHT@URBANELECTRIC.COM
        29405-

    Every one of those cells is identity because of *where it sits*, and the
    document said so itself. Nothing here depends on recognising "Urban
    Electric" - the same rule removes a maker nobody has ever heard of, which is
    the case a name list can never cover, because a list is always written after
    the fact and the next package brings a new name.

    Growth stops at the next header, at a vertical gap, or at anything that
    reads as technical content, so a column of model numbers is never taken.
    """
    header = horiz[index]
    if norm(header.text) not in _BLOCK_LABELS:
        return []
    if not word_is_used_as_label(horiz, index):
        return []                          # a word in a sentence, not a heading

    hb = header.box
    height = max(1, hb.y1 - hb.y0)

    # The column runs from the header's left edge to whatever heads the next
    # column along, so a wide row never bleeds into its neighbour.
    right = None
    for other in horiz:
        ob = other.box
        if other is header or ob.x0 <= hb.x1:
            continue
        if abs(((ob.y0 + ob.y1) / 2) - ((hb.y0 + hb.y1) / 2)) <= height:
            right = ob.x0 - 4 if right is None else min(right, ob.x0 - 4)
    # If no neighbouring header was recognised, the column still ends
    # somewhere. Falling back to the page width let the block swallow the
    # description column beside it, which is the whole point of the document.
    if right is None:
        right = hb.x1 + height * 4
    # The left edge is bounded the same way, by whatever heads the column
    # before it, so the block never reaches back into the item-number column.
    left = None
    for other in horiz:
        ob = other.box
        if other is header or ob.x1 >= hb.x0:
            continue
        if abs(((ob.y0 + ob.y1) / 2) - ((hb.y0 + hb.y1) / 2)) <= height:
            left = ob.x1 + 4 if left is None else max(left, ob.x1 + 4)
    if left is None:
        left = hb.x0 - height // 2

    # Words below the header inside that column, regrouped into printed rows.
    below = [wd for line in horiz for wd in line.words
             if wd.box.y0 > hb.y1 - height * 0.5
             and left <= wd.box.x0 <= right]
    rows = visual_rows(below)
    rows.sort(key=lambda r: r.box.y0)

    out: list[Candidate] = []
    previous = hb
    first = True
    for row in rows:
        rb = row.box
        # A column header sits at the top of its column; the cells under it can
        # start well down the row, with empty space between. Measuring that
        # first drop by the height of the header's own text made the block end
        # before it began, so a vendor block two hundred pixels below its
        # heading was never touched. Later rows are part of a stack and are
        # held to the tighter gap.
        allowance = height * 14.0 if first else height * 3.0
        if rb.y0 - previous.y1 > allowance:
            break                                  # the block has ended
        first = False
        # Judge what kind of row this is from the *whole* printed row, before
        # narrowing to this column. A note that runs across the sheet enters
        # the column as three or four words, which reads like a cell; read
        # whole, it is plainly a sentence and plainly not vendor details.
        full_text = row.text.strip()
        if reads_as_sentence(full_text):
            break
        if re.search(r":\s*$", full_text) and norm(full_text) not in _BLOCK_CONTINUATION_LABELS:
            break                                  # a new section heading

        # Keep only the run of words that actually sits in this column. The
        # column headers are centred, so the next header's left edge is not
        # where the rule between the columns is - trusting it clipped the first
        # characters off every description line printed alongside. The gap
        # between the two columns is visible in the row itself, so cut there.
        row_words = sorted(row.words, key=lambda wd: wd.box.x0)
        clusters, current = [], [row_words[0]] if row_words else []
        for wd in row_words[1:]:
            if wd.box.x0 - current[-1].box.x1 > height:
                clusters.append(current)
                current = [wd]
            else:
                current.append(wd)
        if current:
            clusters.append(current)
        if not clusters:
            continue
        centre = (hb.x0 + hb.x1) / 2
        cluster = min(clusters, key=lambda cl: abs(
            ((cl[0].box.x0 + cl[-1].box.x1) / 2) - centre))
        rb = union_boxes([wd.box for wd in cluster])
        text = " ".join(wd.text for wd in cluster).strip()
        if not text:
            continue
        nt = norm(text)
        if nt in _BLOCK_LABELS:
            break                                  # the next column heading
        if nt in _BLOCK_CONTINUATION_LABELS:
            # A contact label *inside* the block introduces more of it -
            # "Attn:" above the rep, "P:" above the phone. Treating it as the
            # end of the block stopped the whole vendor stack at its first
            # label and left the firm and the email standing. The label itself
            # is structure and stays; what follows it is what goes.
            previous = rb
            continue
        if nt in _ALL_FIELD_LABELS or _is_bare_label(text):
            break                                  # a different section starts
        # A vendor block holds names, addresses and contact details. It never
        # holds a sentence, so anything that reads as one ends the block -
        # without this the block ran on into the notes below it and painted the
        # first words off every instruction there.
        if reads_as_sentence(text):
            break
        if TECHNICAL_LABEL.match(nt) or is_material_or_finish(text):
            break
        # Contact details belong to the block. A bare phone number is shaped
        # exactly like a catalogue number, so ask what it is before stopping.
        # Inside a block a contact header governs, a run of digits broken up by
        # dots or dashes is a telephone number, even when it is mistyped or
        # short - the surrounding cells have already said what this column is.
        digits = re.sub(r"\D", "", text)
        phone_shaped = (len(digits) >= 7 and len(digits) <= 15
                        and re.fullmatch(r"[-+().\s\d]+", text.strip()) is not None)
        contact = (EMAIL_RE.search(text) or URL_RE.search(text) or phone_shaped
                   or CONTACT_FRAGMENT_RE.search(text)
                   or any(valid_phone(m, text) for m in PHONE_RE.finditer(text)))
        # A postcode on its own line is shaped like a catalogue number. It is
        # the tail of the address above it, and leaving it behind identifies
        # the company as surely as the street did.
        postal = bool(_POSTAL_FRAGMENT_RE.match(text))
        if not contact and not postal and _MODEL_NUMBER_RE.match(text):
            break
        # Clamp to the column. A row can contain a word that starts inside the
        # column and runs out of it; painting the whole row then takes the
        # first words of the description printed alongside.
        b = Box(max(rb.x0, int(left)), rb.y0,
                min(rb.x1, int(right)), rb.y1).pad(3).clamp(w, h)
        if b.x1 - b.x0 > 4 and sane_box(b, w, h, "origin_block"):
            out.append(Candidate(b, "origin_block",
                                 f"under '{header.text.strip()[:24]}': {text[:40]}", 0.95))
        previous = rb
        if len(out) >= 6:
            break
    return out


def deterministic_candidates(image: Image.Image, lines: list[Line], learned,
                             names=None, judge: "SemanticJudge|None" = None):
    w,h=image.size; cands=[]; uncertainty=[]

    # A contact detail wrapped across a narrow column never matches a whole
    # email or URL pattern - "tyson @canvasgroupinc." then "com" on the next
    # line. The fragment is still contact data, so take the fragment and let
    # the whole-value pass close over the rest of it.
    for line in lines:
        for wd in line.words:
            t = wd.text.strip()
            if CONTACT_FRAGMENT_RE.search(t):
                b = wd.box.pad(2).clamp(w, h)
                if sane_box(b, w, h, "email"):
                    cands.append(Candidate(b, "email", f"contact-fragment:{t}"))

    # Regex contacts on all orientations; tight text-span boxes only.
    # Geometric rows are scanned alongside the OCR's own lines: a telephone
    # number broken into "212.343." and "7024" is two line objects and matches
    # nothing, while the printed row it came from matches immediately.
    horiz_words=[wd for l in lines if l.rotation==0 for wd in l.words]
    for line in list(lines) + visual_rows(horiz_words):
        for cat,rx in (("email",EMAIL_RE),("source_website",URL_RE),
                       ("phone",PHONE_RE),("phone",PHONE_STRICT_RE)):
            for m in rx.finditer(line.text):
                if cat=="phone" and rx is PHONE_RE and not valid_phone(m,line.text):
                    continue
                if cat=="phone" and rx is PHONE_STRICT_RE:
                    # The shape already carries the proof; only technical
                    # context with no label vouching for it can veto it.
                    labelled=bool(PHONE_LABEL_RE.search(line.text[:m.start()][-24:]))
                    if not labelled and PHONE_VETO_RE.search(line.text):
                        continue
                bs=boxes_for_span(line,m.start(),m.end())
                for b in split_line_boxes(bs,w,h,cat):
                    cands.append(Candidate(b,cat,f"regex:{m.group(0)}"))

    horiz=[l for l in lines if l.rotation==0]

    # ALL addresses are sensitive. Handle labeled values and their wrapped continuations.
    for line_index,line in enumerate(horiz):
        i=line_index
        for label in ADDRESS_LABELS:
            if ((label_matches(line.text, label) or label_only(line.text, label))
                    and word_is_used_as_label(horiz, line_index)):
                if label_matches(line.text, label):
                    # The whole value, not the recognised part of it: a half
                    # redacted address still says where the company is.
                    value,bs=label_value_boxes(line,label)
                    if not bs:
                        value,bs=extract_after_label(line,label)
                else:
                    value,bs=value_for_bare_label(horiz, line_index, multi=True)
                if bs:
                    for b in split_line_boxes(bs,w,h,"address"):
                        cands.append(Candidate(b,"address",f"address-field:{value}"))

                # Include up to two immediately following address-continuation lines
                # (city/state/ZIP, suite/unit, etc.) without touching unrelated technical rows.
                prev=line
                for nxt in horiz[i+1:i+3]:
                    gap=nxt.box.y0-prev.box.y1
                    line_h=max(1,prev.box.y1-prev.box.y0)
                    if gap > max(24,line_h*3):
                        break
                    if looks_like_address_line(nxt.text) or SUITE_RE.search(nxt.text):
                        b=nxt.box.pad(3).clamp(w,h)
                        if sane_box(b,w,h,"address"):
                            cands.append(Candidate(b,"address",f"address-continuation:{nxt.text}"))
                        prev=nxt
                    else:
                        break
                break

        # Unlabeled postal address lines. Stricter than the labelled branch:
        # with no label vouching for it, a line must show a street pattern or a
        # real postal code, not merely a suite marker.
        if address_score(line.text) >= 0.60 or looks_like_city_postal(line.text):
            b=line.box.pad(3).clamp(w,h)
            if sane_box(b,w,h,"address"):
                cands.append(Candidate(b,"address",f"address:{line.text}"))

    # The same scan over geometric rows. OCR routinely splits one printed
    # address into two line objects - "Centennial," and "CO 80122" - and
    # neither half is an address on its own, so a line-by-line scan sees
    # nothing at all and the whole address survives.
    for row in visual_rows([wd for l in horiz for wd in l.words]):
        # A state and postcode together are evidence in themselves. Requiring
        # the row to look like an address *first* threw away "Ft. Lauderdale FL
        # 33309-", which has no comma and so scores as no address at all.
        gated = (address_score(row.text) >= 0.60 or looks_like_city_postal(row.text)
                 or bool(state_zip_spans(row.text)))
        if not gated:
            continue
        # Take the address *span*, not the whole row. A geometric row can hold
        # a note and an address side by side - "DENOTES 1/2" DIAM. METAL  MIAMI
        # BEACH, FL33139" - and painting the row would take the note with it,
        # so the size guard refuses the box and the address survives instead.
        spans=[]
        for rx in (CITY_STATE_ZIP_RE, PO_BOX_RE, STREET_RE,
                   CANADIAN_POSTAL_RE, UK_POSTAL_RE):
            spans.extend((m.start(), m.end()) for m in rx.finditer(row.text))
        spans.extend(state_zip_spans(row.text))
        if spans:
            for start,end in spans:
                for b in split_line_boxes(boxes_for_span(row,start,end),w,h,"address"):
                    cands.append(Candidate(b,"address",
                                           f"address-span:{row.text[start:end]}"))
        elif len(toks(row.text)) <= 8:
            b=row.box.pad(3).clamp(w,h)
            if sane_box(b,w,h,"address"):
                cands.append(Candidate(b,"address",f"address-row:{row.text}"))

    # Addresses printed in a rotated title block or side margin. The scans
    # above walk horizontal lines only, so a firm's address set vertically down
    # the margin - which is exactly where a title block puts it - was never
    # examined at all. Spans only: these lines are long, and painting one whole
    # would take the sheet number and revision printed along with it.
    for line in [l for l in lines if l.rotation != 0]:
        spans=[]
        for rx in (CITY_STATE_ZIP_RE, PO_BOX_RE, STREET_RE,
                   CANADIAN_POSTAL_RE, UK_POSTAL_RE):
            spans.extend((m.start(), m.end()) for m in rx.finditer(line.text))
        spans.extend(state_zip_spans(line.text))
        # Once a street or PO box has identified the line as an address, a bare
        # postcode on it belongs to that address. OCR drops the state code often
        # enough - "SAN FRANCISCO, 94133" - that requiring one leaves the
        # postcode standing beside the redacted street.
        if spans:
            spans.extend((m.start(), m.end()) for m in US_ZIP_RE.finditer(line.text))
        for start,end in spans:
            for b in split_line_boxes(boxes_for_span(line,start,end),w,h,"address"):
                cands.append(Candidate(b,"address",
                                       f"address-span:{line.text[start:end]}"))

    # A sensitive column header governs the whole block of cells beneath it.
    # This is the pass that removes a maker the tool has never seen, without
    # anyone having to add it to a list first.
    for line_index,line in enumerate(horiz):
        cands.extend(label_governed_block(horiz, line_index, w, h))

    # Explicit sensitive fields, value only.
    for line_index,line in enumerate(horiz):
        nt=norm(line.text)
        for cat,labels in FIELD_LABELS.items():
            for label in labels:
                nl=norm(label)
                if ((label_matches(line.text, label) or label_only(line.text, label))
                        and word_is_used_as_label(horiz, line_index)):
                    if label_matches(line.text, label):
                        value,bs=extract_after_label(line,label)
                    else:
                        value,bs=value_for_bare_label(horiz, line_index)
                    if (useful_entity(value) and bs and not is_placeholder_value(value)
                            and not is_code_value(value)
                            and (cat == "project_name" or reads_as_identity(value))):
                        # Cover the field's whole value. Matching the learned
                        # string would leave whatever the OCR split off it.
                        if label_matches(line.text, label):
                            _v,whole=label_value_boxes(line,label)
                            exact=whole or bs
                        else:
                            exact=boxes_for_phrase(line.words,value) or bs
                        for b in split_line_boxes(exact,w,h,cat):
                            cands.append(Candidate(b,cat,f"field:{value}"))
                    break

    # Learned identities everywhere. Adjacent lines catch wrapped names.
    entity_cats=("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity")
    all_words=[wd for l in lines for wd in l.words]
    for cat in entity_cats:
        outcat=cat
        for entity in sorted(learned[cat],key=lambda e:(-len(e),e)):
            # A name a label vouched for may be hunted in its typographic forms.
            # "repeated_identity" is a frequency heuristic and "address" is a
            # block, so neither may carry a loose match.
            if cat == "address":
                for i,line in enumerate(lines):
                    seqs=[line.words]
                    if i+1<len(lines) and lines[i+1].rotation==line.rotation:
                        seqs.append(line.words+lines[i+1].words)
                    for seq in seqs:
                        # Every occurrence: a running header appears once per
                        # page and a footer name can appear twice on one.
                        for group in boxes_for_phrase_all(seq,entity):
                            for b in split_line_boxes(group,w,h,outcat):
                                cands.append(Candidate(b,outcat,f"entity:{entity}"))
            else:
                for alias in distinctive_aliases(entity):
                    if norm(alias) in STRICT_MATCH_ONLY and alias != entity:
                        continue
                    if len(norm(alias)) < 4:
                        continue
                    for group in match_ladder(all_words,lines,alias,
                                              strict=norm(alias) in STRICT_MATCH_ONLY):
                        for b in split_line_boxes(group,w,h,outcat):
                            cands.append(Candidate(b,outcat,f"entity:{alias}"))

    # Default deny: anything left on the page that reads as an identity and
    # that nothing protects. This is what catches a maker named exactly once.
    if DEFAULT_DENY:
        cands.extend(unprotected_identities(image, lines))
        cands.extend(oversized_wordmarks(image, lines))

    # Known names. A recall aid layered on top, never the mechanism.
    if names:
        cands.extend(gazetteer_candidates(image, lines, names))

    # A two-line wordmark loses its second line to every matcher.
    cands.extend(extend_to_strapline(cands, lines, w, h))

    # Half a name still identifies: grow each hit out to the whole block.
    cands.extend(widen_to_whole_identity(cands, lines, w, h))

    # The drawn mark in the masthead, which no text pass can see.
    cands.extend(masthead_marks(image, lines, cands, w, h))

    # ...and the one struck in the same place on every sheet.
    cands.extend(wordmark_region_candidates(image, lines, learned, w, h))

    # ...and, on top of the identity passes, lettering set as a device in a
    # title block, which no name can be matched against.
    cands.extend(margin_mark_blocks(image, lines, cands, w, h))

    if names:
        cands = apply_allowlist(cands, names.get("allow", set()))

    # Whatever else the passes concluded, the specification survives.
    cands = protect_specification(cands, lines)

    # And every finding is held to what its row will give up.
    cands = enforce_row_policy(cands, lines)

    # Finally, the question the rules cannot answer on their own: does this
    # phrase name anybody? Put to a language model, with the printed line as
    # context, for the findings where getting it wrong costs the factory
    # something it needs.
    if judge is not None:
        cands, semantic_notes = apply_semantic_judgement(cands, lines, judge)
        uncertainty.extend(semantic_notes)

    return dedupe(cands), uncertainty



#: A masthead is the top strip of the sheet, and a footer block the bottom one.
#: This bound is the whole safety of the pass: an earlier version worked from
#: any contact evidence in the top quarter, which let a "CONTACT NAME"/"PHONE"
#: block a fifth of the way down open a full-width band across the item-number
#: and category columns and paint them out. A schedule row is never in the top
#: or bottom twelfth.
_MASTHEAD_LIMIT = 0.12
#: A mark is a compact device, not a rule or a banner across the sheet.
_MARK_MAX_WIDTH_SHARE = 0.34
_MARK_MIN_SIDE = 9
_MARK_MAX_PER_PAGE = 3


def _overlaps(a: "Box", b: "Box", share: float = 0.5) -> bool:
    ox = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    oy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return a.area > 0 and (ox * oy) / float(a.area) >= share


def _margin_bands(evidence: list["Box"], w: int, h: int) -> list["Box"]:
    """The strips the sender's own letterhead occupies, at head and foot.

    Measured from the document's evidence rather than from a fixed fraction of
    the page, but bounded by one: only the block nearest the edge counts, and
    only while it stays inside the margin strip. A sheet prints its sender's
    address at the head and the project's address further down, and the second
    is a form field with the schedule beneath it.

    The foot is included because that is where a firm as often prints itself -
    a rule, then the street, the telephone and the address of its website. It is
    the same block, set at the other end of the sheet.
    """
    out: list[Box] = []
    for at_top in (True, False):
        if at_top:
            inside = [b for b in evidence if b.y1 <= h * _MASTHEAD_LIMIT]
        else:
            inside = [b for b in evidence if b.y0 >= h * (1 - _MASTHEAD_LIMIT)]
        if not inside:
            continue
        # Work outwards from the edge, so the block that touches the margin is
        # the one that is measured.
        boxes = sorted(inside, key=lambda b: b.y0, reverse=not at_top)
        typical = sorted(max(1, b.y1 - b.y0) for b in boxes)[len(boxes) // 2]
        gap_limit = max(24, int(typical * 2.5))
        group = [boxes[0]]
        for b in boxes[1:]:
            if at_top:
                gap = b.y0 - max(g.y1 for g in group)
            else:
                gap = min(g.y0 for g in group) - b.y1
            if gap > gap_limit:
                break                  # the block has ended; the rest is not the letterhead
            group.append(b)
        y0 = min(b.y0 for b in group); y1 = max(b.y1 for b in group)
        slack = max(12, int(typical * 0.8))
        band = Box(0, max(0, y0 - slack), w, min(h, y1 + slack))
        if at_top and band.y1 > h * _MASTHEAD_LIMIT:
            continue
        if not at_top and band.y0 < h * (1 - _MASTHEAD_LIMIT):
            continue
        out.append(band)
    return out


def masthead_marks(image: Image.Image, lines: list[Line],
                   cands: list[Candidate], w: int, h: int) -> list[Candidate]:
    """Remove the drawn mark that sits in a letterhead the document identifies.

    A firm's logo is drawn, not typed. Where the lettering is stylised the
    reader returns fragments - "ki", "Ar", "Xe)" - and where it is pure artwork
    it returns nothing at all, so every pass that asks what a phrase *says* is
    structurally unable to see it. Size does not settle it either: a mark in a
    masthead is often set no larger than the address printed beside it.

    What identifies it is the company it keeps. A street address, a telephone
    number or a web domain at the head of the sheet is the document stating
    whose sheet this is. The mark sits at one margin and the address at the
    other, so the strip has to be read across its full width - and that width is
    only safe in the masthead, which carries no model number, finish or
    dimension. Everywhere else on the page the same width reaches into the
    schedule, which is exactly how an earlier version of this pass painted out
    an item-number column.

    So the strip must satisfy three separate things before anything is removed:
    it is the topmost block of contact evidence, it lies wholly within the top
    of the sheet, and it contains nothing the factory quotes from.
    """
    evidence = [c.box for c in cands
                if _provenance(c.reason) == "contact"
                or (c.category == "address" and _provenance(c.reason) != "inferred")]
    bands = _margin_bands(evidence, w, h)
    if not bands:
        return []

    claimed = [c.box for c in cands]
    horiz = [l for l in lines if l.rotation == 0]
    found: list[Candidate] = []
    for band in bands:
        found.extend(_marks_in_band(image, band, horiz, claimed, w, h))
    return found


def _marks_in_band(image: Image.Image, band: "Box", horiz: list[Line],
                   claimed: list["Box"], w: int, h: int) -> list[Candidate]:

    # The strip proves itself before anything is taken from it. Anything the
    # factory quotes from means this is not a masthead, whatever the evidence
    # said, and nothing is removed at all.
    for line in horiz:
        if not _overlaps(line.box, band, 0.6):
            continue
        for seg_text, seg_box in line_segments(line):
            if any(_overlaps(seg_box, cb, 0.5) for cb in claimed):
                continue
            if (is_spec_text(seg_text) or is_material_or_finish(seg_text)
                    or is_code_value(seg_text) or reads_as_sentence(seg_text)):
                return []

    out: list[Candidate] = []
    where = "masthead mark beside the sender's own address"

    # Stylised lettering: fragments the reader returned but could not read.
    for line in horiz:
        for word in line.words:
            if not _overlaps(word.box, band, 0.6):
                continue
            if any(_overlaps(word.box, cb, 0.5) for cb in claimed):
                continue
            text = word.text.strip()
            if not text:
                continue
            # A form label is a label wherever it is printed, and the colon is
            # the page saying so.
            if re.search(r":\s*$", text) or _is_bare_label(text):
                continue
            if norm(text) in HEADER_LABELS:
                continue
            if is_code_value(text) or is_spec_text(text) or is_material_or_finish(text):
                continue
            # No exemption for ordinary words. A mark is routinely built out of
            # them - "design", "group", "lighting" - and what ordinary language
            # is protected from elsewhere, instruction and specification text,
            # is not printed in a masthead.
            b = word.box.pad(2).clamp(w, h)
            if sane_box(b, w, h, "manufacturer_brand"):
                out.append(Candidate(b, "manufacturer_brand", where, 0.7))

    # Pure artwork: ink the reader returned no words for at all.
    taken = 0
    crop = image.crop((band.x0, band.y0, band.x1, band.y1)).convert("L")
    try:
        if crop.width >= 8 and crop.height >= 8:
            gw = min(REVERSED_GRID_WIDTH, max(1, crop.width))
            gh = max(1, int(round(gw * crop.height / max(1, crop.width))))
            small = crop.resize((gw, gh), Image.Resampling.BILINEAR)
            mask = [v < REVERSED_DARK for v in _grey_pixels(small)]
            small.close()
            sx = crop.width / float(gw); sy = crop.height / float(gh)
            marks = []
            for cells in _dark_components(mask, gw, gh):
                xs = [c % gw for c in cells]; ys = [c // gw for c in cells]
                x0 = int(min(xs) * sx); x1 = int((max(xs) + 1) * sx)
                y0 = int(min(ys) * sy); y1 = int((max(ys) + 1) * sy)
                if x1 - x0 < _MARK_MIN_SIDE or y1 - y0 < _MARK_MIN_SIDE:
                    continue
                marks.append((len(cells), Box(band.x0 + x0, band.y0 + y0,
                                              band.x0 + x1, band.y0 + y1)))
            marks.sort(key=lambda pair: -pair[0])
            for _, mark in marks:
                if taken >= _MARK_MAX_PER_PAGE:
                    break
                if (mark.x1 - mark.x0) > w * _MARK_MAX_WIDTH_SHARE:
                    continue
                if any(_overlaps(mark, cb, 0.4) for cb in claimed):
                    continue
                # If the reader made sense of what is inside it, the word pass
                # above has already judged it on what it says.
                inside = [wd for l in horiz for wd in l.words
                          if _overlaps(wd.box, mark, 0.6)]
                if any(re.search(r":\s*$", wd.text) or _is_bare_label(wd.text)
                       or norm(wd.text) in HEADER_LABELS for wd in inside):
                    continue
                b = mark.pad(2).clamp(w, h)
                if sane_box(b, w, h, "manufacturer_brand"):
                    out.append(Candidate(b, "manufacturer_brand", where, 0.7))
                    taken += 1
    finally:
        crop.close()
    return out


#: How far in from an edge a mark can sit. Measured from the documents, not
#: chosen: at a tenth of the page this rule looked straight past a logo 16%
#: down one sheet and another 85% down a second, and reported nothing wrong
#: because it had never considered them. What keeps the strip safe is not its
#: narrowness but the three tests below - flat artwork, nothing technical
#: printed in it, and the same block on the same spot across sheets.
#: A mark at the head of the sheet. Deliberately not the foot: a title block
#: prints invariant furniture along the bottom edge - "DWGS", a date stamp -
#: which is repeated and oversized in exactly the same way a mark is.
_MARK_TOP_SHARE = 0.22
#: Enough repetition to be part of the sheet's furniture rather than content.
_MARK_MIN_PAGES = 3


#: Hosts that belong to a mail provider rather than to whoever is writing.
#: Not a list of companies - a list of places anyone's address can live.
_PUBLIC_MAIL_HOSTS = {
    "gmail", "googlemail", "yahoo", "ymail", "hotmail", "outlook", "live",
    "msn", "aol", "icloud", "me", "mac", "comcast", "verizon", "att", "sbcglobal",
    "protonmail", "proton", "gmx", "mail", "email", "qq", "163", "126", "hostname",
}
#: Words a firm puts *around* its name in a domain, which are not the name.
_DOMAIN_FILLER = {"www", "mail", "email", "web", "info", "the", "co", "com", "net",
                  "org", "inc", "llc", "ltd", "usa", "us"}


#: Finer and lighter than the reversed-panel scan, which is looking for solid
#: dark bars. A mark is lettering: thin strokes, often grey rather than black.
#: At the panel settings a script logo broke into twenty-odd fragments of a few
#: pixels each, none of which is a mark and none of which covers one.
_MARK_INK = 190
_MARK_GRID = 400
#: Strokes and letters of one mark stand this close together. Wider than this
#: and it is two things side by side, not one device.
_MARK_MERGE_SHARE = 0.02


def _merge_touching(boxes: list["Box"], gap: int) -> list["Box"]:
    """Join blocks that stand within `gap` of each other side by side."""
    remaining = list(boxes)
    out: list[Box] = []
    while remaining:
        box = remaining.pop()
        merged = True
        while merged:
            merged = False
            for i, other in enumerate(remaining):
                if (box.x0 - gap <= other.x1 and other.x0 - gap <= box.x1
                        and box.y0 - gap <= other.y1 and other.y0 - gap <= box.y1):
                    box = Box(min(box.x0, other.x0), min(box.y0, other.y0),
                              max(box.x1, other.x1), max(box.y1, other.y1))
                    remaining.pop(i)
                    merged = True
                    break
        out.append(box)
    return out


#: Above this share of mid-tones a block is a photograph or a rendering, not
#: lettering. Measured, not guessed: an item image runs about 0.44, and every
#: mark in the corpus - script, sans, reversed out of black - runs 0.03 to 0.06.
#: A mark is flat ink on a ground; a photograph is gradients.
_MARK_MAX_MIDTONE = 0.25


def _is_flat_artwork(image: Image.Image, box: "Box") -> bool:
    """True when a block is lettering rather than a picture.

    This is the test that was missing, and its absence is why an item image
    repeated in the same corner of every sheet was painted out: the content
    check could only veto on *words*, and a photograph has none, so nothing
    stood between a product shot and the brush.
    """
    if box.x1 <= box.x0 or box.y1 <= box.y0:
        return False
    crop = image.crop((box.x0, box.y0, box.x1, box.y1)).convert("L")
    try:
        total = max(1, crop.width * crop.height)
        hist = crop.histogram()
        white = sum(hist[235:]) / total
        ink = sum(hist[:90]) / total
        return (1.0 - white - ink) <= _MARK_MAX_MIDTONE
    finally:
        crop.close()


def _margin_ink_clusters(image: Image.Image, w: int, h: int) -> list["Box"]:
    """Compact blocks of ink in the margin strips of a page."""
    limit = max(8, int(h * _MARK_TOP_SHARE))
    out: list[Box] = []
    for top in (0, max(0, h - limit)):
        out.extend(_ink_clusters_in_strip(image, w, h, top, limit))
    return out


def _ink_clusters_in_strip(image: Image.Image, w: int, h: int,
                           top: int, limit: int) -> list["Box"]:
    """Compact blocks of ink in one strip, offset back to page coordinates.

    Head and foot both, because a firm puts its mark at either end and often at
    the foot - which is where "The Vanguard Theory" prints its own, under every
    sheet, beside the address that names it.
    """
    crop = image.crop((0, top, w, min(h, top + limit))).convert("L")
    try:
        if crop.width < 8 or crop.height < 8:
            return []
        gw = min(_MARK_GRID, max(1, crop.width))
        gh = max(1, int(round(gw * crop.height / max(1, crop.width))))
        small = crop.resize((gw, gh), Image.Resampling.BILINEAR)
        mask = [v < _MARK_INK for v in _grey_pixels(small)]
        small.close()
        sx = crop.width / float(gw); sy = crop.height / float(gh)
        raw: list[Box] = []
        for cells in _dark_components(mask, gw, gh):
            xs = [c % gw for c in cells]; ys = [c // gw for c in cells]
            box = Box(int(min(xs) * sx), top + int(min(ys) * sy),
                      int((max(xs) + 1) * sx), top + int((max(ys) + 1) * sy))
            span = ((max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)) or 1
            solidity = len(cells) / float(span)
            # A rule or a border takes no part in this. A title block is drawn
            # with them, and one 2051 pixels wide runs straight through the
            # lettering of a logo: merged in, it chains the mark to every field
            # on the row and the block that comes out is too wide to be anything,
            # so the mark is dropped and survives on the page.
            width = box.x1 - box.x0; height = box.y1 - box.y0
            if width >= w * 0.45 and height <= max(6, int(limit * 0.30)):
                continue
            if height >= limit * 0.80 and width <= max(6, int(w * 0.01)):
                continue
            # A frame is the same problem as a rule and hides better: the box
            # ruled around a title block is 1483 pixels wide and 204 tall, too
            # tall to read as a line, and merging it chains every field on the
            # sheet into one block too wide to be a mark. What gives it away is
            # that it is empty inside - its ink is all perimeter.
            if width >= w * 0.45 and solidity < 0.35:
                continue
            raw.append(box)
        out: list[Box] = []
        for box in _merge_touching(raw, max(10, int(w * _MARK_MERGE_SHARE))):
            if box.x1 - box.x0 < 24 or box.y1 - box.y0 < 12:
                continue
            if (box.x1 - box.x0) > w * _MARK_MAX_WIDTH_SHARE:
                continue
            out.append(box)
        return out
    finally:
        crop.close()


def _trim_to_mark(box: "Box", lines: list[Line]) -> "Box | None":
    """Cut the offending lines off a block, and return what is left of it.

    Strokes have to be joined for a script mark to come out whole, and joining
    reaches the sheet title printed just under it. Throwing the whole block away
    then loses the mark - which is how a logo went on surviving while the tool
    reported nothing wrong. Cutting away the band the offending words occupy
    keeps the mark and drops the title.
    """
    bad = []
    for line in lines:
        if line.rotation != 0:
            continue
        for wd in line.words:
            if not _overlaps(wd.box, box, 0.5):
                continue
            if not _word_vetoes_mark(wd):
                continue
            bad.append(wd.box)
    if not bad:
        return box
    # The widest run of the block that no offending word sits on.
    blocked = set()
    for b in bad:
        for y in range(max(box.y0, b.y0 - 2), min(box.y1, b.y1 + 2)):
            blocked.add(y)
    best = None; start = None
    for y in range(box.y0, box.y1):
        if y in blocked:
            if start is not None and (best is None or y - start > best[1] - best[0]):
                best = (start, y)
            start = None
        elif start is None:
            start = y
    if start is not None and (best is None or box.y1 - start > best[1] - best[0]):
        best = (start, box.y1)
    if best is None or best[1] - best[0] < 12:
        return None
    return Box(box.x0, best[0], box.x1, best[1])


#: Only a confident reading may veto a block. Stylised lettering comes back as
#: guesses - "verre" at 52, "B08" at 40 - and "B08" read as a catalogue number
#: is what threw away a logo block and left the mark standing. The form fields
#: printed beside it read at 93 to 96.
_MARK_VETO_CONF = 70


def _word_vetoes_mark(wd: Word) -> bool:
    """True when a word says the block it sits in is content, not a mark."""
    token = norm(wd.text)
    if not token:
        return False
    if 0 <= wd.conf < _MARK_VETO_CONF:
        return False
    if token in TECHNICAL_VOCAB or token in HEADER_LABELS:
        return True
    if is_code_value(wd.text) or is_spec_text(wd.text):
        return True
    if is_material_or_finish(wd.text) or _is_bare_label(wd.text):
        return True
    # A number read confidently is a job, sheet or catalogue number - the kind
    # of thing the factory quotes by - whatever punctuation surrounds it.
    if sum(ch.isdigit() for ch in wd.text) >= 3:
        return True
    return False


def _mark_content_forbids(box: "Box", lines: list[Line]) -> bool:
    """True when what is printed inside a block says it is not a mark."""
    for line in lines:
        if line.rotation != 0:
            continue
        for wd in line.words:
            if _overlaps(wd.box, box, 0.5) and _word_vetoes_mark(wd):
                return True
    return False


#: How far in from an edge the search for a title block reaches.
_TITLE_BLOCK_REACH = 0.34
#: Two form fields make a title block. One is a stray label.
_TITLE_BLOCK_MIN_FIELDS = 2


def _is_title_block_field(text: str) -> bool:
    """A form field of the kind a title block is made of."""
    t = (text or "").strip()
    if not t:
        return False
    if re.search(r":\s*$", t):
        return True
    n = norm(t)
    if n in _ALL_FIELD_LABELS or n in HEADER_LABELS:
        return True
    if re.fullmatch(r"(?i)\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", t):
        return True
    if any(m in n for m in _MONTHS) and any(ch.isdigit() for ch in t):
        return True
    # Deliberately not a bare code. A drawing is covered in them - part
    # numbers, callouts, dimensions - and letting one anchor a title block
    # stretched the band out over the artwork and took the callouts with it.
    return False


def title_block_bands(lines: list[Line], w: int, h: int) -> list["Box"]:
    """The bands a sheet keeps its own particulars in.

    Read off the page rather than assumed. A fixed fraction of the sheet is the
    wrong shape for this: on a landscape drawing the artwork reaches well into
    the top fifth, and taking that whole strip swept up leader-line callouts -
    "THUMBSCREWS", "REEDED LOW" - which are exactly what the factory builds
    from.

    A title block announces itself instead, by the fields printed in it: the
    project label, the issue and revision dates, the sheet and item numbers.
    Those this tool identifies reliably. The band runs from the edge of the
    sheet to the far side of that group of fields, and lettering inside it
    belongs to whoever issued the sheet. A callout out in the drawing is never
    in it.
    """
    horiz = [l for l in lines if l.rotation == 0]
    out: list[Box] = []
    for at_top in (True, False):
        anchors = []
        for line in horiz:
            for seg_text, seg_box in line_segments(line):
                if at_top and seg_box.y1 > h * _TITLE_BLOCK_REACH:
                    continue
                if not at_top and seg_box.y0 < h * (1 - _TITLE_BLOCK_REACH):
                    continue
                if _is_title_block_field(seg_text):
                    anchors.append(seg_box)
        if len(anchors) < _TITLE_BLOCK_MIN_FIELDS:
            continue
        typical = sorted(max(1, b.y1 - b.y0) for b in anchors)[len(anchors) // 2]
        slack = max(12, typical)
        # Only the run of fields that touches the edge. Taking every field
        # within reach stretched the band two thirds up the sheet, because one
        # stray label sat out there, and the band then covered the finishes.
        ordered = sorted(anchors, key=lambda b: b.y0, reverse=not at_top)
        group = [ordered[0]]
        for b in ordered[1:]:
            if at_top:
                gap = b.y0 - max(g.y1 for g in group)
            else:
                gap = min(g.y0 for g in group) - b.y1
            if gap > max(36, typical * 4):
                break
            group.append(b)
        if len(group) < _TITLE_BLOCK_MIN_FIELDS:
            continue
        if at_top:
            out.append(Box(0, 0, w, min(h, max(b.y1 for b in group) + slack)))
        else:
            out.append(Box(0, max(0, min(b.y0 for b in group) - slack), w, h))
    return out


def margin_mark_blocks(image: Image.Image, lines: list[Line],
                       cands: list[Candidate], w: int, h: int) -> list[Candidate]:
    """Lettering set as a device in a title block, whatever it says.

    This sits on top of the identity passes rather than replacing them. Those
    remove a maker or a vendor wherever its *name* appears, which is the right
    mechanism and handles everything the reader can make sense of. It cannot
    handle a mark, because a mark is drawn: the reader returns "verre" at 52%
    confidence and "B08" at 40%, or nothing whatsoever, and there is no name
    there to match however well the matching works.

    So a block of flat lettering standing in the head or foot of a sheet is
    removed on those grounds alone - not because it was recognised, and not
    because it repeated, but because that is where a sheet prints whose it is.
    What the factory quotes from is kept by name: catalogue and item numbers,
    dimensions, finishes, dates, revisions, sheet numbers and the form's own
    labels are all identified before anything is taken, and a block holding one
    is trimmed back or left alone entirely.
    """
    bands = title_block_bands(lines, w, h)
    if not bands:
        return []
    claimed = [c.box for c in cands]
    horiz = [l for l in lines if l.rotation == 0]
    out: list[Candidate] = []
    for box in _margin_ink_clusters(image, w, h):
        # Any overlap at all: a mark is often taller than the run of fields
        # beside it and reaches up out of the band, while a finish printed
        # clear of the block does not touch it.
        if not any(min(box.x1, band.x1) > max(box.x0, band.x0)
                   and min(box.y1, band.y1) > max(box.y0, band.y0)
                   for band in bands):
            continue                       # out in the drawing, not the title block
        if not _is_flat_artwork(image, box):
            continue                       # a photograph or a rendering
        block = _trim_to_mark(box, horiz)
        if block is None:
            continue                       # nothing left once the spec is cut out
        if not _is_flat_artwork(image, block):
            continue
        if any(_overlaps(block, cb, 0.6) for cb in claimed):
            continue                       # another pass already has it
        # It has to carry ink that reads as lettering rather than a rule or a
        # border: something the reader saw, even if it made nonsense of it.
        marks = [wd for l in horiz for wd in l.words if _overlaps(wd.box, block, 0.5)]
        if not marks:
            continue
        if all(len(norm(wd.text)) < 2 for wd in marks):
            continue
        b = block.pad(2).clamp(w, h)
        if sane_box(b, w, h, "manufacturer_brand"):
            out.append(Candidate(b, "manufacturer_brand",
                                 "lettering in a title block", 0.7))
    return out


def repeated_ink_marks(page_cache) -> set[str]:
    """Blocks of ink struck in the same place at the head of page after page.

    The text version of this test needs the reader to have made *something* of
    the mark. Often it does not: stylised lettering comes back as "AND", "RSON",
    "Xe)", and a mark that is pure artwork comes back as nothing, so a rule
    written over words cannot see it at all - which is why the same logo goes
    from one page and stands on the next.

    Ink does not have that problem. A compact block in the head strip, landing
    on the same coordinates across sheets of the same shape, is part of the
    sheet rather than part of what the sheet says. What is printed inside it
    still gets a say: a block holding a catalogue number, a dimension or a form
    label is furniture or content, not a mark.
    """
    buckets: dict[tuple, set[int]] = {}
    pages_of_shape: dict[tuple, set[int]] = {}
    for index, (image, words, lines) in enumerate(page_cache):
        shape = image.size
        pages_of_shape.setdefault(shape, set()).add(index)
        w, h = shape
        for box in _margin_ink_clusters(image, w, h):
            if not _is_flat_artwork(image, box):
                continue          # a picture, not a mark
            trimmed = _trim_to_mark(box, lines)
            if trimmed is None:
                continue
            box = trimmed
            if not _is_flat_artwork(image, box):
                continue
            key = (shape, box.x0 // 8, box.y0 // 8, box.x1 // 8, box.y1 // 8)
            buckets.setdefault(key, set()).add(index)

    out: set[str] = set()
    for (shape, gx0, gy0, gx1, gy1), seen in buckets.items():
        total = len(pages_of_shape.get(shape, ()))
        if not (len(seen) >= _MARK_MIN_PAGES or (len(seen) >= 2 and len(seen) == total)):
            continue
        out.add(f"{shape[0]}x{shape[1]}@{gx0 * 8},{gy0 * 8},{gx1 * 8 + 8},{gy1 * 8 + 8}")
    return out


def identity_margin_regions(page_cache, learned) -> set[str]:
    """Where a known identity was found in a margin, on every sheet like it.

    A drawn mark is read differently on every page - "ANDERSON MILLER" here,
    "AND"/"RSON" there, nothing at all on the third - so matching the name
    catches it on some sheets and misses it on others. That is the complaint
    that the same logo is gone from one page and standing on the next, and no
    amount of better matching fixes it, because on some pages there is nothing
    to match.

    Position does fix it. A mark is printed in the same place on every sheet of
    a given shape, so once the name has been found in a margin on *one* page,
    that region can be painted on all of them - including the pages where the
    reader returned nothing. The evidence is the name; the geometry only says
    where else it is.
    """
    entities = sorted(
        {e for cat in ("design_firm", "manufacturer_brand") for e in learned.get(cat, ())},
        key=lambda e: (-len(e), e))
    entities = [e for e in entities if len(norm(e)) >= 5][:24]
    if not entities:
        return set()

    out: set[str] = set()
    hits_per_shape: dict[tuple, int] = {}
    for image, words, lines in page_cache:
        shape = image.size
        if hits_per_shape.get(shape, 0) >= 3:
            continue                   # enough to know where the mark sits
        w, h = shape
        every = [wd for l in lines for wd in l.words]
        for entity in entities:
            for group in match_ladder(every, lines, entity,
                                      strict=norm(entity) in STRICT_MATCH_ONLY):
                box = union_boxes(group)
                if box.y1 > h * _MASTHEAD_LIMIT and box.y0 < h * (1 - _MASTHEAD_LIMIT):
                    continue           # not in a margin: an ordinary mention
                if (box.x1 - box.x0) > w * 0.60:
                    continue           # a line of running text, not a mark
                out.add(f"{w}x{h}@{box.x0},{box.y0},{box.x1},{box.y1}")
                hits_per_shape[shape] = hits_per_shape.get(shape, 0) + 1
    return out


def _split_host(host: str) -> str:
    """"thevanguardtheory" -> "the vanguard theory", when it splits cleanly.

    A domain has the spaces taken out of it, and a mark prints them back in -
    often only part of the name, "VANGUARD" alone under every sheet. Split into
    ordinary words, the name can be matched the way any other name is. Every
    piece has to be a real word, so a coined host stays whole and is matched by
    the joined-token rung instead.
    """
    n = len(host)
    if n < 8:
        return ""
    best: list[list[str] | None] = [[]] + [None] * n
    for end in range(1, n + 1):
        for start in range(0, end - 2):
            if best[start] is None:
                continue
            piece = host[start:end]
            if len(piece) < 3 or not is_dictionary_word(piece):
                continue
            if best[end] is None or len(best[start]) + 1 < len(best[end]):
                best[end] = best[start] + [piece]
    words = best[n]
    if not words or len(words) < 2:
        return ""
    return " ".join(words)


def domain_identities(page_cache) -> set[str]:
    """The name a document gives for itself in its own web and mail addresses.

    A firm that prints "info@andersonmiller.com" at the foot of the sheet has
    said who it is, in a form no heuristic has to guess at. That matters most
    where the same name is *drawn* rather than typed: the mark in the header is
    lettering no reader can make sense of, but the name behind it is sitting in
    plain text at the bottom of the page.

    So the host is taken as an identity and handed to the ordinary matching
    passes, which then take that name wherever else it is printed - as a mark,
    in a cell, with or without anything around it. Public mail hosts are
    excluded, since "gmail" names nobody, and so are the filler words a firm
    wraps around its name.
    """
    out: set[str] = set()
    for image, words, lines in page_cache:
        for line in lines:
            text = line.text or ""
            for match in re.finditer(
                    r"(?i)\b(?:https?://)?(?:www\.)?"
                    r"([A-Z0-9][A-Z0-9-]{2,}(?:\.[A-Z0-9-]{2,})*)"
                    r"\.(?:com|net|org|io|co|us|uk|ca|design|studio|lighting)\b", text):
                label = match.group(1)
                # Take the last label before the suffix: "mail.foo.com" is foo.
                host = label.split(".")[-1].lower().strip("-")
                if len(host) < 5:
                    continue
                if host in _PUBLIC_MAIL_HOSTS or host in _DOMAIN_FILLER:
                    continue
                if host.isdigit():
                    continue
                # A host built only out of words this document uses technically
                # names no one - "lightingsupply" is not a party to anything.
                if host in TECHNICAL_VOCAB or host in HEADER_LABELS:
                    continue
                out.add(host)
                spaced = _split_host(host)
                if spaced:
                    out.add(spaced)
    return out


def repeated_wordmarks(page_cache) -> tuple[set[str], set[str]]:
    """Marks printed in the same place at the head of page after page.

    `oversized_wordmarks` refuses any phrase that reads as ordinary English,
    because most large lone words on a page are headings and painting them out
    wrecks the document. That is the right default and it is also why a maker
    whose name *is* an ordinary word survives every pass: there is nothing about
    the word "Elastic" to say it is a company rather than a heading.

    Nothing about the word - but a good deal about where it is printed. A
    letterhead mark is struck in the same place, at the same size, on every
    sheet, because it is part of the sheet rather than part of what the sheet
    says. Content does not behave that way: a heading moves with the table it
    heads, and the words that recur at a fixed point are the furniture. So a
    phrase that is set several times body size, sits at the head of the page,
    and lands on the same coordinates across pages is a mark, whatever it says.

    Positions are compared within a page geometry, since a document mixes
    portrait and landscape sheets and the same mark sits at different
    coordinates on each.

    Two things come back. The regions, as "WxH@x0,y0,x1,y1", so the caller can
    paint them on every page of that shape - including a page where the reader
    made nothing of the mark at all, which is the case no text pass can reach.
    And the words themselves, because once the document has established that a
    name belongs to a maker it belongs to that maker everywhere it is printed:
    set as a mark on one sheet, typed in a cell on another, with or without
    anything around it. Learning the text puts it in front of the ordinary
    matching passes so they take it wherever it appears.
    """
    buckets: dict[tuple, list[int]] = {}
    pages_of_size: dict[tuple, set[int]] = {}
    for index, (image, words, lines) in enumerate(page_cache):
        size = image.size
        pages_of_size.setdefault(size, set()).add(index)
        horiz = [l for l in lines if l.rotation == 0]
        every = [wd for l in horiz for wd in l.words]
        if len(every) < 25:
            continue
        heights = sorted(max(1, wd.box.y1 - wd.box.y0) for wd in every)
        median_h = heights[len(heights) // 2]
        if median_h <= 0:
            continue
        for line in horiz:
            text = line.text.strip()
            tokens = toks(text)
            if not (1 <= len(tokens) <= 3):
                continue
            if any(ch.isdigit() for ch in text):
                continue
            if not all(t.isalpha() for t in tokens):
                continue
            if max(1, line.box.y1 - line.box.y0) < median_h * 1.8:
                continue
            if line.box.y1 > image.height * _MARK_TOP_SHARE:
                continue
            # Document furniture is excluded by what it says, using the same
            # vocabulary every other pass uses: "NOTE", "REFERENCE", "DRAWING".
            if any(t in TECHNICAL_VOCAB or t in HEADER_LABELS for t in tokens):
                continue
            if norm(text) in HEADER_LABELS or _is_bare_label(text):
                continue
            if GENERIC_HEADER.match(norm(text)) or TECHNICAL_LABEL.match(norm(text)):
                continue
            if is_material_or_finish(text) or is_place_not_company(text):
                continue
            if is_spec_text(text):
                continue
            confs = [wd.conf for wd in line.words if wd.conf >= 0]
            if not confs or sum(confs) / len(confs) < 70:
                continue
            if not all(_token_is_wordlike(t) for t in tokens):
                continue
            # Rounded, so that a pixel of reader jitter does not split one mark
            # across two buckets.
            key = (size, line.box.x0 // 8, line.box.y0 // 8,
                   line.box.x1 // 8, line.box.y1 // 8)
            buckets.setdefault(key, []).append((index, text))

    regions: set[str] = set()
    marks: set[str] = set()
    for (size, gx0, gy0, gx1, gy1), hits in buckets.items():
        seen = {index for index, _ in hits}
        total = len(pages_of_size.get(size, ()))
        # Three sheets, or every sheet of that shape when the document has only
        # two. One appearance is a heading; a handful in the same spot is not.
        if not (len(seen) >= _MARK_MIN_PAGES or (len(seen) >= 2 and len(seen) == total)):
            continue
        regions.add(f"{size[0]}x{size[1]}@{gx0 * 8},{gy0 * 8},{gx1 * 8 + 8},{gy1 * 8 + 8}")
        # Every reading of it, since the same mark comes back as "ELASTIC" on
        # one sheet and "cLASTIC" on another.
        for _, text in hits:
            mark = clean_entity(text)
            if mark and useful_entity(mark) and worth_learning(mark):
                marks.add(mark)
    return regions, marks


def wordmark_region_candidates(image: Image.Image, lines: list[Line], learned,
                               w: int, h: int) -> list[Candidate]:
    """Paint the repeated marks that belong on a page of this shape.

    A region is evidence about where a mark sits, gathered from other pages, so
    it has to prove itself against the page actually in front of it. Sheets of
    one shape are not identical, and a corner that carries a mark on most of
    them can carry a description on one. Where the page puts something the
    factory quotes from, the region is dropped for that page only.
    """
    horiz = [l for l in lines if l.rotation == 0]
    out: list[Candidate] = []
    for spec in sorted(learned.get("wordmark_regions", ())):
        try:
            shape, _, coords = spec.partition("@")
            sw, _, sh = shape.partition("x")
            if (int(sw), int(sh)) != (w, h):
                continue
            x0, y0, x1, y1 = (int(v) for v in coords.split(","))
        except ValueError:
            continue
        b = Box(x0, y0, x1, y1).pad(3).clamp(w, h)
        if not sane_box(b, w, h, "manufacturer_brand"):
            continue
        # The same corner can hold a mark on most sheets and a product shot on
        # one. Carrying a region across pages is a claim about where a mark
        # sits, so it has to still look like one here.
        if not _is_flat_artwork(image, b):
            continue
        # Grow to the block of ink the region sits in. What identifies a mark
        # is often only the readable scrap of it - "&Co" beside lettering no
        # reader can make anything of - and painting the scrap alone leaves the
        # rest of the logo on the page.
        for cluster in _margin_ink_clusters(image, w, h):
            if not _overlaps(b, cluster, 0.5):
                continue
            grown = _trim_to_mark(Box(min(b.x0, cluster.x0), min(b.y0, cluster.y0),
                                      max(b.x1, cluster.x1), max(b.y1, cluster.y1)),
                                  horiz)
            if grown is None or not _overlaps(b, grown, 0.5):
                continue
            if (grown.x1 - grown.x0) > w * _MARK_MAX_WIDTH_SHARE:
                continue
            if _is_flat_artwork(image, grown):
                b = grown.clamp(w, h)
            break
        # Symmetric, and word by word. A region is small and the thing it
        # would damage is usually larger than it - "Project Number: NS-22018"
        # is not a catalogue number as a whole string, but the token inside it
        # is, and a test that only asked whether the *segment* sat inside the
        # region missed it and painted over the number.
        def touches(other: "Box") -> bool:
            ox = max(0, min(b.x1, other.x1) - max(b.x0, other.x0))
            oy = max(0, min(b.y1, other.y1) - max(b.y0, other.y0))
            smaller = max(1, min(b.area, other.area))
            return (ox * oy) / float(smaller) >= 0.25

        blocked = False
        for line in horiz:
            for wd in line.words:
                if not touches(wd.box):
                    continue
                if (is_code_value(wd.text) or is_spec_text(wd.text)
                        or is_material_or_finish(wd.text)):
                    blocked = True
                    break
            if blocked:
                break
            for seg_text, seg_box in line_segments(line):
                if not touches(seg_box):
                    continue
                if (is_spec_text(seg_text) or is_material_or_finish(seg_text)
                        or reads_as_sentence(seg_text)):
                    blocked = True
                    break
            if blocked:
                break
        if blocked:
            continue
        out.append(Candidate(b, "manufacturer_brand",
                             f"mark carried across pages: {spec}", 0.8))
    return out


def oversized_wordmarks(image: Image.Image, lines: list[Line]) -> list[Candidate]:
    """Remove text that is set like a logo rather than like writing.

    A maker's mark is often a single word, lower case, in no dictionary, with
    nothing around it to say what it is - "zafferano" over "AMERICA". Every
    test that asks what a phrase *says* protects it, and rightly so: most lone
    unknown tokens are OCR noise or a finish code, and removing them all would
    wreck the specification.

    What distinguishes a logo is not what it says but how it is set. It is
    printed several times the size of the body text, which nothing in a
    schedule table is. That is a fact about the page rather than about any
    company, so it holds for a maker nobody has heard of - which is the case
    that matters, because the next package always brings one.
    """
    words = [wd for line in lines for wd in line.words if line.rotation == 0]
    if len(words) < 25:
        return []
    heights = sorted(max(1, wd.box.y1 - wd.box.y0) for wd in words)
    median_h = heights[len(heights) // 2]
    if median_h <= 0:
        return []

    w, h = image.size
    out: list[Candidate] = []
    for line in lines:
        if line.rotation != 0 or not line.words:
            continue
        text = line.text.strip()
        tokens = toks(text)
        if not (1 <= len(tokens) <= 3):
            continue
        if any(ch.isdigit() for ch in text):
            continue
        if not all(t.isalpha() and len(t) >= 4 for t in tokens):
            continue
        # A mark may well contain an ordinary word - "Group", "Design",
        # "Lighting" - so what matters is whether it contains a coined one.
        # Requiring every word to be unfamiliar threw away "HALVERN GROUP";
        # requiring none of them to be lets "SPEC NOTES" through.
        if is_ordinary_language(text):
            continue
        if any(t in HEADER_LABELS for t in tokens):
            continue
        if _is_bare_label(text) or is_material_or_finish(text) or is_place_not_company(text):
            continue
        if TECHNICAL_LABEL.match(norm(text)) or GENERIC_HEADER.match(norm(text)):
            continue
        line_h = max(1, line.box.y1 - line.box.y0)
        if line_h < median_h * 1.8:
            continue                     # set like body text, so it is text
        # Large "text" is usually not text at all: the reader hallucinates
        # letters out of a product photograph, and painting those out damages
        # the images the factory builds from. Real lettering is read
        # confidently and is shaped like a word.
        confs = [wd.conf for wd in line.words if wd.conf >= 0]
        if not confs or sum(confs) / len(confs) < 70:
            continue
        if not all(_token_is_wordlike(t) for t in tokens):
            continue
        b = line.box.pad(3).clamp(w, h)
        if sane_box(b, w, h, "manufacturer_brand"):
            out.append(Candidate(b, "manufacturer_brand",
                                 f"wordmark set at {line_h / median_h:.1f}x body: {text[:40]}",
                                 0.75))
    return out


def _needs_corroboration(text: str) -> bool:
    """An ordinary-language phrase that no other evidence supports."""
    return is_ordinary_language(text)


def _is_bare_label(phrase: str) -> bool:
    n = norm(phrase)
    if n in _ALL_FIELD_LABELS:
        return True
    for labels in list(FIELD_LABELS.values()) + [ADDRESS_LABELS]:
        for label in labels:
            if label_only(phrase, label) or label_matches(phrase, label):
                return True
    return False


def unprotected_identities(image: Image.Image, lines: list[Line]) -> list[Candidate]:
    """Remove any identity on the page that the rules do not protect.

    The engine was built the other way round: learn names from labelled fields,
    then hunt that list across the pages. Everything about that design rests on
    one assumption - that a name must be learned before it can be removed - and
    that assumption is what leaves a maker printed on a sheet. A brand named
    once, in a table cell the OCR split badly, is never learned, so it is never
    looked for, so it survives on every page it appears on and nothing in the
    report says a word about it.

    So this reads the page directly and asks of each phrase whether the rules
    protect it, rather than whether some earlier pass happened to learn it.

    It is also the pass with the least evidence behind it - no label, no column
    header, nothing but the words themselves - so it refuses a phrase built
    entirely out of ordinary English. "Sealant guidelines" and "manufacturer"
    read like names by shape alone, and removing them takes the instructions
    the factory works from. A name made of ordinary words is still removed when
    something else vouches for it: a label, a title block, a margin repetition
    or a logo, all of which are handled by other passes.
    """
    w, h = image.size
    out: list[Candidate] = []
    for line in lines:
        # Addresses are decided by the address rules, which know whose they are.
        # Left to this pass, "950 West Harbor Blvd" offers up "Harbor" - a
        # capitalised six-letter word - and punches a hole in the middle of a
        # block that is redacted as a whole elsewhere.
        if (address_score(line.text) >= 0.25
                or looks_like_city_postal(line.text)
                or SUITE_RE.search(line.text)):
            continue
        segments = line_segments(line)
        for index, (segment_text, segment_box) in enumerate(segments):
            # A value belonging to a label is the field detectors' business:
            # they know what the label means, which is the whole difference
            # between "MANUFACTURER: Veranto Lighting" and "FINISH: BLACKENED
            # BRASS". Both are two capitalised words.
            if ":" in segment_text:
                continue
            if any(segments[j][0].rstrip().endswith(":") for j in range(index)):
                continue
            phrase = re.sub(r"\s+", " ", segment_text).strip(" .,:;-")
            if not phrase or _is_bare_label(phrase):
                continue
            # Technical content is protected outright. A catalogue number can
            # read like an acronym and a finish like a brand; neither is an
            # identity and both are what the sheet exists to communicate.
            parts = toks(phrase)
            if not parts:
                continue
            # Technical content is protected outright - but a handful of words
            # are both: a maker calls itself "<NAME> LIGHTING" and the sheet
            # calls a lamp a lighting fixture. Those words are left to the
            # evidence test below rather than vetoing the phrase outright, or a
            # firm that names itself after its trade can never be removed.
            if any(part in (TECHNICAL_VOCAB - FIRM_WORDS) for part in parts):
                continue
            if any(ch.isdigit() for ch in phrase):
                continue
            # A name has a word in it. "DIA X" and "L W H" are two capitalised
            # tokens like any company; neither carries a word long enough to be one.
            if not [t for t in parts if len(t) >= 4 and t not in GENERIC_TOKENS]:
                continue
            if len(parts) == 1 and len(parts[0]) < 6:
                continue
            # Built only from ordinary English: language, not a name.
            if all(t in COMMON_WORDS or t in GENERIC_TOKENS or t in SPEC_NOTE_VOCAB
                   for t in parts):
                continue
            if not reads_as_identity(phrase):
                continue
            if _needs_corroboration(phrase):
                continue
            # OCR debris. Mirrored text off the rotated passes ("NOSUIONV" for
            # ANDERSON) reads as a plausible word but never with confidence.
            covered = [wd for wd in line.words
                       if segment_box.x0 <= (wd.box.x0 + wd.box.x1) // 2 <= segment_box.x1
                       and segment_box.y0 <= (wd.box.y0 + wd.box.y1) // 2 <= segment_box.y1]
            if not covered:
                continue
            if sum(wd.conf for wd in covered) / len(covered) < 65:
                continue
            # Default deny still needs the phrase to say something about itself.
            # Without this it reaches into spec prose, where every capitalised
            # pair of words looks exactly like a small design studio.
            # A phrase that says what it is - a firm, a property, a person -
            # is an identity wherever it stands on the page.
            declares_itself = (
                bool(set(parts) & (FIRM_WORDS | COMPANY_SUFFIXES))
                or bool(set(parts) & PROPERTY_WORDS)
                or (bool(PERSON_NAME_RE.match(phrase.strip()))
                    and not (set(parts) & (TECHNICAL_VOCAB | HEADER_LABELS | SPEC_NOTE_VOCAB)))
            )
            # A bare proper name declares nothing, and in the body of a sheet it
            # is far more often a product description than a maker: "HEXAGONAL
            # LANTERN" is shaped exactly like a small design studio and no
            # vocabulary separates them.
            #
            # Position does separate them. A title block, a letterhead and a
            # footer are where identities are printed, and they are not where a
            # factory's data lives - so in those bands a bare proper name is
            # taken as an identity. "KANSAS STAR" sits in the footer of a cover
            # sheet with nothing about the words to say it is a casino.
            in_identity_band = (segment_box.y1 < h * 0.18 or segment_box.y0 > h * 0.82
                                or segment_box.x1 < w * 0.10 or segment_box.x0 > w * 0.90)
            bare_name = (not (set(parts) & COMMON_WORDS)
                         and all(len(t) >= 3 for t in parts)
                         and (len(parts) >= 2 or len(parts[0]) >= 5))
            if not (declares_itself or (bare_name and in_identity_band)):
                continue
            b = segment_box.pad(3).clamp(w, h)
            if not sane_box(b, w, h, "manufacturer_brand"):
                continue
            out.append(Candidate(b, "manufacturer_brand",
                                 f"unprotected identity: {phrase[:60]}", 0.88))
    return out



# ---- logo/typography matchers (lifted from CLASSIFYING_v3) ---------
# A wordmark is rarely printed the way the name is written. These recover
# the common typographic forms; each carries its own gate, and the gates
# are what keep them out of ordinary specification prose.

def _wordmark_boxes(words: list[Word], lines: list[Line], phrase: str) -> list[list[Box]]:
    """Match the distinctive head of a firm name standing on its own.

    A letterhead or title-block wordmark is the brand root without the legal
    tail: "VANTA" for Vanta Studio, "ELASTIC" for Elastic Architects, "GENSLER"
    for Gensler Associates. The full name is learned from the body text, so the
    identity is known - but the mark on the page is one word, and matching the
    whole phrase finds nothing exactly where the firm is most visible.

    Restricted to a distinctive head of five characters or more, and only where
    it stands alone rather than inside a sentence, so that a firm called Elastic
    never causes the word "elastic" to be struck out of a materials note.
    """
    parts = toks(phrase)
    if len(parts) < 2:
        return []
    head = parts[0]
    if len(head) < 5:
        return []
    if head in TECHNICAL_VOCAB or head in GENERIC_TOKENS or head in SPEC_NOTE_VOCAB:
        return []

    out: list[list[Box]] = []
    for line in lines:
        line_tokens = toks(line.text)
        # Standing alone: a wordmark is its own line, or shares it with at most
        # one other token. Anything longer is prose and is left alone.
        if not (1 <= len(line_tokens) <= 2):
            continue
        for word in line.words:
            if norm(word.text).replace(" ", "") == head:
                out.append([word.box])
    return out


def _embedded_token_boxes(words: list[Word], lines: list[Line], phrase: str) -> list[list[Box]]:
    """Match a known brand fused into a longer token.

    Whole-token matching is what stops "RH" being struck out of "overhang", and
    it must stay. But it also answers "nowhere" for every place a brand is glued
    to a suffix, which on a manufacturer's own cut sheet is most of them:

        www.eurekalighting.com      sonnemanlight.com/urban-edge-sconce
        info@boyd.com               (c) 2020 SeedDesignUSA.com

    The identity is not in doubt here - it was learned from a labelled field
    elsewhere in the document. Only the token boundary differs, and a domain
    naming the manufacturer identifies the manufacturer exactly as plainly as
    the wordmark above it does.

    The gate is the root, not the context: at least five characters, not a word
    the specification vocabulary already uses, and genuinely longer than itself
    in the token that carries it. A brand that is also an ordinary English word
    never qualifies, so this cannot reach into prose.

    Digits disqualify the carrier outright. A maker names its own catalogue
    after itself - BLOOM-1209, BLOOM/4269-15 - and those are the model numbers
    the factory quotes from, which the rules keep. A domain or an address never
    needs a digit welded to the brand, so requiring the carrier to be letters
    separates the two cleanly and without knowing anything about either.
    """
    parts = toks(phrase)
    if not parts:
        return []
    roots = {"".join(parts)}
    roots.add(parts[0])
    roots = {
        root for root in roots
        if len(root) >= 5
        and root not in TECHNICAL_VOCAB
        and root not in GENERIC_TOKENS
        and root not in SPEC_NOTE_VOCAB
    }
    if not roots:
        return []

    out: list[list[Box]] = []
    for word in words:
        if any(ch.isdigit() for ch in word.text):
            continue
        flat = norm(word.text).replace(" ", "")
        for root in roots:
            if root not in flat or len(flat) <= len(root):
                continue
            # The carrier has to look like a compound - a domain, an address, a
            # handle - rather than an ordinary word that happens to open with
            # the same letters.
            if not (any(ch in word.text for ch in "./@:_-")
                    or len(flat) >= len(root) + 4
                    or len(root) >= 6):
                continue
            out.append([word.box])
            break
    return out


def _spaced_letter_boxes(words: list[Word], lines: list[Line], phrase: str) -> list[list[Box]]:
    """Match a wordmark that is set letter by letter.

    Tracking a name out - S O N D E R A, z a f f e r a n o, A M E R I C A - is
    one of the commonest things a brand does to its own mark, and it takes the
    name apart before matching ever begins: OCR returns each letter as its own
    word, no token equals the name, and the mark is reported as absent from a
    page where it is the largest thing printed.

    Rebuilding it at match time rather than inventing words for the page keeps
    the recovered spelling out of everything else that reads words. A run
    has to be at least four single letters, so ordinary initials and dimension
    callouts cannot add up to a name by accident.
    """
    target = "".join(toks(phrase))
    head = (toks(phrase) or [""])[0]
    wanted = {t for t in (target, head) if len(t) >= 5}
    if not wanted:
        return []

    out: list[list[Box]] = []
    for line in lines:
        run: list[Word] = []
        for word in list(line.words) + [None]:
            single = word is not None and len(norm(word.text).replace(" ", "")) == 1
            if single:
                run.append(word)
                continue
            if len(run) >= 4:
                letters = "".join(norm(w.text).replace(" ", "") for w in run)
                for goal in wanted:
                    if letters == goal:
                        out.append([w.box for w in run])
                        break
                    # OCR reads a tracked-out capital I as a bar and an O as a
                    # zero often enough that an exact run is the exception.
                    if (abs(len(letters) - len(goal)) <= 1
                            and difflib.SequenceMatcher(
                                None, letters, goal).ratio() >= 0.85):
                        out.append([w.box for w in run])
                        break
            run = []
    return out



def _phrase_boxes_across_lines(words: list[Word], lines: list[Line], phrase: str) -> list[list[Box]]:
    """Locate an exact identity even when it wraps across adjacent lines.

    This is the generic fix for cases such as ``Notify Pierre`` on one line and
    ``& Co`` on the next. Returned groups stay line-local, so a wrapped name
    creates two small redaction boxes instead of one huge rectangle.
    """
    target = toks(phrase)
    if not target:
        return []
    joined = "".join(target)
    out: list[list[Box]] = []

    # Squashed wordmarks, e.g. DLRGROUP for "DLR Group".
    if len(joined) >= 6:
        for line in lines:
            for word in line.words:
                if norm(word.text).replace(" ", "") == joined:
                    out.append([word.box])

    ordered = sorted(lines, key=lambda l: (l.rotation, l.box.y0, l.box.x0))
    flat: list[tuple[str, Word, int]] = []
    for li, line in enumerate(ordered):
        for word in line.words:
            for tok in toks(word.text):
                flat.append((tok, word, li))
    vals = [x[0] for x in flat]
    n = len(target)
    for i in range(0, len(vals) - n + 1):
        if vals[i:i+n] != target:
            continue
        slice_ = flat[i:i+n]
        line_ids = sorted({x[2] for x in slice_})
        if len(line_ids) > 2 or (line_ids and line_ids[-1] - line_ids[0] > 1):
            continue
        if len(line_ids) == 2:
            a, b = ordered[line_ids[0]], ordered[line_ids[1]]
            gap = b.box.y0 - a.box.y1
            if gap > max(a.box.y1-a.box.y0, b.box.y1-b.box.y0) * 3.0:
                continue
        by_line: dict[int, list[Box]] = {}
        for _, word, li in slice_:
            by_line.setdefault(li, []).append(word.box)
        out.extend(by_line[li] for li in sorted(by_line))
    return out







def boxes_for_phrase_all(words: list[Word], phrase: str) -> list[list[Box]]:
    """Every occurrence of an exact phrase, not just the first.

    `boxes_for_phrase` returns on its first hit, which is correct for pulling a
    single field value but wrong for hunting a name: a firm printed three times
    on a sheet was redacted once and left standing twice, and the residual check
    then reported it as a leak on every page.
    """
    target = toks(phrase)
    if not target:
        return []
    flat: list[tuple[str, int]] = []
    for i, w in enumerate(words):
        for t in toks(w.text):
            flat.append((t, i))
    vals = [t for t, _ in flat]
    out: list[list[Box]] = []
    seen: set[tuple] = set()
    i = 0
    while i <= len(vals) - len(target):
        if vals[i:i + len(target)] == target:
            idx = sorted({flat[j][1] for j in range(i, i + len(target))})
            boxes = [words[j].box for j in idx]
            key = tuple((b.x0, b.y0, b.x1, b.y1) for b in boxes)
            if key not in seen:
                seen.add(key)
                out.append(boxes)
            i += len(target)
            continue
        i += 1
    return out


def _phrase_boxes_any_order(words: list[Word], lines: list[Line], phrase: str) -> list[list[Box]]:
    """Match a name whose words arrive in any order.

    Reading order is not something the page guarantees. A wordmark set
    vertically, a two-column title block, a logo stacked over its own strapline
    and a table cell split by OCR all deliver the same name with the words in a
    different sequence - "GROUP DLR", "MILLER ANDERSON", "LIGHTING SONNEMAN".
    Exact matching answers "nowhere" for every one of them.

    So the tokens are compared as a set over a sliding window of adjacent words.
    Adjacency is what keeps this honest: the same words scattered across a page
    of prose never form one window, so this cannot assemble a name out of
    unrelated text the way a bag-of-words match over the whole page would.
    """
    target = toks(phrase)
    n = len(target)
    if n < 2:
        return []                       # a single token has only one order
    wanted = sorted(target)
    if len(set(wanted)) < 2:
        return []                       # too weak to be evidence

    out: list[list[Box]] = []
    seen: set[tuple] = set()
    for line in lines:
        flat: list[tuple[str, Word]] = []
        for word in line.words:
            for tok in toks(word.text):
                flat.append((tok, word))
        for i in range(0, len(flat) - n + 1):
            window = flat[i:i + n]
            if sorted(t for t, _ in window) != wanted:
                continue
            boxes = list(dict.fromkeys(w.box for _, w in window))
            key = tuple(sorted((b.x0, b.y0, b.x1, b.y1) for b in boxes))
            if key in seen:
                continue
            seen.add(key)
            out.append(boxes)
    return out



def visual_rows(words: list[Word]) -> list[Line]:
    """Rebuild rows from word geometry, ignoring OCR's own line grouping.

    OCR splits one printed row into several "lines" whenever a table rule, a
    wide gap or a change of weight interrupts it - which is how "DLR" ends up in
    a different line from "GROUP" while sitting beside it on the page. Matching
    within OCR lines then finds neither. Rows built from geometry do not care
    where the engine drew its boundaries.
    """
    horizontal = [w for w in words if w.rotation == 0]
    if not horizontal:
        return []
    rows: list[list[Word]] = []
    for word in sorted(horizontal, key=lambda z: (z.box.y0, z.box.x0)):
        height = max(1, word.box.y1 - word.box.y0)
        centre = (word.box.y0 + word.box.y1) / 2
        placed = False
        for row in rows:
            rc = sum((w.box.y0 + w.box.y1) / 2 for w in row) / len(row)
            if abs(rc - centre) <= height * 0.6:
                row.append(word)
                placed = True
                break
        if not placed:
            rows.append([word])
    return [Line(sorted(r, key=lambda z: z.box.x0)) for r in rows]



def _near_miss_boxes(words: list[Word], lines: list[Line], phrase: str) -> list[list[Box]]:
    """Match a known name that OCR got wrong by a single character.

    "AC AUBURN" comes back as "AG AUBURN", "CURREY" as "CURREV". The name is not
    in doubt - it was learned from a labelled field or a running header - and
    only one glyph differs, so exact matching reports it absent on exactly the
    pages where it is printed largest.

    Deliberately narrow, because this is the one rung with no structural gate:
    at most one token may differ, by at most one edit, and every other token of
    the name has to match exactly. A single-token name is never matched this
    way - there would be nothing left to corroborate it.
    """
    target = toks(phrase)
    if len(target) < 2 or len("".join(target)) < 8:
        return []

    def close(a: str, b: str) -> bool:
        if a == b:
            return True
        if len(a) < 2 or len(b) < 2 or abs(len(a) - len(b)) > 1:
            return False
        return difflib.SequenceMatcher(None, a, b).ratio() >= (len(a) - 1) / max(len(a), len(b))

    out: list[list[Box]] = []
    seen: set[tuple] = set()
    for line in list(lines) + visual_rows(words):
        flat: list[tuple[str, Word]] = []
        for word in line.words:
            for tok in toks(word.text):
                flat.append((tok, word))
        n = len(target)
        for i in range(0, len(flat) - n + 1):
            window = flat[i:i + n]
            wrong = 0
            ok = True
            for (tok, _), want in zip(window, target):
                if tok == want:
                    continue
                wrong += 1
                if wrong > 1 or not close(tok, want):
                    ok = False
                    break
            if not ok or wrong == 0:
                continue                      # exact hits belong to the exact rung
            # The tokens that did match have to carry real weight, or a
            # one-character slip on a short token is the whole match.
            exact_len = sum(len(tok) for (tok, _), want in zip(window, target) if tok == want)
            if exact_len < 3:
                continue
            boxes = list(dict.fromkeys(w.box for _, w in window))
            key = tuple(sorted((b.x0, b.y0, b.x1, b.y1) for b in boxes))
            if key not in seen:
                seen.add(key)
                out.append(boxes)
    return out


def _joined_token_boxes(words: list[Word], lines: list[Line],
                        phrase: str) -> list[list[Box]]:
    """A name known without spaces, printed with them.

    The ladder already copes with a spaced name printed solid, which is how a
    logo sets it: "DLR GROUP" as "DLRGROUP". A domain arrives the other way
    round. "andersonmiller.com" gives the name with the spaces already gone,
    and the sheet prints it "ANDERSON MILLER", so every rung that compares
    token against token misses it.

    Joining consecutive tokens and comparing the run is the same test in the
    other direction. Two to four tokens, because a name set as a mark is short
    and a longer window would start joining unrelated cells.
    """
    target = re.sub(r"[^a-z0-9]", "", norm(phrase))
    if len(target) < 6:
        return []
    out: list[list[Box]] = []
    for line in lines:
        items = line.words
        for start in range(len(items)):
            joined = ""
            for size in range(1, 5):
                if start + size > len(items):
                    break
                joined += re.sub(r"[^a-z0-9]", "", norm(items[start + size - 1].text))
                if size == 1:
                    continue          # a single token is the exact rung's job
                if joined == target:
                    out.append([wd.box for wd in items[start:start + size]])
                    break
                if len(joined) >= len(target):
                    break
    return out


def match_ladder(words: list[Word], lines: list[Line], phrase: str,
                 strict: bool = False) -> list[list[Box]]:
    """Find every printed form of a known name on the page.

    Once a name is known, the job is to find *all* of it. An earlier version
    stopped at the first rung that hit, which meant a page where the plain form
    matched never got the letter-spaced logo in its own footer: the same firm
    was redacted three times and left standing twice on one sheet.

    So the exact-geometry rungs all run and their results accumulate. The looser
    typographic rungs run too - each carries its own gate (a wordmark head must
    stand on a line of its own, an embedded root must be distinctive, a spaced
    run must be at least four letters), and those gates, not the ordering, are
    what keep them out of prose. There is deliberately no fuzzy rung: it is the
    one form of matching with no structural gate, and this ladder now runs every
    rung rather than stopping at the first, so a fuzzy pass would fire on pages
    the tight rungs had already handled correctly.
    """
    out: list[list[Box]] = []
    seen: set[tuple] = set()

    def add(groups):
        for g in groups or []:
            key = tuple(sorted((b.x0, b.y0, b.x1, b.y1) for b in g))
            if key not in seen:
                seen.add(key)
                out.append(g)

    add(boxes_for_phrase_all(words, phrase))
    add(_phrase_boxes_across_lines(words, lines, phrase))
    add(_phrase_boxes_any_order(words, lines, phrase))
    add(_joined_token_boxes(words, lines, phrase))

    # Rows rebuilt from geometry, for OCR splitting one printed row into several.
    rows = visual_rows(words)
    if rows:
        row_words = [w for r in rows for w in r.words]
        add(boxes_for_phrase_all(row_words, phrase))
        add(_phrase_boxes_any_order(row_words, rows, phrase))
        add(_joined_token_boxes(row_words, rows, phrase))

    if strict:
        # An entry that is also an ordinary word gets exact forms only.
        return out

    add(_wordmark_boxes(words, lines, phrase))
    add(_spaced_letter_boxes(words, lines, phrase))
    add(_embedded_token_boxes(words, lines, phrase))
    add(_near_miss_boxes(words, lines, phrase))
    return out


def gazetteer_candidates(image: Image.Image, lines: list[Line], names: dict) -> list[Candidate]:
    """Hunt known brand and firm names.

    A recall aid, not the mechanism: nothing depends on a name being in here.
    It exists so that a maker printed only as a logo, or split badly by OCR in
    the one cell that names it, is still found.
    """
    w, h = image.size
    out: list[Candidate] = []
    for category, entries in (("manufacturer_brand", names["manufacturer_brand"]),
                              ("design_firm", names["design_firm"])):
        for entry in sorted(entries, key=lambda e: (-len(e), e)):
            parts = toks(entry)
            if not parts:
                continue
            # A single token that is ordinary technical vocabulary is not a mark.
            if len(parts) == 1 and parts[0] in TECHNICAL_VOCAB:
                continue
            # A two-letter entry cannot be told from an abbreviation: "RH" is
            # Restoration Hardware and it is also right-hand. Matching it as a
            # bare token strikes the abbreviation out of the specification, so a
            # short entry only counts when it is written with a company word.
            if len("".join(parts)) < 3 and not (set(parts) & (FIRM_WORDS | COMPANY_SUFFIXES)):
                continue
            strict = entry in STRICT_MATCH_ONLY
            # A name being talked about is not a mark - but that is only true of
            # entries that are also ordinary English. "Refer to DLR GROUP FFE
            # specifications" names the firm as plainly as its letterhead does,
            # and skipping prose there left it standing on every sheet.
            ambiguous = strict or len(parts) < 2
            usable = ([l for l in lines if not PROSE_MARKERS.search(l.text)]
                      if ambiguous else list(lines))
            if not usable:
                continue
            flat = [wd for l in usable for wd in l.words]
            for group in match_ladder(flat, usable, entry, strict):
                for b in split_line_boxes(group, w, h, category):
                    out.append(Candidate(b, category, f"gazetteer:{entry}", 0.95))
    return out




def _join_letter_runs(parts: list[str]) -> list[str]:
    """Rejoin runs of single letters: ['c','o','m','p','a','n','y'] -> ['company'].

    Tracking a word out letter by letter is ordinary logo typography, and it
    takes the word apart before any vocabulary test can recognise it.
    """
    def single(token: str) -> str | None:
        """The letter this token represents, if it is one letter.

        A tracked-out capital comes back doubled often enough to matter - OCR
        reads "C" as "Cc" and "O" as "Oo" when the glyph is isolated and wide -
        so a short token of one repeated letter counts as that letter.
        """
        if not token.isalpha():
            return None
        if len(token) == 1:
            return token
        if len(token) == 2 and token[0] == token[1]:
            return token[0]
        return None

    out: list[str] = []
    run: list[str] = []
    for part in parts:
        letter = single(part)
        if letter is not None:
            run.append(letter)
            continue
        if len(run) >= 3:
            out.append("".join(run))
        else:
            out.extend(run)
        run = []
        out.append(part)
    if len(run) >= 3:
        out.append("".join(run))
    else:
        out.extend(run)
    return out


def extend_to_strapline(cands: list[Candidate], lines: list[Line],
                        w: int, h: int) -> list[Candidate]:
    """Take the second line of a wordmark along with the first.

    A logo is often set over two lines - "CURREY" above "& COMPANY", a name
    above "DESIGN GROUP" - and matching finds only the distinctive half, so the
    mark is left half-standing on the page.

    Works over words rather than lines: a letter-spaced strapline comes back
    from OCR as one line per letter, so there is no line to test. The trailing
    words are made entirely of company vocabulary, which is both why matching
    skipped them and why they are safe to take - a run containing nothing but
    "and", "company", "group", "studio" carries no technical data.
    """
    identity = {"design_firm", "manufacturer_brand", "repeated_identity", "project_name"}
    marks = [c for c in cands if c.category in identity]
    if not marks:
        return []

    company_words = (FIRM_WORDS | GENERIC_TOKENS | PROPERTY_WORDS
                     | {"and", "the", "renovation", "remodel", "refurbishment", "phase"})
    words = [wd for l in lines if l.rotation == 0 for wd in l.words]
    out: list[Candidate] = []
    for c in marks:
        mark_h = max(1, c.box.y1 - c.box.y0)
        band = [wd for wd in words
                if c.box.y1 <= (wd.box.y0 + wd.box.y1) / 2 <= c.box.y1 + mark_h * 2.5
                and min(c.box.x1, wd.box.x1) - max(c.box.x0, wd.box.x0) > 0]
        if not band:
            continue
        band.sort(key=lambda wd: wd.box.x0)
        parts = _join_letter_runs([t for wd in band for t in toks(wd.text)])
        if not parts or len(parts) > 4:
            continue
        if not all(p in company_words for p in parts):
            continue
        b = union_boxes([wd.box for wd in band]).pad(3).clamp(w, h)
        if sane_box(b, w, h, c.category):
            out.append(Candidate(b, c.category,
                                 f"wordmark strapline: {' '.join(parts)[:40]}", 0.9))
    return out



#: Words that stop an identity redaction from growing any further. These are the
#: fields a factory quotes from; everything else on a line carrying an identity
#: is part of that identity's block - a strapline, a tagline, a division, the
#: address that follows it.
_SPEC_STOP_WORDS = FINISH_MATERIAL_VOCAB | {
    "model", "models", "item", "items", "sku", "part", "parts", "catalog",
    "catalogue", "series", "dimensions", "dimension", "size", "sizes",
    "height", "width", "depth", "diameter", "length", "weight", "finish",
    "finishes", "material", "materials", "lamp", "lamping", "wattage", "watt",
    "watts", "voltage", "volt", "volts", "qty", "quantity", "socket", "cord",
    "mounting", "mount", "cct", "cri", "kelvin", "lumens", "dimmer", "dimming",
    "product", "description", "type", "quote", "price", "cost", "each",
}

_MODEL_NUMBER_RE = re.compile(r"(?i)\A[a-z]{0,5}[-/]?\d{2,}[a-z0-9\-/.]*\Z")


_TLD_WORDS = {"com", "net", "org", "io", "co", "us", "uk", "ca", "info", "biz"}


def _continues_contact(text: str) -> bool:
    """Is this word plausibly the rest of an email address or URL?

    An address broken by a narrow column resumes as a fragment - "ighting.com",
    "co", "@urbanelectric" - never as an ordinary word. Requiring that shape
    keeps the growth inside the contact rather than letting it walk into the
    specification printed alongside.
    """
    t = (text or "").strip().strip("|").strip()
    if not t:
        return False
    if "@" in t or t.lower() in _TLD_WORDS:
        return True
    if CONTACT_FRAGMENT_RE.search(t):
        return True
    # A dotted or slashed run with no spaces, as a broken URL leaves it.
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._%+\-/]*[./][A-Za-z0-9._%+\-/]*", t))


def _stops_identity_growth(text: str) -> bool:
    """Would swallowing this word cost the factory something it quotes from?"""
    raw = (text or "").strip()
    for tok in toks(text):
        if tok in _SPEC_STOP_WORDS:
            return True
    # A name is printed as a capitalised noun phrase. A lower-case word is
    # running text, so growth has left the name and entered the description -
    # which is what ate item descriptions when only spec vocabulary stopped it.
    letters = re.sub(r"[^A-Za-z]", "", raw)
    if letters and letters[0].islower():
        return True
    if _DIMENSION_RE.search(raw):
        return True
    # A bare run of digits is not a catalogue number - those carry a prefix or
    # a separator (CA01-900, LF-102, 5900-0041). Treating one as a model number
    # is what left postcodes and suite numbers standing beside a redaction.
    if raw.isdigit():
        return False
    return bool(_MODEL_NUMBER_RE.match(raw))


def widen_to_whole_identity(cands: list[Candidate], lines: list[Line],
                            w: int, h: int) -> list[Candidate]:
    """Grow each identity redaction out to the whole printed value.

    Matching finds the words it recognises. What is printed is a whole value: a
    name with a division under it, the address that follows it, the mangled
    half of a logo that matched nothing. Removing only the recognised words
    leaves the rest standing, which is of no use at all - half an address still
    says where the company is:

        Mesquite, NV 89027   ->   ||||||||| NV 89027

    That example is also why this walks *geometric* rows rather than the OCR's
    own lines. Tesseract had split that one printed row into two line objects,
    so every pass that widened along a line was structurally unable to reach
    the second half of it, whatever it knew about the name.

    Growth is bounded three ways: by the row, so it can never reach the row
    above or below; by a horizontal gap wide enough to be a column break, so a
    value never bleeds into the field beside it; and by the first word the
    factory quotes from - a model number, a dimension, a finish, or any
    lower-case word, since running text is a description and not a name.
    """
    # "origin_block" is deliberately absent: that pass already worked out which
    # column the block occupies and covered whole rows of it, so widening it
    # again can only push it sideways into the next column.
    identity = {"design_firm", "manufacturer_brand", "repeated_identity",
                "project_name", "rep_name", "address",
                "email", "phone", "source_website"}
    protected = spec_regions(lines)
    marks = [c for c in cands if c.category in identity
             and (c.category in _HARD_CATEGORIES
                  or not _inside_spec(c.box, protected))]
    if not marks:
        return []

    horiz_words = [wd for l in lines for wd in l.words if l.rotation == 0]
    rows = visual_rows(horiz_words) + [l for l in lines if l.rotation != 0]

    out: list[Candidate] = []
    for row in rows:
        words = sorted(row.words, key=lambda wd: wd.box.x0)
        if not words:
            continue
        heights = sorted(max(1, wd.box.y1 - wd.box.y0) for wd in words)
        median_h = heights[len(heights) // 2]
        # What counts as a column break is relative to how this row is set. A
        # fixed threshold is too coarse for a dense schedule table, where the
        # gap between columns is smaller than the gap between words in a
        # loosely set title block - and crossing one drags a vendor's details
        # across into the item description beside them.
        gaps = sorted(g for g in
                      (words[i + 1].box.x0 - words[i].box.x1
                       for i in range(len(words) - 1)) if g > 0)
        if gaps:
            typical = gaps[len(gaps) // 2]
            column_gap = max(int(typical * 2.5) + 4, int(median_h * 1.2))
        else:
            column_gap = max(30, median_h * 4)

        def blocked(i: int, j: int, contact: bool = False) -> bool:
            """Is the step from word i to word j a column break or spec text?"""
            gap = words[j].box.x0 - words[i].box.x1 if j > i else \
                  words[i].box.x0 - words[j].box.x1
            if gap > column_gap:
                return True
            text = words[j].text
            if _is_bare_label(text):
                return True
            # An email or a web address is lower case and full of dots by
            # nature, so the tests that stop growth entering a description stop
            # it half way through a URL instead - leaving "...ighting.com"
            # legible beside the redacted half. But growth may only continue
            # over what is plausibly the rest of that address: letting it run
            # over ordinary words carried it out of the contact column and into
            # the item description beside it, taking the dimensions with it.
            if contact:
                return not _continues_contact(text)
            return _stops_identity_growth(text)

        # Never grow a match that sits inside a sentence. Growth exists for
        # title blocks and table cells, where OCR breaks one printed name into
        # pieces. In running text the name is already whole, and the words
        # around it are the instruction - so widening there takes the sentence
        # and leaves the reader with "PROVIDE ALL ... PREAMBLE" painted out.
        # An all-capitals note gives no case signal, which is why the
        # word-by-word tests could not catch this on their own.
        if reads_as_sentence(row.text):
            continue

        row_h = max(1, row.box.y1 - row.box.y0)
        for c in marks:
            # A mark far taller than this row is not a word on it - it is a
            # box from a rotated line crossing the page. Letting one seed
            # growth here grew it sideways along every row it crossed.
            if (c.box.y1 - c.box.y0) > row_h * 2:
                continue
            covered = [i for i, wd in enumerate(words)
                       if min(c.box.x1, wd.box.x1) - max(c.box.x0, wd.box.x0) > 0
                       and min(c.box.y1, wd.box.y1) - max(c.box.y0, wd.box.y0) > 0]
            if not covered:
                continue
            lo, hi = min(covered), max(covered)
            is_contact = c.category in _HARD_CATEGORIES and c.category != "address"
            while lo - 1 >= 0 and not blocked(lo, lo - 1, is_contact):
                lo -= 1
            while hi + 1 < len(words) and not blocked(hi, hi + 1, is_contact):
                hi += 1
            if lo == min(covered) and hi == max(covered):
                continue                       # nothing to add
            b = union_boxes([wd.box for wd in words[lo:hi + 1]]).pad(3).clamp(w, h)
            if not sane_box(b, w, h, c.category):
                continue
            grown = " ".join(wd.text for wd in words[lo:hi + 1])
            out.append(Candidate(b, c.category,
                                 f"whole value: {grown[:60]}", 0.9))
    return out


def apply_allowlist(cands: list[Candidate], allow: set) -> list[Candidate]:
    """Drop anything the operator has said must never be removed ('keep:')."""
    if not allow:
        return cands
    kept = []
    for c in cands:
        value = c.reason.partition(":")[2]
        if value and norm(value) in allow:
            continue
        kept.append(c)
    return kept


def dedupe(items: list[Candidate]) -> list[Candidate]:
    """Drop overlapping duplicates, keeping the box that covers more.

    Order matters here and used to be wrong. Sorting by position meant a narrow
    match was seen first and the wider box containing it was discarded as a
    duplicate - so widening an identity out to its whole block was silently
    undone, and "Jordan Smith" came back as "Smith". The larger box is
    considered first, so what survives is the one that covers the identity.
    """
    out: list[Candidate] = []
    for c in sorted(items, key=lambda x: (-x.box.area, x.box.y0, x.box.x0, x.category)):
        dup = False
        for e in out:
            if c.category != e.category:
                continue
            ix0, iy0 = max(c.box.x0, e.box.x0), max(c.box.y0, e.box.y0)
            ix1, iy1 = min(c.box.x1, e.box.x1), min(c.box.y1, e.box.y1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if inter / max(1, min(c.box.area, e.box.area)) > .75:
                dup = True
                break
        if not dup:
            out.append(c)
    return sorted(out, key=lambda x: (x.box.y0, x.box.x0, x.category))

# -------------------------- local vision -------------------------------

def vision_candidates(image: Image.Image, words: list[Word], learned, model: str, url: str, timeout: int):
    """Returns (candidates, notes).

    `notes` records what vision declined to do - low confidence, an oversized
    box, its own free-text uncertainties. None of it is a leak, so none of it
    belongs in the review reason.
    """
    ow,oh=image.size
    scale=min(1.0,1400/max(ow,oh))
    vis=image if scale==1 else image.resize((round(ow*scale),round(oh*scale)))
    buf=io.BytesIO(); vis.save(buf,"JPEG",quality=88)

    known=[]
    for cat in ("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity"):
        for value in sorted(learned[cat]):
            aliases=distinctive_aliases(value) if cat in {"design_firm","manufacturer_brand"} else [value]
            known.append(f"{cat}: {value}" + (f" (logo may show: {', '.join(aliases[1:])})" if len(aliases)>1 else ""))

    prompt=f"""
You redact lighting specification PDFs. Return JSON only.

REMOVE, with TIGHT boxes only:
- project_name: project/client/property title or project name. Project names MUST be removed.
- design_firm: design/specifier/architect/interior/lighting design firm name or logo.
- manufacturer_brand: original manufacturer/brand name or logo.
- rep_name: individual rep/contact person name.
- phone, email, source_website.
- address: ALL physical/mailing addresses, including project/hotel/property/design-firm/manufacturer addresses.
  Redact the COMPLETE address: street line, suite/unit, city, state/province, ZIP/postal code.
  If the address spans multiple lines, return separate tight boxes for each line rather than one huge box.
- origin_block: a design/manufacturer/source logo or origin/contact block in a header/footer or on an embedded source sheet.

KEEP:
- project number, item number, sheet number, dates, revisions
- product/item/category/description
- MODEL #, MODEL NAME
- dimensions, finish, material, mounting, weight, electrical/lamp data, quantities, certification
- drawings and fixture/product images themselves

Critical rules:
- Never black out a whole technical row/column when only a name/logo is sensitive.
- Never redact generic words such as Manufacturer, Product, Model, Description, Notes.
- If a logo has symbol + wordmark, box the complete logo only.
- A manufacturer logo inside an embedded spec sheet is sensitive even when the model/spec data around it must stay.
- If unsure, put the item in uncertainties instead of guessing a large box.
- boxes are [x0,y0,x1,y1] normalized 0..1000.

Known sensitive identities learned from this PDF:
{chr(10).join(known) if known else '(none)'}

JSON:
{{"redactions":[{{"category":"project_name|design_firm|manufacturer_brand|rep_name|phone|email|source_website|address|origin_block","text":"visible text/logo","box":[0,0,0,0],"confidence":0.0}}],"uncertainties":["reason"]}}
""".strip()

    schema={
        "type":"object","properties":{
            "redactions":{"type":"array","items":{"type":"object","properties":{
                "category":{"type":"string","enum":sorted(VISION_CATEGORIES)},
                "text":{"type":"string"},"box":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4},
                "confidence":{"type":"number"}},"required":["category","text","box","confidence"]}},
            "uncertainties":{"type":"array","items":{"type":"string"}}
        },"required":["redactions","uncertainties"]
    }
    payload={"model":model,"stream":False,"think":False,"keep_alive":"15m","format":schema,
             "options":{"temperature":0,"num_ctx":8192,"num_predict":1400},
             "messages":[{"role":"user","content":prompt,"images":[base64.b64encode(buf.getvalue()).decode()]}]}
    req=urllib.request.Request(url.rstrip("/")+"/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as resp:
        body=json.loads(resp.read().decode())
    content=(body.get("message") or {}).get("content") or ""
    if not content.strip(): raise RuntimeError("Ollama returned empty message.content")
    result=json.loads(content)

    out=[]; uncertainty=[str(x) for x in result.get("uncertainties",[])]
    horizontal=[w for w in words if w.rotation==0]
    for r in result.get("redactions",[]):
        cat=r.get("category")
        if cat not in VISION_CATEGORIES: continue
        conf=float(r.get("confidence",0))
        if conf<.78:
            uncertainty.append(f"low-confidence vision {cat}: {r.get('text','')}"); continue
        vals=r.get("box") or []
        if len(vals)!=4: continue
        x0,y0,x1,y1=vals
        b=Box(round(ow*x0/1000),round(oh*y0/1000),round(ow*x1/1000),round(oh*y1/1000)).clamp(ow,oh)
        if not sane_box(b,ow,oh,"origin_block" if cat=="origin_block" else cat):
            uncertainty.append(f"rejected oversized/unsafe vision box {cat}: {r.get('text','')}"); continue

        # Snap readable identities to OCR; raw rectangles are mainly for logos/origin blocks.
        rtext=clean_entity(str(r.get("text","")))
        inside=[wd for wd in horizontal if b.x0 <= (wd.box.x0+wd.box.x1)//2 <= b.x1 and b.y0 <= (wd.box.y0+wd.box.y1)//2 <= b.y1]
        snapped=boxes_for_phrase(inside,rtext) if rtext else []
        if snapped and cat!="origin_block":
            b=union_boxes(snapped).pad(3).clamp(ow,oh)
        elif cat not in {"origin_block","design_firm","manufacturer_brand","address"} and b.area/(ow*oh)>.012:
            uncertainty.append(f"unsnapped vision text box rejected {cat}: {rtext}"); continue

        # Reject unsnapped boxes that cover multiple technical labels.
        inside_text=" ".join(wd.text for wd in inside)
        technical_hits=len(re.findall(r"(?i)\b(?:model|dimensions?|finish|lamp|wattage|voltage|description|product|quantity|mounting|technical\s+data|specification|installation)\b",inside_text))
        if technical_hits>=2 and not snapped:
            uncertainty.append(f"vision box overlaps technical data; rejected {cat}: {rtext}"); continue
        out.append(Candidate(b.pad(2).clamp(ow,oh),cat,f"vision:{rtext}",conf))
    return dedupe(out),uncertainty

# ------------------------------ QA ------------------------------------


REVIEW_COLOURS = {
    "project_name": (0, 120, 220), "design_firm": (200, 0, 0),
    "manufacturer_brand": (220, 100, 0), "rep_name": (150, 0, 180),
    "address": (0, 150, 90), "phone": (120, 120, 0), "email": (120, 120, 0),
    "source_website": (120, 120, 0), "origin_block": (90, 90, 90),
    "repeated_identity": (0, 90, 160),
}


def build_review_image(image: Image.Image, cands: list[Candidate],
                       leaks: list[str]) -> Image.Image:
    """Outline what was removed so a reviewer can check it in seconds.

    NOTE: this draws on the ORIGINAL page, not the redacted one, so the text
    under a box is still legible here by design. Never OCR a review PDF to
    judge redaction quality - it will report every identity as surviving.
    """
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out, "RGBA")
    try:
        font = ImageFont.load_default(size=max(11, out.width // 90))
    except TypeError:
        font = ImageFont.load_default()
    for c in cands:
        colour = REVIEW_COLOURS.get(c.category, (200, 0, 0))
        b = c.box.clamp(*out.size)
        draw.rectangle((b.x0, b.y0, b.x1, b.y1), fill=colour + (55,),
                       outline=colour + (255,), width=2)
        label = c.category if c.confidence >= 0.85 else f"{c.category} ?{c.confidence:.2f}"
        draw.text((b.x0, max(0, b.y0 - 14)), label, fill=colour + (255,), font=font)
    if leaks:
        h = max(26, out.height // 34)
        draw.rectangle([0, 0, out.width, h], fill=(220, 40, 40, 220))
        draw.text((8, 5), "REVIEW: " + "; ".join(leaks)[:180],
                  fill=(255, 255, 255, 255), font=font)
    return out


def redact_image(image: Image.Image, cands: list[Candidate]) -> Image.Image:
    out=image.copy(); d=ImageDraw.Draw(out)
    for c in cands:
        b=c.box.clamp(*out.size); d.rectangle((b.x0,b.y0,b.x1,b.y1),fill="white")
    return out


def identity_targets(learned, cands: list["Candidate"]) -> list[str]:
    """Strings worth hunting for in the redacted raster.

    Only phrases that actually read as identities. Without this filter the
    learner's furniture ("DRAWING", "Lighting", "DESIGNER") is reported as a
    leak on every page and buries the handful of real ones.
    """
    out: set[str] = set()
    for cat in ("project_name", "design_firm", "manufacturer_brand", "rep_name", "repeated_identity"):
        out |= set(learned.get(cat, ()))
    for c in cands:
        head, _, value = c.reason.partition(":")
        if head in ("entity", "field", "gazetteer") and value:
            out.add(value)

    for value in list(out):
        out |= set(distinctive_aliases(value))

    vocab = TECHNICAL_VOCAB | HEADER_LABELS | GENERIC_TOKENS
    keep = []
    for value in out:
        words = toks(value)
        if not words or len(norm(value)) < 5:
            continue
        if all(w in vocab or w.isdigit() for w in words):
            continue  # page furniture, not a name
        keep.append(value)
    return sorted(keep)


#: A populated sensitive form field left legible after compositing.
_SENSITIVE_FORM_RESIDUAL_RE = re.compile(
    r"(?im)^\s*(?:project\s+name|project\s+title|design\s+firm|designer|interior\s+designer|"
    r"lighting\s+designer|architect|specifier|manufacturer|mfr|mfg|brand|"
    r"sales\s+rep|representative|rep|contact\s+name|attn|attention|"
    r"project\s+address|hotel\s+address|property\s+address|mailing\s+address|"
    r"office\s+address|address)[ \t]*[:#-][ \t]*(?P<value>\S[^\n]*)$"
)


def residual_check(image: Image.Image, targets: list[str]) -> list[str]:
    """Re-read the redacted raster and report identity that survived.

    Everything returned here is a genuine leak. Machine chatter belongs in
    `notes`, never in this list.
    """
    text = pytesseract.image_to_string(image, config="--psm 11")
    n = norm(text)
    problems: list[str] = []
    if EMAIL_RE.search(text):
        problems.append("email still OCR-visible")
    if URL_RE.search(text):
        problems.append("website still OCR-visible")
    for raw_line in text.splitlines():
        if looks_like_address_line(raw_line):
            problems.append(f"address still OCR-visible: {raw_line.strip()}")

    # A sensitive field whose value is still populated after compositing.
    vocab = TECHNICAL_VOCAB | HEADER_LABELS
    for m in _SENSITIVE_FORM_RESIDUAL_RE.finditer(text):
        value = clean_entity(m.group("value"))
        words = toks(value)
        if not words or len(norm(value)) < 3:
            continue
        if is_placeholder_value(value):
            continue
        if all(w in vocab or w.isdigit() for w in words):
            continue  # a bare column heading under a label, not a value
        # A label followed by an instruction is not a leak. "DESIGNER: NO BULBS
        # SHOULD BE PROVIDED" and "Mfr: PURCHASER TO SELECT" name nobody, and
        # reporting them buries the addresses that really did survive.
        if not reads_as_identity(value):
            continue
        problems.append(f"sensitive field still populated: {m.group(0).strip()[:80]}")

    for value in targets:
        nv = norm(value)
        if len(nv) >= 5 and nv in n:
            problems.append(f"identity still OCR-visible: {value}")
    return list(dict.fromkeys(problems))


MAX_OUTPUT_BYTES = 7_000_000  # strict decimal 7 MB cap

def _save_pdf_attempt(images: list[Image.Image], path: Path, dpi: int, scale: float, quality: int):
    prepared=[]
    try:
        for im in images:
            x=im.convert("RGB")
            if scale < 0.999:
                nw=max(1, round(x.width*scale))
                nh=max(1, round(x.height*scale))
                x=x.resize((nw,nh), Image.Resampling.LANCZOS)
            prepared.append(x)
        effective_dpi=max(72, round(dpi*scale))
        prepared[0].save(
            path, "PDF", save_all=True, append_images=prepared[1:],
            resolution=effective_dpi, quality=quality, optimize=True, subsampling=2
        )
    finally:
        prepared.clear()

def save_pdf(images: list[Image.Image], path: Path, dpi: int):
    """Save image-only PDF and never allow output to exceed 7 MB."""
    path.parent.mkdir(parents=True,exist_ok=True)

    # Preserve readability first; progressively reduce JPEG quality/resolution only as needed.
    attempts=[
        (1.00,82),(1.00,72),(0.92,72),(0.85,68),(0.78,64),
        (0.70,60),(0.62,55),(0.55,50),(0.48,45),(0.42,40),
        (0.36,35),(0.30,30)
    ]

    last_size=None
    for scale,quality in attempts:
        _save_pdf_attempt(images,path,dpi,scale,quality)
        size=path.stat().st_size
        last_size=size
        if size <= MAX_OUTPUT_BYTES:
            return size,scale,quality

    # Fail loudly rather than returning a file that violates the client's size limit.
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    raise RuntimeError(
        f"Could not compress output below 7 MB; smallest attempt was "
        f"{(last_size or 0)/1_000_000:.2f} MB"
    )


def parse_pages(spec: str|None, total: int) -> list[int]:
    if not spec: return list(range(1,total+1))
    out=set()
    for part in spec.split(","):
        part=part.strip()
        if not part: continue
        if "-" in part:
            a,b=map(int,part.split("-",1)); out.update(range(max(1,a),min(total,b)+1))
        else:
            p=int(part)
            if 1<=p<=total: out.add(p)
    return sorted(out)


def process_pdf(args,pdf_path: Path,names=None,judge: "SemanticJudge|None"=None):
    doc=pdfium.PdfDocument(str(pdf_path)); selected=parse_pages(args.pages,len(doc))
    if not selected:
        raise SystemExit(
            f"--pages {args.pages!r} selected no pages of {len(doc)} in {pdf_path.name}"
        )
    cache=[]
    # Learn from ALL pages so selected-page testing still has document context.
    for i in range(len(doc)):
        im=render_page(doc[i],args.dpi); ws=ocr_words(im,not args.no_vertical); ls=build_lines(ws)
        cache.append((im,ws,ls))
    learned=learn_document(cache)
    # What the document calls itself. A cover sets the project name as a
    # device, which no pass that reads words can reach.
    learned["project_name"] |= project_name_from_filename(pdf_path, cache)
    print("Learned sensitive identities:")
    for k,v in learned.items(): print(f"  {k}: {', '.join(sorted(v)) or '(none)'}")

    outs=[]; report=[]; reviews=[]
    for p in selected:
        im,ws,ls=cache[p-1]
        cands,notes=deterministic_candidates(im,ls,learned,names,judge)
        vision_used=False
        if not args.no_vision:
            try:
                vc,vn=vision_candidates(im,ws,learned,args.model,args.ollama_url,args.vision_timeout)
                cands.extend(vc); notes.extend(vn); vision_used=True
            except Exception as e:
                notes.append(f"local vision unavailable: {type(e).__name__}: {e}")
        cands=dedupe(cands)
        red=redact_image(im,cands)
        # Only the residual re-read produces leaks. Everything else is a note.
        leaks=residual_check(red,identity_targets(learned,cands))
        if not vision_used:
            notes.append("local vision not used; logo/origin-block coverage not guaranteed")
        leaks=list(dict.fromkeys(leaks)); notes=list(dict.fromkeys(notes))
        status="PASS" if not leaks else "REVIEW"
        outs.append(red)
        if not args.no_review_pdf:
            reviews.append(build_review_image(im,cands,leaks))
        report.append({"page":p,"status":status,"redactions":len(cands),"vision_used":vision_used,
                       "review_reason":" | ".join(leaks),"notes":" | ".join(notes)})
        print(f"{pdf_path.name}: page {p}/{len(doc)} -> {status}, {len(cands)} redactions"
              + (f", {len(leaks)} leak(s)" if leaks else ""))

    suffix="_redacted" if not args.pages else "_redacted_TEST"
    out=Path(args.output_dir)/f"{pdf_path.stem}{suffix}.pdf"
    final_size,final_scale,final_quality=save_pdf(outs,out,args.dpi)
    print(
        f"{pdf_path.name}: final PDF {final_size/1_000_000:.2f} MB "
        f"(scale={final_scale:.2f}, JPEG quality={final_quality})"
    )
    if reviews:
        review_path=Path(args.output_dir)/f"{pdf_path.stem}{suffix}_review.pdf"
        try:
            save_pdf(reviews,review_path,args.dpi)
            print(f"{pdf_path.name}: review PDF (outlines on the ORIGINAL page) -> {review_path.name}")
        except Exception as exc:
            print(f"{pdf_path.name}: could not write review PDF: {exc}")

    csvp=Path(args.output_dir)/f"{pdf_path.stem}{suffix}_report.csv"
    with csvp.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=report[0].keys()); wr.writeheader(); wr.writerows(report)
    learned_path=Path(args.output_dir)/f"{pdf_path.stem}_learned.txt"
    with learned_path.open("w",encoding="utf-8") as f:
        f.write("# Names learned from this document.\n"
                "# Review, then paste the good ones into names.txt to make them\n"
                "# deterministic on every future run. Prefix with firm: or mfr:.\n\n")
        wrote=False
        for cat,prefix in (("design_firm","firm"),("manufacturer_brand","mfr"),
                           ("repeated_identity","firm")):
            for value in sorted(learned.get(cat,())):
                f.write(f"{prefix}: {value}\n"); wrote=True
        for value in sorted(learned.get("rep_name",())):
            f.write(f"# rep name seen: {value}\n"); wrote=True
        if not wrote:
            f.write("# (nothing new)\n")
    return out,report


def input_pdfs(p: Path):
    if p.is_file(): return [p]
    return sorted(x for x in p.glob("*.pdf") if "_redacted" not in x.stem.lower())


def main():
    ap=argparse.ArgumentParser(description="Local lighting-spec redactor")
    ap.add_argument("input",help="PDF file or folder")
    ap.add_argument("--output-dir",required=True)
    ap.add_argument("--pages",help="Test pages, e.g. 1,6,9-10")
    ap.add_argument("--dpi",type=int,default=200)
    ap.add_argument("--no-vision",action="store_true")
    ap.add_argument("--no-vertical",action="store_true")
    ap.add_argument("--no-default-deny",action="store_true",
                    help="disable the unprotected-identity sweep (for bisecting)")
    ap.add_argument("--names",default="names.txt",
                    help="name list: 'mfr:', 'firm:' or 'keep:' per line")
    ap.add_argument("--no-review-pdf",action="store_true",
                    help="skip the annotated review PDF")
    ap.add_argument("--no-seed-names",action="store_true",
                    help="ignore the built-in brand/firm list")
    ap.add_argument("--no-semantic",action="store_true",
                    help="do not ask a local language model whether a phrase "
                         "names a party; the deterministic rules stand alone")
    ap.add_argument("--semantic-model",default=SEMANTIC_MODEL,
                    help="local model used for that judgement")
    ap.add_argument("--model",default="qwen3-vl:4b-instruct")
    ap.add_argument("--ollama-url",default="http://127.0.0.1:11434")
    ap.add_argument("--vision-timeout",type=int,default=300)
    args=ap.parse_args()
    global DEFAULT_DENY
    DEFAULT_DENY = not args.no_default_deny
    src=Path(args.input).expanduser().resolve(); outdir=Path(args.output_dir).expanduser().resolve(); outdir.mkdir(parents=True,exist_ok=True); args.output_dir=str(outdir)
    pdfs=input_pdfs(src)
    if not pdfs: raise SystemExit("No PDFs found")

    names={"manufacturer_brand":set(),"design_firm":set(),"allow":set()}
    if not args.no_seed_names:
        names["manufacturer_brand"] |= SEED_MANUFACTURERS
        names["design_firm"] |= SEED_DESIGN_FIRMS
    if args.names:
        extra=load_names_file(Path(args.names).expanduser())
        for k in names: names[k] |= extra[k]
    print(f"Name list: {len(names['manufacturer_brand'])} manufacturers, "
          f"{len(names['design_firm'])} firms, {len(names['allow'])} kept phrases")

    # One judge for the whole run, so a phrase settled on page 1 of the first
    # document is not asked about again on page 40 of the last.
    judge = SemanticJudge(model=args.semantic_model, enabled=not args.no_semantic)
    if judge.check():
        print(f"Semantic judgement: {args.semantic_model} (local)")
    else:
        print("Semantic judgement: unavailable - deterministic rules only")

    for pdf in pdfs:
        out,report=process_pdf(args,pdf,names,judge)
        print(f"Wrote: {out}")
        print(f"REVIEW pages: {sum(r['status']=='REVIEW' for r in report)}/{len(report)}")

if __name__=="__main__": main()
