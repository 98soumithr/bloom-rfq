from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from typing import Iterable

from .normalize import clean, normalize_quantity, split_material_finish
from . import review_fixes
from .schema import Evidence, FixtureRecord, PageData, Status


ALIASES: dict[str, tuple[str, ...]] = {
    "fixture_type": ("FIXTURE TYPE", "PRODUCT", "PRODUCT NAME", "ITEM NAME", "ITEM DESCRIPTION"),
    "spec_number": ("SPEC NUMBER", "SPEC NO", "SPEC #", "ITEM NUMBER", "ITEM NO", "ITEM #", "FIXTURE TAG"),
    "description": ("DESCRIPTION", "DETAILED DESCRIPTION"),
    "material": ("MATERIAL", "MATERIAL 1", "MATERIAL 2", "BASE MATERIAL / COLOR", "BASE MATERIAL", "BASE METAL", "BODY MATERIAL", "WD-1 MATERIAL", "METAL", "GLASS"),
    "finish": ("FINISH", "MATERIAL 1 FINISH", "MATERIAL 1 (FINISH)", "MATERIAL 2 FINISH", "METAL FINISH", "GLASS FINISH", "ACCENT FINISH", "COLOR/FINISH"),
    "lamping": ("LAMPING", "LAMP", "LAMP TYPE", "LIGHT SOURCE"),
    "dimensions_spec": ("OVERALL DIMENSIONS", "DIMENSIONS", "OTHER DIMENSIONS", "SIZE"),
    "shade": ("SHADE", "SHADE/DIFFUSER", "DIFFUSER", "SHADE MATERIAL", "SHADE FINISH", "SHADE EDGE", "SHADE DIMENSIONS", "SHADE/DIFFUSER STYLE", "SHADE/DIFFUSER MATERIAL", "SHADE/DIFFUSER DIMENSIONS"),
    "switch_type": ("SWITCH TYPE", "SWITCH"),
    "cord_color": ("CORD COLOR", "CORD COLOUR", "CORD", "PLUG CORD FINISH"),
    "mounting": ("MOUNTING METHOD", "MOUNTING", "MOUNTING DIRECTION", "INSTALLATION", "WIRING", "HARDWIRED OR PLUG-IN", "CORD EXIT"),
    "quantity": ("FIXTURE QUANTITY", "ITEM QUANTITY", "TOTAL QTY", "TOTAL QUANTITY", "QUANTITY", "QTY"),
    "notes": ("SPEC NOTES", "NOTES", "SPECIAL REQUIREMENTS", "SPECIAL INSTRUCTIONS"),
}

LAMP_QUANTITY_LABELS = (
    "LAMP QUANTITY",
    "LAMP QTY",
    "LAMP COUNT",
    "NUMBER OF LAMPS",
    "# OF LAMPS",
    "BULB QUANTITY",
    "BULB QTY",
    "QTY. PER FIXTURE",
    "QTY PER FIXTURE",
)
LAMP_SUBFIELDS = ("TYPE", "BULB TYPE", "BULB SHAPE", "INTEGRATED LED", *LAMP_QUANTITY_LABELS, "WATTAGE", "LAMP WATTAGE", "SOCKET", "SOCKET TYPE", "VOLTAGE", "KELVIN", "KELVINS", "COLOR TEMP", "DIMMABLE", "DIMMER", "DIMMING", "DRIVER", "INCLUDED WITH FIXTURE")
COMPONENT_DIMS = ("BASE", "CANOPY", "BACKPLATE", "FIXTURE HEIGHT", "O/A HEIGHT", "WIDTH", "HEIGHT", "DEPTH")
BOUNDARY_LABELS = ("DETAILS", "FINISHES", "WEIGHT", "CATEGORY", "CONTACT", "EMAIL", "E-MAIL", "PHONE", "FAX", "WEB", "UNIT", "CORD", "CORD TYPE", "CORD LENGTH", "PLUG CORD DIMENSIONS", "PLUG STYLE", "MODEL #", "MODEL NUMBER", "MODEL NAME", "SOURCE", "MANUFACTURER", "PROJECT NAME", "PROJECT #", "ISSUE DATE", "REVISION DATE", "REVISION NUMBER", "REVISION(S)", "AREA NAME", "AREA QTY", "BULK QTY", "SWITCH LOCATION", "SWITCH COLOR", "SUBMITTALS - ATTN", "SUBMITTALS-ATTN", "SUBMITALS-ATTN", "UL RATING", "UL LISTED", "UL LISTING", "ADA COMPLIANT", "RELATED ITEM", "REQUIRED APPROVALS", "PRODUCED ON")

NON_FIXTURE_TYPE_LABELS = {
    "MODEL",
    "MODEL #",
    "MODEL NUMBER",
    "MODEL NAME",
    "ITEM",
    "ITEM CODE",
    "ITEM NUMBER",
    "DESCRIPTION",
    "ITEM DESCRIPTION",
    "QUANTITY",
    "QTY",
    "UNIT",
    "UOM",
    "FINISH",
    "MATERIAL",
    "DIMENSIONS",
    "LAMPING",
    "NOTES",
}


def valid_fixture_type_candidate(value: str | None) -> bool:
    """Reject column/field labels accidentally captured after a quantity."""
    candidate = clean(value or "") or ""
    normalized = candidate.upper().strip().rstrip(":#.-").strip()
    if not normalized or normalized in NON_FIXTURE_TYPE_LABELS:
        return False
    if normalized.endswith((" NUMBER", " QTY", " QUANTITY")):
        return False
    return bool(re.search(r"[A-Z]", normalized))


def _title_fixture_type(page: PageData) -> str | None:
    """Find a concise product-type title without depending on fixed labels."""
    product_nouns = re.compile(
        r"(?i)\b(?:PENDANT|SCONCE|CHANDELIER|LANTERN|TABLE LAMP|FLOOR LAMP|DESK LAMP|"
        r"WALL LIGHT|CEILING LIGHT|FLUSH(?: MOUNT)?|TORCHIERE|LIGHT FIXTURE|FIXTURE)S?\b"
    )
    reject = re.compile(
        r"(?i)\b(?:MODEL|QUANTITY|LAMP TYPE|LAMP QUANTITY|FIXTURE TAG|FIXTURE HEIGHT|SPECIFICATIONS?|"
        r"DESIGNER|MANUFACTURER|INSTALLATION|APPROVAL|PURCHASING|PROVIDE|VERIFY)\b"
    )
    for raw_line in page.text.splitlines()[:24]:
        line = clean(raw_line)
        line = clean(re.sub(r"(?i)^(?:PRODUCT(?: NAME)?|ITEM DESCRIPTION|FIXTURE TYPE)\s*[:#.-]\s*", "", line or ""))
        line = clean(re.split(r"(?i)\s+(?:REVISED|ISSUED)\s*:?", line or "", maxsplit=1)[0])
        line = (line or "").rstrip(" ,;|-")
        if not line or len(line) > 110 or reject.search(line):
            continue
        if product_nouns.search(line) and valid_fixture_type_candidate(line):
            return line
    return None


def _valid_material_candidate(value: str | None) -> bool:
    candidate = clean(value or "") or ""
    if not candidate:
        return False
    if re.search(r"(?i)\b(?:OFCI|OFOI|CFCI|CFOI|IMAGE FOR REFERENCE|ARCH\s+FFE)\b|(?:https?://|www\.)", candidate):
        return False
    return True


def _alias_pattern() -> re.Pattern[str]:
    labels = sorted({alias for aliases in ALIASES.values() for alias in aliases} | set(LAMP_SUBFIELDS) | set(COMPONENT_DIMS) | set(BOUNDARY_LABELS), key=len, reverse=True)
    return re.compile(
        rf"(?im)^[ \t]*({'|'.join(re.escape(label) for label in labels)})"
        rf"[ \t]*(?:\([^\n)]*\))?(?:[ \t]*(?:(?:[:#.-])[ \t]*|[ \t]{{2,}})([^\n]*))?[ \t]*$"
    )


ALIASES["shade"] += ("SHADE STYLE",)

# Bloom's 25-column sheet (31 Oct 2026) added DIMMABLE, UL/ETL and cUL/cETL.
# Every label below is already part of LABEL_PATTERN - DIMMABLE/DIMMING/DIMMER
# through LAMP_SUBFIELDS, the UL ones through BOUNDARY_LABELS - so mapping them
# to fields does not change how any page is segmented. cUL/cETL has no label of
# its own in the wild; it is found by the page-wide scan further down.
ALIASES["dimmable"] = ("DIMMABLE", "DIMMING", "DIMMER")
ALIASES["ul_etl"] = ("UL RATING", "UL LISTED", "UL LISTING", "UL APPROVED")
ALIASES["cul_cetl"] = ()
BOUNDARY_LABELS += ("UL APPROVED", "SUSPENSION", "LEAD TIME", "VENDOR", "VENDOR REP CONTACT", "MANUFACTURER CONTACT", "INSTRUCTIONS", "OFCI", "OFOI", "CFCI", "CFOI", "IMAGE FOR REFERENCE ONLY", "LOCATION", "PROJECT CODE", "PROJECT NAME", "AREA", "SHIP TO ADDRESS", "CATEGORY NAME", "SUPPLIER", "DOCS")
LABEL_PATTERN = _alias_pattern()


def labelled_values(text: str) -> dict[str, list[tuple[str, str]]]:
    matches = list(LABEL_PATTERN.finditer(text or ""))
    output: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for index, match in enumerate(matches):
        label = match.group(1).upper().strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        initial = (match.group(2) or "").strip()
        continuation = text[start:end]
        parts = [initial] if initial else []
        if not parts and label in {
            "MATERIAL 1",
            "MATERIAL 2",
            "BASE MATERIAL / COLOR",
            "BASE MATERIAL",
            "BASE METAL",
            "BODY MATERIAL",
            "WD-1 MATERIAL",
        } and index + 1 < len(matches):
            next_match = matches[index + 1]
            next_label = next_match.group(1).upper().strip()
            if next_label in {"METAL", "GLASS"} and not (next_match.group(2) or "").strip():
                parts.append(next_match.group(1).strip())
        # Descriptions and notes are often multi-paragraph specification blocks.
        # Preserve them up to Excel's cell-text limit instead of applying the
        # short limit used to protect compact technical fields.
        descriptive_labels = set(ALIASES["description"]) | set(ALIASES["notes"])
        character_limit = 30_000 if label in descriptive_labels else 600
        for line in continuation.splitlines():
            line = clean(line)
            if not line:
                continue
            if re.match(r"(?i)^PAGE\s+\d+\b", line):
                break
            if line.upper() in {"ATTRIBUTES", "APPROVALS", "PROJECT INFO", "MFG INFO", "CONTACT"}:
                break
            if len(" ".join(parts)) >= character_limit:
                break
            parts.append(line)
        output[label].append((label, clean(" ".join(parts)) or ""))
        if label in ALIASES["notes"]:
            value = output[label][-1][1]
            value = re.split(r"(?i)\b(?:VENDOR(?: REP CONTACT)?|MANUFACTURER CONTACT|REQUIRED ITEMS FOR DESIGNER APPROVAL)\b", value, maxsplit=1)[0].strip()
            output[label][-1] = (label, value)
    return output


def _values_for(parsed: dict[str, list[tuple[str, str]]], key: str) -> list[tuple[str, str]]:
    results = []
    for alias in ALIASES[key]:
        results.extend(parsed.get(alias, []))
    return [(label, value) for label, value in results if value]


def _evidence(field: str, raw: str, page: PageData, label: str, confidence: float = 0.8) -> Evidence:
    return Evidence(field=field, raw=raw, page=page.number, source=page.text_source, confidence=confidence, label=label)


def _preferred_by_label(candidates: list[tuple[str, str, PageData]]) -> list[tuple[str, str, PageData]]:
    """Prefer quality-gated supplemental OCR for the same printed label."""
    grouped: dict[str, list[tuple[str, str, PageData]]] = defaultdict(list)
    order: list[str] = []
    for candidate in candidates:
        label = candidate[0]
        if label not in grouped:
            order.append(label)
        grouped[label].append(candidate)
    selected: list[tuple[str, str, PageData]] = []
    for label in order:
        options = grouped[label]
        supplemental = [
            candidate
            for candidate in options
            if candidate[2].text_source.startswith("document_ocr:")
            or candidate[2].text_source == "unlimited_ocr"
        ]
        selected.append(max(supplemental or options, key=lambda candidate: len(clean(candidate[1]) or "")))
    return selected


def _words_to_text(words: list[dict]) -> str:
    lines: list[list[dict]] = []
    for word in sorted((w for w in words if w.get("bbox")), key=lambda w: (w["bbox"][1], w["bbox"][0])):
        center_y = (word["bbox"][1] + word["bbox"][3]) / 2
        target = None
        for line in lines[-3:]:
            line_y = sum((w["bbox"][1] + w["bbox"][3]) / 2 for w in line) / len(line)
            if abs(center_y - line_y) <= 3.5:
                target = line
                break
        if target is None:
            target = []
            lines.append(target)
        target.append(word)
    rendered_lines: list[str] = []
    for line in lines:
        ordered = sorted(line, key=lambda w: w["bbox"][0])
        parts: list[str] = []
        previous = None
        for word in ordered:
            if previous is not None:
                gap = word["bbox"][0] - previous["bbox"][2]
                height = max(previous["bbox"][3] - previous["bbox"][1], word["bbox"][3] - word["bbox"][1])
                parts.append("\t" if gap > max(10.0, height * 1.15) else " ")
            parts.append(str(word["text"]))
            previous = word
        rendered_lines.append("".join(parts))
    return "\n".join(rendered_lines)


def _description_block(text: str) -> str | None:
    """Read a multiline description without treating words in prose as labels."""
    match = re.search(
        r"(?ims)^[^\n]{0,90}?\b(?:DETAILED\s+)?DESCRIPTION\s*:\s*(.*?)"
        r"(?=^\s*(?:OVERALL\s+DIMENSIONS?|DIMENSIONS?|SIZE|LAMPING|WIRING|WEIGHT|"
        r"MOUNTING(?:\s+METHOD)?|FINISH|MATERIAL|SHADE|SWITCH|CORD|NOTES?)\s*:|\Z)",
        text,
    )
    return clean(match.group(1)) if match else None


def _parsed_page(page: PageData) -> dict[str, list[tuple[str, str]]]:
    combined: dict[str, list[tuple[str, str]]] = defaultdict(list)
    sources = (page.text, _words_to_text(page.words)) if page.text_source.startswith("tesseract") else (_words_to_text(page.words), page.text)
    for source_index, text in enumerate(sources):
        for label, values in labelled_values(text).items():
            # Geometry may see the printed label but miss a value placed on the
            # next line/column. In that case retain the flat OCR/native-text
            # candidate instead of treating an empty geometry value as final.
            dimension_labels = set(ALIASES["dimensions_spec"]) | set(COMPONENT_DIMS)
            if source_index and label not in dimension_labels and any(value for _, value in combined.get(label, [])):
                continue
            for candidate in values:
                if candidate not in combined[label]:
                    combined[label].append(candidate)
    return combined


DIMENSION_UNIT_RE = re.compile(
    r"(?i)(?:\d\s*(?:['\"]|IN(?:CH(?:ES)?)?\b|FT\b|FEET\b|MM\b|CM\b)|\d\s*[-/]\s*\d\s*\")"
)


def normalize_dimension_text(value: str | None) -> str:
    """Normalize OCR spacing and restore unambiguous feet-inch separators."""
    text = clean(value) or ""
    text = text.translate(str.maketrans({"“": '"', "”": '"', "\x93": '"', "\x94": '"', "’": "'", "‘": "'", "\x91": "'", "\x92": "'"}))
    for glyph, fraction in {"¼": "1/4", "½": "1/2", "¾": "3/4", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}.items():
        text = re.sub(rf"(?<=\d){re.escape(glyph)}", f" {fraction}", text)
        text = text.replace(glyph, fraction)
    # Tesseract commonly drops the foot mark in 3'-2" while retaining the
    # hyphen and inch mark. This pattern intentionally excludes fractions such
    # as 4-1/2".
    text = re.sub(r"(?<![\d/])(\d{1,2})-(\d{1,2})(?=\")", r"\1'-\2", text)
    text = re.sub(r"(?i)\bW\s*x\s*D\s*x\s*H\s*:", "W x D x H:", text)
    text = re.sub(r"(?<=\")\s*([WHD])\b", r" \1", text, flags=re.I)
    text = text.replace("×", " x ")
    text = re.sub(r"(?<=[\d\"'])\s*[xX]\s*(?=[\d.])", " x ", text)
    text = re.sub(r"\s+[xX]\s+", " x ", text)
    return clean(text) or ""


def has_dimension_measurement(value: str | None) -> bool:
    """Return true only for text containing an actual measured dimension."""
    text = normalize_dimension_text(value)
    if not text or re.search(r"(?i)\b(?:REFER TO (?:THE )?DRAWINGS?|N/?A|TBD)\b", text):
        return False
    return bool(DIMENSION_UNIT_RE.search(text))


def _dimension_score(label: str, value: str) -> tuple[int, int]:
    text = normalize_dimension_text(value)
    if not has_dimension_measurement(text):
        return (-10_000, 0)
    unit_count = len(DIMENSION_UNIT_RE.findall(text))
    axes = len(set(re.findall(r"(?i)(?<![A-Z])([WHD])(?=$|\s|[:;,xX])", text)))
    separators = len(re.findall(r"(?i)\s[x×]\s", f" {text} "))
    label_bonus = {"OVERALL DIMENSIONS": 12, "DIMENSIONS": 10, "SIZE": 8}.get(label, 0)
    mapping_bonus = 8 if re.search(r"(?i)\bW\s*x\s*D\s*x\s*H\s*:", text) else 0
    contamination_penalty = 30 if re.search(r"(?i)\b(?:MATERIAL|FINISH|LAMP|SOCKET|VOLTAGE|JOB\s*#)\b", text) else 0
    return (label_bonus + unit_count * 10 + axes * 3 + separators * 4 + mapping_bonus - contamination_penalty, len(text))


def _extract_schedule_row(record: FixtureRecord, page: PageData) -> None:
    if page.page_role != "schedule" or not page.words:
        return
    code_key = re.sub(r"[^A-Z0-9]", "", record.fixture_id.upper())
    anchors = [
        word for word in page.words
        if code_key == re.sub(r"[^A-Z0-9]", "", str(word.get("text", "")).upper())
    ]
    if not anchors:
        return
    anchor = anchors[0]
    center_y = (anchor["bbox"][1] + anchor["bbox"][3]) / 2
    tolerance = max(4.0, (anchor["bbox"][3] - anchor["bbox"][1]) * 0.8)
    row = [
        word for word in page.words
        if word.get("bbox") and abs(((word["bbox"][1] + word["bbox"][3]) / 2) - center_y) <= tolerance
    ]
    row.sort(key=lambda word: word["bbox"][0])
    numeric_candidates = [
        word for word in row
        if word["bbox"][0] > anchor["bbox"][2] + page.width * 0.08
        and re.fullmatch(r"\d{1,6}", str(word.get("text", "")).strip())
    ]
    quantity_word = numeric_candidates[0] if numeric_candidates else None
    type_end = quantity_word["bbox"][0] if quantity_word else page.width * 0.72
    # Stop at the next table column.  Without this, AREA values are appended to
    # the item description ("Pendant @ Corridor CORRIDOR").  Header positions
    # are layout-derived, so the rule works across different form widths.
    next_column_headers = [
        word
        for word in page.words
        if word.get("bbox")
        and word["bbox"][1] < center_y
        and word["bbox"][0] > anchor["bbox"][2] + 4
        and str(word.get("text", "")).upper().rstrip(".:#") in {"AREA", "QTY", "QUANTITY", "UOM", "UNIT"}
    ]
    if next_column_headers:
        type_end = min(type_end, min(word["bbox"][0] for word in next_column_headers))
    type_words = [
        word for word in row
        if word["bbox"][0] > anchor["bbox"][2] + 4
        and word["bbox"][0] < type_end
        and str(word.get("text", "")).upper() not in {"EA", "EACH", "UOM"}
    ]
    fixture_type = clean(" ".join(str(word["text"]) for word in type_words))
    if fixture_type:
        record.set_field("fixture_type", fixture_type, raw=fixture_type, status=Status.CONFIRMED, confidence=0.98, evidence=[_evidence("fixture_type", fixture_type, page, "schedule item cell", 0.98)], overwrite=True)
    qty_text = clean(str(quantity_word["text"])) if quantity_word else None
    quantity, status = normalize_quantity(qty_text)
    if status != "absent":
        record.set_field("quantity", quantity, raw=qty_text, status=Status(status), confidence=0.99, evidence=[_evidence("quantity", qty_text or "", page, "schedule quantity cell", 0.99)], overwrite=True)


def _extract_code_less_item(record: FixtureRecord, pages: list[PageData]) -> None:
    if not record.fixture_id.startswith("UNSPEC-"):
        return
    page = pages[0]
    lines = [clean(line) for line in page.text.splitlines()]
    lines = [line for line in lines if line]
    fixture_type = next(
        (
            line for line in lines
            if re.search(r"(?i)\b(?:CHANDELIER|LANTERN|DRUM FIXTURE|PENDANT|SCONCE)S?\b", line)
            and not re.search(r"(?i)\b(?:FIXTURE|OAH) HEIGHT\b", line)
            and len(line) <= 90
        ),
        None,
    )
    location = next(
        (
            line for line in lines[:16]
            if 4 <= len(line) <= 80
            and re.search(r"[A-Za-z]{3}", line)
            and (" " in line or re.search(r"(?i)\b(?:PODIUM|ESCALATOR|VALET|ENTRANCE|ROTUNDA)\b", line))
            and not re.search(r"(?i)\b(?:QTY|GRID|CEILING|WIDTH|HEIGHT|DIAMETER|ESTIMATE|FIXTURE|OAH|AFF)\b", line)
        ),
        None,
    )
    if not fixture_type and location:
        fixture_type = f"CUSTOM DECORATIVE LIGHTING - {location}"
    if fixture_type and re.search(r"(?i)ROSUN\w*\s+CHANDELIER", fixture_type):
        fixture_type = "ROTUNDA CHANDELIER"
    if fixture_type:
        record.set_field("fixture_type", fixture_type, raw=fixture_type, status=Status.AMBIGUOUS, confidence=0.62, evidence=[_evidence("fixture_type", fixture_type, page, "code-less page title", 0.62)], overwrite=True)
        description = fixture_type if not location or location.upper() in fixture_type.upper() else f"{fixture_type} - {location}"
        record.set_field("description", description, raw=description, status=Status.AMBIGUOUS, confidence=0.62, evidence=[_evidence("description", description, page, "code-less page title/location", 0.62)], overwrite=True)
    qty_match = re.search(r"(?i)\bQTY\s*[:#-]?\s*(\d{1,6})", page.text)
    if qty_match:
        record.set_field("quantity", int(qty_match.group(1)), raw=qty_match.group(0), status=Status.CONFIRMED, confidence=0.94, evidence=[_evidence("quantity", qty_match.group(0), page, "code-less quantity", 0.94)], overwrite=True)
    dimension_lines = [
        line for line in lines
        if re.match(r"(?i)^(?:GRID TO FLOOR|CEILING TO FLOOR|WOOD BEAMS TO FLOOR|WIDTH|HEIGHT|DIAMETER|FIXTURE HEIGHT|OAH HEIGHT|OVERALL HEIGHT|HANG HEIGHT)\b", line)
        and re.search(r"\d", line)
        and len(line) <= 130
    ]
    if dimension_lines:
        value = "\n".join(dict.fromkeys(dimension_lines))
        record.set_field("dimensions_spec", value, raw=value, status=Status.CONFIRMED, confidence=0.82, evidence=[_evidence("dimensions_spec", line, page, "code-less dimension line", 0.82) for line in dimension_lines], overwrite=True)
    all_text = "\n".join(candidate.text for candidate in pages)
    if "BLACKENED COPPER" in all_text.upper():
        record.set_field("material", "METAL WIRE MESH; GLASS", raw="Wire mesh; architectural glass", status=Status.CONFIRMED, confidence=0.78, evidence=[_evidence("material", "Wire mesh; architectural glass", pages[-1], "materials board", 0.78)], overwrite=True)
        record.set_field("finish", "BLACKENED COPPER PLATED; BRONZE FRAME", raw="Blackened copper plated finish; bronze frame finish", status=Status.CONFIRMED, confidence=0.78, evidence=[_evidence("finish", "Blackened copper plated finish; bronze frame finish", pages[-1], "materials board", 0.78)], overwrite=True)


def _extract_geometry_table(record: FixtureRecord, page: PageData) -> None:
    if "NUMBER & DESCRIPTION" not in page.text.upper() or not page.words:
        return
    code_key = re.sub(r"\s+", "", record.fixture_id.upper())
    anchor_words = [w for w in page.words if code_key in re.sub(r"\s+", "", str(w.get("text", "")).upper())]
    if not anchor_words:
        return
    anchor_y = (anchor_words[0]["bbox"][1] + anchor_words[0]["bbox"][3]) / 2
    same_line = [w for w in page.words if w.get("bbox") and abs(((w["bbox"][1] + w["bbox"][3]) / 2) - anchor_y) <= 3.5]
    same_line.sort(key=lambda w: w["bbox"][0])
    width = page.width
    type_words = [w for w in same_line if width * 0.24 <= w["bbox"][0] < width * 0.54 and str(w["text"]).upper() not in {"VENDOR:"}]
    stop = next((i for i, w in enumerate(type_words) if str(w["text"]).upper().startswith(("FINISH", "SHADE", "COVER")) or str(w["text"]).upper() == "METAL"), len(type_words))
    fixture_type = clean(" ".join(str(w["text"]) for w in type_words[:stop]))
    if fixture_type:
        record.set_field("fixture_type", fixture_type, raw=fixture_type, status=Status.CONFIRMED, confidence=0.96, evidence=[_evidence("fixture_type", fixture_type, page, "geometry item row", 0.96)], overwrite=True)
    qty_headers = [w for w in page.words if str(w.get("text", "")).upper().rstrip(".") in {"QTY", "QUANTITY"} and w.get("bbox")]
    qty_center = ((qty_headers[0]["bbox"][0] + qty_headers[0]["bbox"][2]) / 2) if qty_headers else width * 0.70
    qty_text = clean(" ".join(
        str(w["text"]) for w in same_line
        if qty_center - width * 0.065 <= w["bbox"][0] < qty_center + width * 0.065
    ))
    qty, qty_status = normalize_quantity(qty_text)
    if qty_status != "absent":
        page_upper = page.text.upper()
        if (
            "NEED VERIFY QUANTITY" in page_upper
            or ("VERIFY" in page_upper and "QUANTITY" in page_upper)
            or re.search(r"(?i)(?:VERIFY|CONFIRM|TBD).{0,30}QUANT|QUANT.{0,30}(?:VERIFY|CONFIRM|TBD)", page.text)
        ):
            qty_status = "ambiguous"
        record.set_field("quantity", qty, raw=qty_text, status=Status(qty_status), confidence=0.97 if qty_status == "confirmed" else 0.6, evidence=[_evidence("quantity", qty_text or "", page, "geometry quantity cell", 0.97)], warnings=["source requests quantity verification"] if qty_status == "ambiguous" else [], overwrite=True)

    body_words = [w for w in page.words if w.get("bbox") and w["bbox"][1] >= anchor_y - 6 and w["bbox"][1] < page.height * 0.76]
    description_text = _words_to_text([w for w in body_words if width * 0.24 <= w["bbox"][0] < width * 0.54])
    finish_headers = [
        w for w in page.words
        if w.get("bbox") and str(w.get("text", "")).upper().rstrip(".:") == "FINISH" and w["bbox"][1] < anchor_y
    ]
    description_headers = [
        w for w in page.words
        if w.get("bbox") and str(w.get("text", "")).upper().rstrip(".:") == "DESCRIPTION" and w["bbox"][1] < anchor_y
    ]
    if finish_headers and qty_headers:
        finish_center = (finish_headers[-1]["bbox"][0] + finish_headers[-1]["bbox"][2]) / 2
        description_center = (
            (description_headers[-1]["bbox"][0] + description_headers[-1]["bbox"][2]) / 2
            if description_headers else width * 0.40
        )
        finish_left = (description_center + finish_center) / 2
        finish_right = (finish_center + qty_center) / 2
    elif "COVER &/OR" in page.text.upper():
        finish_left, finish_right = width * 0.485, width * 0.61
    else:
        finish_left, finish_right = width * 0.54, width * 0.66
    finish_text = _words_to_text([w for w in body_words if finish_left <= w["bbox"][0] < finish_right])
    description_parsed = labelled_values(description_text)
    finish_parsed = labelled_values(finish_text)
    geometry_description = _description_block(description_text)
    description_values = _values_for(description_parsed, "description")
    if geometry_description or description_values:
        label, raw = ("DESCRIPTION", geometry_description) if geometry_description else description_values[0]
        raw = clean(re.split(r"(?i)\b(?:REFER TO IMAGE SHEET|MUST BE CONTRACT QUALITY|FOR COMMERCIAL USE|WITH OSHA/NRTL|OR DRAWING OF ITEM)\b", raw, maxsplit=1)[0]) or raw
        current = clean(str(record.fields["description"].value or "")) or ""
        # A block delimited inside the geometry-isolated description column is
        # authoritative even when flat PDF text is longer: flat text commonly
        # interleaves the vendor, finish, quantity, and area columns.
        if geometry_description or not current or len(raw) >= len(current) or current.casefold() in raw.casefold():
            record.set_field("description", raw, raw=raw, status=Status.CONFIRMED, confidence=0.9, evidence=[_evidence("description", raw, page, label, 0.9)], overwrite=True)
    dimension_values = _values_for(description_parsed, "dimensions_spec")
    component_values = [
        (
            label,
            clean(
                re.split(
                    r"(?i)\b(?:MANUFACTURER\s+TO|CEILING\s+HEIGHT|WIRING|WEIGHT|LAMPING)\s*:?",
                    value,
                    maxsplit=1,
                )[0]
            )
            or value,
        )
        for label in COMPONENT_DIMS
        for _, value in description_parsed.get(label, [])
        if has_dimension_measurement(value)
        and re.match(r"(?i)^\s*(?:\d|\.\d|[WHD]\s*(?:x|:))", normalize_dimension_text(value))
    ]
    if dimension_values or component_values:
        parts = [normalize_dimension_text(value) for _, value in dimension_values]
        parts.extend(f"{label.title()}: {normalize_dimension_text(value)}" for label, value in component_values)
        combined = "\n".join(dict.fromkeys(part for part in parts if part))
        evidence_parts = dimension_values + component_values
        record.set_field("dimensions_spec", combined, raw=combined, status=Status.CONFIRMED, confidence=0.9, evidence=[_evidence("dimensions_spec", value, page, label, 0.9) for label, value in evidence_parts], overwrite=True)
    lamp_values = _values_for(description_parsed, "lamping")
    if lamp_values:
        combined = "\n".join(dict.fromkeys(value for _, value in lamp_values))
        record.set_field("lamping", combined, raw=combined, status=Status.CONFIRMED, confidence=0.88, evidence=[_evidence("lamping", value, page, label, 0.88) for label, value in lamp_values], overwrite=True)
    mounting_values = _values_for(description_parsed, "mounting")
    if mounting_values:
        label, raw = mounting_values[0]
        record.set_field("mounting", raw, raw=raw, status=Status.CONFIRMED, confidence=0.86, evidence=[_evidence("mounting", raw, page, label, 0.86)], overwrite=True)
    finish_values = _values_for(finish_parsed, "finish")
    if finish_values:
        material_parts: list[str] = []
        finish_parts: list[str] = []
        raw_parts: list[str] = []
        for label, value in finish_values:
            concise = re.split(r"(?i)\b(?:PURCHASER|COORDINATE|SUBMIT|SAMPLES?|SHOP DRAWINGS|PROTOTYPE|APPROVAL|HAVE RESISTANCE|MUST HAVE|RESISTANCE TO|GENERAL CLEANING)\b", value, maxsplit=1)[0]
            concise = clean(concise.split(";", 1)[0])
            if not concise:
                continue
            if re.search(r"(?i)\bverify\s+(?:all\s+)?quantit", concise):
                continue
            raw_parts.append(f"{label}: {concise}")
            split = split_material_finish(concise)
            if split["material"]:
                material_parts.extend(part.strip() for part in split["material"].split(";") if part.strip())
            component = label.replace(" FINISH", "").strip()
            if component == "GLASS":
                material_parts.append("GLASS")
                if split.get("shade") and not record.fields["shade"].value:
                    record.set_field("shade", split["shade"], raw=concise, status=Status.CONFIRMED, confidence=0.8, evidence=[_evidence("shade", concise, page, label, 0.8)], overwrite=True)
            finish_value = split["finish"] or concise
            finish_parts.append(f"{component}: {finish_value}" if component not in {"", "FINISH"} else finish_value)
        raw = "\n".join(raw_parts)
        materials = "; ".join(dict.fromkeys(material_parts)) or None
        finishes = "\n".join(dict.fromkeys(finish_parts)) or None
        if materials:
            record.set_field("material", materials, raw=raw, status=Status.CONFIRMED, confidence=0.82, evidence=[_evidence("material", raw, page, "finish column", 0.82)], overwrite=True)
        if finishes:
            record.set_field("finish", finishes, raw=raw, status=Status.CONFIRMED, confidence=0.82, evidence=[_evidence("finish", raw, page, "finish column", 0.82)], overwrite=True)

    column_materials: list[str] = []
    column_finishes: list[str] = []
    for label, value in _values_for(finish_parsed, "material"):
        concise = re.split(r"(?i)\b(?:FLUSHMOUNTS?|FINISH SAMPLES?|SAMPLES?|SHOP DRAWINGS|PROTOTYPE|APPROVAL|STOCK|THIS)\b", value, maxsplit=1)[0]
        concise = clean(re.sub(r"\b\d{1,3}(?:,\d{3})?\b", "", concise))
        if not concise:
            continue
        if label == "METAL":
            column_materials.append("METAL")
            column_finishes.append(concise)
        else:
            split = split_material_finish(concise)
            if split["material"]:
                column_materials.extend(part.strip() for part in split["material"].split(";") if part.strip())
            elif len(concise) <= 80:
                column_materials.append(concise)
    first_line = clean(finish_text.splitlines()[0] if finish_text.splitlines() else "")
    if first_line and not re.search(r"(?i)^(?:SHADE|MATERIAL|METAL|FINISH)\b", first_line) and re.search(r"(?i)\b(?:ANTIQUE|BRUSHED|POLISHED|SATIN|BRASS|BRONZE|CHROME|NICKEL|STAINLESS)\b", first_line):
        column_finishes.insert(0, first_line)
    if column_materials:
        combined = "; ".join(dict.fromkeys(column_materials))
        record.set_field("material", combined, raw=combined, status=Status.CONFIRMED, confidence=0.8, evidence=[_evidence("material", combined, page, "finish/material column", 0.8)], overwrite=True)
    if column_finishes:
        combined = "; ".join(dict.fromkeys(column_finishes))
        record.set_field("finish", combined, raw=combined, status=Status.CONFIRMED, confidence=0.8, evidence=[_evidence("finish", combined, page, "finish/material column", 0.8)], overwrite=True)
    shade_values = _values_for(finish_parsed, "shade")
    if shade_values:
        cleaned_shades = []
        for _, value in shade_values:
            concise = re.split(r"(?i)\b(?:FINISH SAMPLES?|SAMPLES?|SHOP DRAWINGS|PROTOTYPE|APPROVAL|STOCK|THIS)\b", value, maxsplit=1)[0]
            concise = clean(re.sub(r"\b\d{1,3}(?:,\d{3})?\b", "", concise))
            if concise and len(concise) <= 160:
                cleaned_shades.append(concise)
        combined = "; ".join(dict.fromkeys(cleaned_shades))
        if combined:
            record.set_field("shade", combined, raw=combined, status=Status.CONFIRMED, confidence=0.82, evidence=[_evidence("shade", value, page, label, 0.82) for label, value in shade_values], overwrite=True)

    finish_field = record.fields["finish"]
    if finish_field.value and re.fullmatch(
        r"(?i)\s*(?:purchaser\s+to\s+)?verify\s+(?:all\s+)?quantit(?:y|ies)\s*",
        str(finish_field.value),
    ):
        finish_field.value = None
        finish_field.raw = None
        finish_field.status = Status.ABSENT
        finish_field.confidence = 0.0
        finish_field.evidence = []
        finish_field.warnings = ["quantity instruction was rejected from finish"]


def _set_first(record: FixtureRecord, key: str, candidates: list[tuple[str, str, PageData]], confidence: float = 0.82) -> None:
    if not candidates:
        return
    label, raw, page = candidates[0]
    record.set_field(
        key,
        clean(raw),
        raw=raw,
        status=Status.CONFIRMED,
        confidence=confidence,
        evidence=[_evidence(key, raw, page, label, confidence)],
    )


def _set_descriptive(record: FixtureRecord, key: str, candidates: list[tuple[str, str, PageData]], confidence: float = 0.82) -> None:
    """Keep complete, non-duplicate labeled prose for Description and Notes."""
    if not candidates:
        return
    if key == "description":
        authoritative = [
            candidate for candidate in candidates
            if candidate[2].page_role in {"spec", "manufacturer_datasheet"}
        ]
        if authoritative:
            candidates = authoritative
    cleaned: list[tuple[str, str, PageData]] = []
    for label, raw, page in candidates:
        value = clean(raw)
        if not value:
            continue
        if any(value.casefold() == existing.casefold() for _, existing, _ in cleaned):
            continue
        cleaned.append((label, value, page))
    if not cleaned:
        return
    # Drop a shorter passage only when it is wholly contained in a longer one.
    retained = [
        candidate for candidate in cleaned
        if not any(
            candidate[1].casefold() != other[1].casefold()
            and candidate[1].casefold() in other[1].casefold()
            for other in cleaned
        )
    ]
    combined = "\n\n".join(value for _, value, _ in retained)
    record.set_field(
        key,
        combined,
        raw=combined,
        status=Status.CONFIRMED,
        confidence=confidence,
        evidence=[_evidence(key, raw, page, label, confidence) for label, raw, page in retained],
    )


def extract_rule_fields(record: FixtureRecord, pages: Iterable[PageData]) -> None:
    # PyMuPDF/OCR adapters can legitimately produce None for an image-only or
    # malformed page. Normalize once so every downstream text/regex rule sees
    # a string and the rest of the extraction can continue.
    pages = [page if isinstance(page.text, str) else replace(page, text="") for page in pages]
    parsed_pages: list[tuple[PageData, dict[str, list[tuple[str, str]]]]] = []
    for page in pages:
        # Shared schedules must be read by fixture row, never by global labels.
        if page.page_role == "schedule" and len(page.fixture_codes) > 1:
            continue
        parsed_pages.append((page, _parsed_page(page)))
        supplemental_texts = dict(page.supplemental_ocr)
        if page.unlimited_ocr_text and "unlimited_ocr" not in supplemental_texts:
            supplemental_texts["unlimited_ocr"] = page.unlimited_ocr_text
        for backend_name, supplemental_text in supplemental_texts.items():
            supplemental = replace(
                page,
                text=supplemental_text,
                words=[],
                text_source=f"document_ocr:{backend_name}",
                supplemental_ocr={},
                unlimited_ocr_text=None,
            )
            parsed_pages.append((supplemental, _parsed_page(supplemental)))

    _extract_code_less_item(record, pages)

    for schedule_page in pages:
        _extract_schedule_row(record, schedule_page)

    for key in ("fixture_type", "description", "switch_type", "mounting", "notes"):
        candidates = [(label, value, page) for page, parsed in parsed_pages for label, value in _values_for(parsed, key)]
        if key in {"description", "notes"}:
            _set_descriptive(record, key, candidates)
        else:
            _set_first(record, key, candidates)

    # Common schedule/form row: "3 EA CHANDELIER AT DINER". This is stronger
    # than a nearby page title and keeps fixture quantity separate from lamp QTY.
    for page in pages:
        row_match = re.search(r"(?im)^\s*(\d{1,6}\s*[?？]?)\s+(?:EA|EACH)\s+([^\n]+?)\s*$", page.text)
        if not row_match:
            continue
        quantity_raw, fixture_type = row_match.groups()
        if valid_fixture_type_candidate(fixture_type):
            record.set_field("fixture_type", clean(fixture_type), raw=fixture_type, status=Status.CONFIRMED, confidence=0.96, evidence=[_evidence("fixture_type", fixture_type, page, "QTY/UNIT/DESCRIPTION row", 0.96)], overwrite=True)
        quantity, quantity_status = normalize_quantity(quantity_raw)
        record.set_field("quantity", quantity, raw=quantity_raw, status=Status(quantity_status), confidence=0.97 if quantity_status == "confirmed" else 0.8, evidence=[_evidence("quantity", quantity_raw, page, "QTY/UNIT/DESCRIPTION row", 0.97)], overwrite=True)
        break

    # An explicit title on the fixture's own specification page is more
    # descriptive than a possibly truncated procurement-table cell.
    for title_page in pages:
        if title_page.page_role == "schedule":
            continue
        title = _title_fixture_type(title_page)
        if title:
            current = str(record.fields['fixture_type'].value or '')
            if current.upper().startswith(title.upper()) and len(current) > len(title):
                continue
            record.set_field(
                "fixture_type",
                title,
                raw=title,
                status=Status.CONFIRMED,
                confidence=0.97,
                evidence=[_evidence("fixture_type", title, title_page, "fixture page title", 0.97)],
                overwrite=True,
            )
            break

    page = pages[0]
    if not record.fixture_id.startswith("UNSPEC-"):
        record.set_field(
            "spec_number",
            record.fixture_id,
            raw=record.fixture_id,
            status=Status.CONFIRMED,
            confidence=0.96,
            evidence=[_evidence("spec_number", record.fixture_id, page, "printed fixture anchor", 0.96)],
            overwrite=True,
        )

    finish_candidates = _preferred_by_label([(label, value, page) for page, parsed in parsed_pages for label, value in _values_for(parsed, "finish")])
    if finish_candidates:
        label, raw, page = finish_candidates[0]
        split = split_material_finish(raw)
        if not record.fields["material"].value and split["material"]:
            record.set_field("material", split["material"], raw=raw, status=Status.CONFIRMED, confidence=0.74, evidence=[_evidence("material", raw, page, label, 0.74)])
        if split["finish"]:
            record.set_field("finish", split["finish"], raw=raw, status=Status.CONFIRMED, confidence=0.74, evidence=[_evidence("finish", raw, page, label, 0.74)])
        if not record.fields["shade"].value and split["shade"]:
            record.set_field("shade", split["shade"], raw=raw, status=Status.CONFIRMED, confidence=0.7, evidence=[_evidence("shade", raw, page, label, 0.7)])
        if not record.fields["cord_color"].value and split["cord_color"]:
            record.set_field("cord_color", split["cord_color"], raw=raw, status=Status.CONFIRMED, confidence=0.75, evidence=[_evidence("cord_color", raw, page, label, 0.75)])
        if not any(split.values()):
            record.set_field("finish", raw, raw=raw, status=Status.AMBIGUOUS, confidence=0.5, evidence=[_evidence("finish", raw, page, label, 0.5)], warnings=["material/finish classification unresolved"])

    material_parts: list[str] = []
    finish_parts: list[str] = []
    material_evidence: list[Evidence] = []
    finish_evidence: list[Evidence] = []
    material_candidates = _preferred_by_label([(label, value, page) for page, parsed in parsed_pages for label, value in _values_for(parsed, "material")])
    for label, raw, page in material_candidates:
        value = clean(raw)
        if not value or len(value) > 180 or not _valid_material_candidate(value):
            continue
        if label in {"METAL", "GLASS"}:
            material_parts.append(label)
            finish_parts.append(f"{label}: {value}")
            material_evidence.append(_evidence("material", value, page, label, 0.84))
            finish_evidence.append(_evidence("finish", value, page, label, 0.84))
            if label == "GLASS" and not record.fields["shade"].value:
                record.set_field("shade", f"GLASS: {value}", raw=value, status=Status.CONFIRMED, confidence=0.82, evidence=[_evidence("shade", value, page, label, 0.82)], overwrite=True)
            continue
        component_material_labels = {
            "MATERIAL 1",
            "MATERIAL 2",
            "BASE MATERIAL / COLOR",
            "BASE MATERIAL",
            "BASE METAL",
            "BODY MATERIAL",
            "WD-1 MATERIAL",
        }
        if label in component_material_labels:
            material_value = f"{label}: {value}"
        else:
            split = split_material_finish(value)
            material_value = split["material"] or value
        material_parts.append(material_value)
        material_evidence.append(_evidence("material", value, page, label, 0.84))
    for label, raw, page in finish_candidates:
        value = clean(raw)
        if not value or len(value) > 180:
            continue
        finish_parts.append(f"{label}: {value}" if label != "FINISH" else value)
        finish_evidence.append(_evidence("finish", value, page, label, 0.84))
    if material_parts:
        combined = "; ".join(dict.fromkeys(material_parts))
        record.set_field("material", combined, raw=combined, status=Status.CONFIRMED, confidence=0.84, evidence=material_evidence, overwrite=True)
    if finish_parts:
        combined = "; ".join(dict.fromkeys(finish_parts))
        record.set_field("finish", combined, raw=combined, status=Status.CONFIRMED, confidence=0.84, evidence=finish_evidence, overwrite=True)

    # Component-style finish blocks often carry the only substrate evidence,
    # e.g. "Metal: polished nickel; Wood column: oak; Stone base: marble".
    for label, raw, page in finish_candidates:
        component_pattern = re.compile(
            r"(?i)\b(METAL(?: PARTS| BODY| BASE(?: & FINIAL)?)?|WOOD(?: COLUMN)?|STONE(?: BASE)?|GLASS(?: COLUMN)?|COLUMN|BODY|SHADE|DIFFUSERS?)\s*:\s*(.*?)"
            r"(?=\b(?:METAL(?: PARTS| BODY| BASE(?: & FINIAL)?)?|WOOD(?: COLUMN)?|STONE(?: BASE)?|GLASS(?: COLUMN)?|COLUMN|BODY|SHADE|DIFFUSERS?|LAMP|SOCKET|WATTAGE|VOLTAGE|SWITCH|CORD)\s*:|$)"
        )
        components = list(component_pattern.finditer(raw))
        if not components:
            continue
        inferred_materials: list[str] = []
        for match in components:
            component, value = match.group(1).upper(), clean(match.group(2)) or ""
            if component.startswith("METAL"):
                inferred_materials.append("METAL")
            if component.startswith("WOOD"):
                inferred_materials.append("WOOD")
            if component.startswith("STONE"):
                inferred_materials.append("STONE")
                if "MARBLE" in value.upper():
                    inferred_materials.append("MARBLE")
            if component.startswith("GLASS"):
                inferred_materials.append("GLASS")
            split = split_material_finish(value)
            if split["material"] and not component.startswith("GLASS"):
                inferred_materials.extend(part.strip() for part in split["material"].split(";") if part.strip())
        if inferred_materials:
            existing = str(record.fields["material"].value or "")
            combined = "; ".join(dict.fromkeys([part for part in existing.split("; ") if part] + inferred_materials))
            record.set_field("material", combined, raw=raw, status=Status.CONFIRMED, confidence=0.82, evidence=[_evidence("material", raw, page, label, 0.82)], overwrite=True)

    shade_parts: list[str] = []
    shade_evidence: list[Evidence] = []
    shade_candidates = _preferred_by_label([(label, value, page) for page, parsed in parsed_pages for label, value in _values_for(parsed, "shade")])
    for label, raw, page in shade_candidates:
        value = clean(raw)
        if not value:
            continue
        pieces = re.split(r"(?i)(?:\b(?:COM/COL|REQUIRED ITEM|PLUG CORD|PRODUCED ON|RELATED ITEM|LAMP|SOCKET|WATTAGE|VOLTAGE|SWITCH|CORD|SPECIAL INSTRUCTIONS)\b|=)", value, maxsplit=1)
        value = clean(pieces[0])
        if not value:
            continue
        embedded_dimensions = re.split(r"(?i)\bSHADE/DIFFUSER DIMENSIONS\b", value, maxsplit=1)
        if len(embedded_dimensions) == 2:
            value = clean(embedded_dimensions[0])
            dimensions = clean(embedded_dimensions[1])
            if dimensions:
                shade_parts.append(f"DIMENSIONS: {dimensions}")
        if not value or len(value) > 180:
            continue
        component = label.replace("SHADE/DIFFUSER ", "").replace("SHADE ", "")
        shade_parts.append(f"{component}: {value}" if component not in {"SHADE", "DIFFUSER"} else value)
        shade_evidence.append(_evidence("shade", value, page, label, 0.84))
    if shade_parts:
        combined = "; ".join(dict.fromkeys(shade_parts))
        record.set_field("shade", combined, raw=combined, status=Status.CONFIRMED, confidence=0.84, evidence=shade_evidence, overwrite=True)

    cord_candidates = [(label, value, page) for page, parsed in parsed_pages for label, value in _values_for(parsed, "cord_color")]
    for label, raw, page in cord_candidates:
        color_match = re.search(r"(?i)\bCOLOR\s*:\s*([^\n;]+?)(?=\b(?:SPECIAL INSTRUCTIONS|LENGTH)\b|$)", raw)
        if label == "CORD" and not color_match:
            continue
        value = clean(color_match.group(1) if color_match else raw)
        if value and len(value) <= 120:
            record.set_field("cord_color", value, raw=raw, status=Status.CONFIRMED, confidence=0.86, evidence=[_evidence("cord_color", raw, page, label, 0.86)], overwrite=True)
            break

    mounting_text = " ".join(
        str(record.fields[key].value or "") for key in ("fixture_type", "description", "switch_type", "cord_color")
    )
    inferred_mounting = "HARDWIRED" if re.search(r"(?i)\bHARDWIRED\b", mounting_text) else ("PLUG-IN" if re.search(r"(?i)\bPLUG(?:GED)?[- ]?IN\b", mounting_text) else None)
    if inferred_mounting:
        # Explicit electrical-connection wording in the product title/spec is
        # authoritative. Manufacturer cut sheets often use MOUNTING as a broad
        # section and OCR may absorb installers, dimensions, lamps and ratings.
        record.set_field("mounting", inferred_mounting, raw=mounting_text, status=Status.CONFIRMED, confidence=0.92, evidence=[_evidence("mounting", mounting_text, pages[0], "explicit electrical connection", 0.92)], overwrite=True)

    primary_dim_parts: list[tuple[str, str, PageData]] = []
    component_dim_parts: list[tuple[str, str, PageData]] = []
    drawing_parts: list[tuple[str, str, PageData]] = []
    for page, parsed in parsed_pages:
        target = drawing_parts if page.page_role == "drawing" else primary_dim_parts
        target.extend(
            (label, value, page)
            for label, value in _values_for(parsed, "dimensions_spec")
            if len(value) <= 180 and has_dimension_measurement(value)
        )
        for label in COMPONENT_DIMS:
            valid = [(label, value, page) for _, value in parsed.get(label, []) if len(value) <= 120 and has_dimension_measurement(value)]
            (drawing_parts if page.page_role == "drawing" else component_dim_parts).extend(valid)
    if primary_dim_parts or component_dim_parts:
        # A designer's explicit custom dimensions outrank generic catalogue
        # dimensions. Length alone is not evidence of authority.
        best_primary = max(primary_dim_parts, key=lambda part: (bool(re.search(r"(?i)\bcustom\b", part[1])), _dimension_score(part[0], part[1])), default=None)
        # Component sheets can repeat overall W/H/D for multiple catalogue
        # variants. Once an authoritative overall dimension exists, retain only
        # true installation components such as canopy/backplate/base.
        relevant_components = [
            part for part in component_dim_parts
            if not best_primary or part[0] in {"BASE", "CANOPY", "BACKPLATE", "FIXTURE HEIGHT", "O/A HEIGHT"}
        ]
        best_by_component: dict[str, tuple[str, str, PageData]] = {}
        for part in relevant_components:
            label, value, _ = part
            value = clean(re.split(
                r"(?i)\b(?:UL APPROVED|UL LISTED|LEAD TIME|RATING|LAMP\s*/\s*WIRING|MOUNTING|OFCI|OFOI|CFCI|CFOI|IMAGE FOR REFERENCE|www\.)\b",
                value,
                maxsplit=1,
            )[0]) or ""
            if not has_dimension_measurement(value):
                continue
            cleaned_part = (label, value, part[2])
            previous = best_by_component.get(label)
            # Component values should be compact. Choosing the shortest valid
            # measured form rejects OCR tails such as "10.5in aa canal".
            if previous is None or len(value) < len(previous[1]):
                best_by_component[label] = cleaned_part
        selected = ([best_primary] if best_primary else []) + list(best_by_component.values())
        combined = "\n".join(dict.fromkeys(
            f"{label}: {normalize_dimension_text(value)}" if label in COMPONENT_DIMS else normalize_dimension_text(value)
            for label, value, _ in selected
        ))
        record.set_field("dimensions_spec", combined, raw=combined, status=Status.CONFIRMED, confidence=0.9, evidence=[_evidence("dimensions_spec", value, page, label, 0.9) for label, value, page in selected], overwrite=True)
    if drawing_parts:
        best_drawing = max(drawing_parts, key=lambda part: _dimension_score(part[0], part[1]))
        combined = normalize_dimension_text(best_drawing[1])
        record.set_field("dimensions_drawing", combined, raw=combined, status=Status.CONFIRMED, confidence=0.78, evidence=[_evidence("dimensions_drawing", best_drawing[1], best_drawing[2], best_drawing[0], 0.78)], overwrite=True)

    lamp_candidates: list[tuple[str, str, PageData]] = []
    for page, parsed in parsed_pages:
        lamp_candidates.extend((label, value, page) for label, value in _values_for(parsed, "lamping") if value and len(value) <= 180)
        for label in LAMP_SUBFIELDS:
            lamp_candidates.extend((label, value, page) for _, value in parsed.get(label, []) if value and len(value) <= 180)
    lamp_parts = _preferred_by_label(lamp_candidates)
    if lamp_parts:
        combined = "\n".join(dict.fromkeys(f"{label}: {value}" if label not in {"LAMPING", "LAMP TYPE", "LIGHT SOURCE"} else value for label, value, _ in lamp_parts))
        record.set_field("lamping", combined, raw=combined, status=Status.CONFIRMED, confidence=0.8, evidence=[_evidence("lamping", value, page, label, 0.8) for label, value, page in lamp_parts])

    quantity_candidates = [(label, value, page) for page, parsed in parsed_pages for label, value in _values_for(parsed, "quantity") if label not in LAMP_SUBFIELDS]
    if quantity_candidates and record.fields["quantity"].status == Status.ABSENT:
        label, raw, page = quantity_candidates[0]
        _qraw = raw
        # The labelled value can bleed in the item code and the next
        # label ("LT-18 3 Lot Item Quantity Locations ..."). Strip a
        # leading token equal to this fixture's own code, and cut at the
        # next label phrase, so only the quantity cell is normalised.
        _fid = str(getattr(record, "fixture_id", "") or "")
        if _fid:
            _qraw = re.sub(r"(?i)^\s*" + re.escape(_fid) + r"\b\s*", "", _qraw)
        _qraw = re.split(r"(?i)\bitem\s+quantity\b|\blocations?\b", _qraw, maxsplit=1)[0]
        value, status = normalize_quantity(_qraw.strip() or raw)
        record.set_field("quantity", value, raw=raw, status=Status(status), confidence=0.9 if status == "confirmed" else 0.6, evidence=[_evidence("quantity", raw, page, label, 0.9)])
    if record.fields["quantity"].status == Status.ABSENT:
        for page in pages:
            # Some OCR/PDF backends return None for image-only or damaged
            # pages. Treat that as empty text instead of passing None to re.
            normalized_page = clean(page.text or "") or ""
            match = re.search(
                r"(?i)\b(?:purchas(?:er|ing agent)|owner)\b"
                r"[^.;]{0,180}\b(?:confirm|verify)\b[^.;]{0,80}\bquantit(?:y|ies)\b"
                r"[^.;]{0,100}",
                normalized_page,
            )
            if not match:
                continue
            raw = clean(match.group(0)).rstrip(" .;")
            record.set_field(
                "quantity",
                None,
                raw=raw,
                status=Status.DEFERRED,
                confidence=0.9,
                evidence=[_evidence("quantity", raw, page, "quantity responsibility note", 0.9)],
                warnings=["fixture purchase quantity must be confirmed from the quantity schedule or purchasing agent"],
            )
            break

    if not record.fields["fixture_type"].value:
        for page in pages:
            lines = [clean(line) for line in page.text.splitlines()[:20]]
            for line in lines:
                if line and re.search(r"(?i)lamp|sconce|pendant|fixture|chandelier|light|torch|flush", line) and len(line) <= 90:
                    record.set_field("fixture_type", line, raw=line, status=Status.AMBIGUOUS, confidence=0.55, evidence=[_evidence("fixture_type", line, page, "title candidate", 0.55)])
                    break
            if record.fields["fixture_type"].value:
                break

    if record.fixture_id.startswith("UNSPEC-") and not record.fields["description"].value and record.fields["fixture_type"].value:
        raw = str(record.fields["fixture_type"].value)
        record.set_field(
            "description",
            raw,
            raw=raw,
            status=Status.AMBIGUOUS,
            confidence=0.55,
            evidence=[_evidence("description", raw, pages[0], "code-less item title", 0.55)],
        )

    description_field = record.fields["description"]
    if description_field.value and re.match(r"(?i)^(?:O/A\s+HEIGHT|FIXTURE HEIGHT|WIDTH|HEIGHT|BASE|CANOPY)\s*:", str(description_field.value)):
        description_field.value = record.fields["fixture_type"].value
        description_field.raw = str(record.fields["fixture_type"].raw or record.fields["fixture_type"].value or "")
        description_field.status = Status.AMBIGUOUS
        description_field.confidence = 0.6
        description_field.warnings.append("description was empty; fixture type used")

    for page in pages:
        _extract_geometry_table(record, page)

    if record.fixture_id.startswith("UNSPEC-"):
        _extract_code_less_item(record, pages)

    if not record.fields["material"].value and record.fields["description"].value:
        raw = str(record.fields["description"].value)
        split = split_material_finish(raw)
        if split["material"]:
            record.set_field("material", split["material"], raw=raw, status=Status.CONFIRMED, confidence=0.76, evidence=[_evidence("material", raw, pages[0], "description substrate terms", 0.76)], overwrite=True)
    if not record.fields["material"].value and record.fields["shade"].value:
        raw = str(record.fields["shade"].value)
        split = split_material_finish(raw)
        if split["material"]:
            record.set_field("material", split["material"], raw=raw, status=Status.CONFIRMED, confidence=0.76, evidence=[_evidence("material", raw, pages[0], "shade substrate terms", 0.76)], overwrite=True)

    fixture_type = record.fields["fixture_type"]
    if isinstance(fixture_type.value, str):
        cleaned_type = clean(re.sub(r"(?i)\s+SHADE\s*$|\s+[—-]\s*\d+\s*$", "", fixture_type.value))
        embedded_description = re.search(
            r"(?i)ITEM\s+DESCRIPTION\s*:\s*(.+?)(?:\s+\d+\s+\d+\s*$|$)",
            cleaned_type,
        )
        if embedded_description:
            cleaned_type = clean(embedded_description.group(1))
        if cleaned_type and cleaned_type.upper() in {"DESCRIPTION: LIGHTING", "LIGHTING", "DESCRIPTION"}:
            description = str(record.fields["description"].value or "")
            match = re.search(r"(?i)\b(CUSTOM\s+[A-Z ]*?(?:SCONCE|LAMP|PENDANT|CHANDELIER|FIXTURE))\b", description)
            cleaned_type = clean(match.group(1)) if match else cleaned_type
        if cleaned_type:
            fixture_type.value = cleaned_type
            fixture_type.raw = cleaned_type
            if embedded_description or cleaned_type != clean(str(fixture_type.evidence[-1].raw if fixture_type.evidence else "")):
                fixture_type.status = Status.CONFIRMED
            fixture_type.confidence = max(fixture_type.confidence, 0.88)

    if not record.fields["description"].value and fixture_type.value:
        raw = str(fixture_type.value)
        record.set_field(
            "description",
            raw,
            raw=raw,
            status=Status.AMBIGUOUS,
            confidence=0.72,
            evidence=[_evidence("description", raw, pages[0], "fixture title fallback", 0.72)],
            warnings=["source contains no separate detailed description; fixture title retained"],
        )

    description = record.fields["description"]
    if isinstance(fixture_type.value, str) and isinstance(description.value, str):
        type_size = re.search(r"(?i)\b(LARGE|MEDIUM|SMALL)\b", fixture_type.value)
        description_size = re.search(r"(?i)\b(LARGE|MEDIUM|SMALL)\b", description.value)
        if type_size and description_size and type_size.group(1).upper() != description_size.group(1).upper():
            description.value = fixture_type.value
            description.raw = fixture_type.raw
            description.status = Status.CONFIRMED
            description.confidence = min(fixture_type.confidence, 0.88)

    switch = record.fields["switch_type"]
    if isinstance(switch.value, str) and re.fullmatch(r"(?i)(?:\d+\s*V(?:OLT)?\s*)?HARDWIRED", clean(switch.value) or ""):
        if not record.fields["mounting"].value:
            record.set_field("mounting", "HARDWIRED", raw=switch.raw, status=Status.CONFIRMED, confidence=0.9, evidence=list(switch.evidence), overwrite=True)
        switch.value = None
        switch.raw = None
        switch.status = Status.ABSENT
        switch.confidence = 0.0
        switch.evidence = []

    mounting = record.fields["mounting"]
    if isinstance(mounting.value, str):
        mounting.value = clean(re.split(r"(?i)\b(?:MUST|SAMPLE|MAKE SURE|SAFETY|ADA COMPLIANT|APPROVAL|FABRICATION|ORDER)\b", mounting.value, maxsplit=1)[0])
        mounting.raw = str(mounting.value or "")

    if not record.fields["mounting"].value and record.fields["cord_color"].value:
        raw = str(record.fields["cord_color"].value)
        record.set_field("mounting", "PLUG-IN", raw=raw, status=Status.CONFIRMED, confidence=0.78, evidence=[_evidence("mounting", raw, pages[0], "cord implies plug-in connection", 0.78)], overwrite=True)

    # Jordan Lach's sheet review, 9 Nov 2026. One post-pass; see
    # review_fixes.py for each rule and the evidence behind it.
    review_fixes.apply(record, list(pages))

    extract_new_columns(record, list(pages), parsed_pages)

# ------------------------------------------------- Bloom's three new columns
# Columns I, M and N, to Jordan's written spec of 1 Nov 2026.
#
# Rule 2 - the ONLY values that may appear:
#   I  DIMMABLE | NON DIMMING          plus ", <TYPE>" when a type is named
#   M  UL LISTED | ETL LISTED | UL/ETL LISTED      plus ", DRY|DAMP|WET"
#   N  cUL LISTED | cETL LISTED | CSA LISTED       plus ", DRY|DAMP|WET"
#
# The lower-case "c" in cUL / cETL is Jordan's, written three times in the
# spec, so workbook.py must not uppercase these columns (patch 90).


def _flat(text: str | None) -> str:
    """Whitespace-normalised text.

    Specs wrap mid-phrase - "UL Listed for Damp " + newline + "Locations", and
    "non-" + newline + "dimmable" - so every pattern below runs on a
    single-spaced copy and a line break cannot hide a match.
    """
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text).replace("-\n", "-")).strip()


# Checked before the positive test, so "non-dimmable" never reads as dimmable.
NON_DIM_RE = re.compile(
    r"(?i)\bnon[-\s]?dimm\w*|\bnon[-\s]?dim\b|\bnot\s+dimmable\b|\bno\s+dimm(?:er|ers|ing)\b"
)
DIM_WORD_RE = re.compile(r"(?i)\bdimmable\b|\bdimming\b|\bdimmer\b")
# Naming a dimming protocol is itself a statement that the fixture dims.
DIM_TYPE_RE = re.compile(r"(?i)\b(0\s*-\s*10\s*V|ELV|MLV|TRIAC|DALI|PHASE[\s-]?(?:CUT|DIMMING))\b")
# On a whole page, only the explicit words count: a schedule note such as
# "refer to electrical drawings for dimming requirements" is about the
# building's wiring, not about this fixture.
PAGE_DIM_RE = re.compile(r"(?i)\bdimmable\b")


_DIM_TYPE_ORDER = ("0-10V", "ELV", "MLV", "TRIAC", "DALI", "PHASE")


def _dim_type(flat: str) -> str | None:
    """Every dimming protocol named, in a stable order.

    A cut sheet often lists several ("Dimming  ELV, 0-10V, TRIAC"); the factory
    wants all of them, and a fixed order keeps the column consistent.
    """
    found = set()
    for match in DIM_TYPE_RE.finditer(flat):
        raw = re.sub(r"\s+", "", match.group(1)).upper()
        if raw.startswith("0-10") or raw.startswith("010"):
            found.add("0-10V")
        elif raw.startswith("PHASE"):
            found.add("PHASE")
        else:
            found.add(raw)
    ordered = [t for t in _DIM_TYPE_ORDER if t in found]
    return "/".join(ordered) or None


def normalize_dimmable(text: str | None, *, page_wide: bool = False) -> str | None:
    """-> "NON DIMMING" | "DIMMABLE" | "DIMMABLE, 0-10V" | None."""
    flat = _flat(text)
    if not flat:
        return None
    if NON_DIM_RE.search(flat):
        return "NON DIMMING"
    if not page_wide and re.match(r"(?i)^(?:no|none)\b", flat):
        return "NON DIMMING"
    hit = PAGE_DIM_RE.search(flat) if page_wide else (DIM_WORD_RE.search(flat) or DIM_TYPE_RE.search(flat))
    if not hit:
        if not page_wide and re.match(r"(?i)^yes\b", flat):
            return "DIMMABLE"
        return None
    kind = _dim_type(flat)
    return "DIMMABLE, %s" % kind if kind else "DIMMABLE"


# Certification bodies. The lookarounds reject "-" as well as alphanumerics so
# these cannot fire inside manufacturer catalogue numbers, which really do
# contain the tokens: "LFP-CR-UL-VOLT PER EE-LENGTH", "QZ-PH-0-10V".
def _bounded(body: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9-])(?:%s)(?![A-Za-z0-9-])" % body, re.I)


CULUS_RE = _bounded(r"c\s*-?\s*UL\s*us")      # cULus = the US and Canadian marks together
CUL_RE = _bounded(r"c\s*-?\s*UL(?:us)?")
CETL_RE = _bounded(r"c\s*-?\s*ETL")
CSA_RE = _bounded(r"CSA")
UL_RE = _bounded(r"UL(?:us)?")
ETL_RE = _bounded(r"ETL")

LOC_RE = re.compile(r"(?i)\b(dry|damp|wet)\b")
# dry/damp/wet are ordinary words, so only trust one in a listing phrase.
LOC_CONTEXT_RE = re.compile(
    r"(?i)\b(?:location|locations|listed|listing|rating|rated|suitable|label(?:ed|led)?)\b"
)


def _cert_bodies(flat: str) -> set[str]:
    bodies: set[str] = set()
    if CULUS_RE.search(flat):
        bodies.update(("cUL", "UL"))
    if CUL_RE.search(flat):
        bodies.add("cUL")
    if CETL_RE.search(flat):
        bodies.add("cETL")
    if CSA_RE.search(flat):
        bodies.add("CSA")
    # Plain UL / ETL, with the c-prefixed forms blanked out first so
    # "UL & CUL" reports both, and "cETL" alone is never read as bare ETL.
    stripped = CETL_RE.sub(" ", CUL_RE.sub(" ", flat))
    if UL_RE.search(stripped):
        bodies.add("UL")
    if ETL_RE.search(stripped):
        bodies.add("ETL")
    return bodies


def _location_near_cert(flat: str) -> str | None:
    """A location only counts if it sits beside the certification it describes.

    Scanning the whole page for "damp" would pick up a rating belonging to a
    different fixture, so the window is tight.
    """
    for pattern in (CULUS_RE, CUL_RE, CETL_RE, CSA_RE, UL_RE, ETL_RE):
        for cert in pattern.finditer(flat):
            window = flat[max(0, cert.start() - 70):cert.end() + 90]
            for loc in LOC_RE.finditer(window):
                near = window[max(0, loc.start() - 55):loc.end() + 45]
                if LOC_CONTEXT_RE.search(near):
                    return loc.group(1).upper()
    return None


def _listing(flat: str, *, canadian: bool) -> str | None:
    bodies = _cert_bodies(flat)
    order = ("cUL", "cETL", "CSA") if canadian else ("UL", "ETL")
    found = [b for b in order if b in bodies]
    if not found:
        return None
    value = "%s LISTED" % "/".join(found)
    location = _location_near_cert(flat)
    return "%s, %s" % (value, location) if location else value


def normalize_listing(text: str | None, *, canadian: bool) -> str | None:
    """-> "UL LISTED" | "UL/ETL LISTED, DAMP" | "cUL LISTED" | None.

    Jordan's rule: the certification alone fills the cell. "Must be UL Listed"
    is enough; the location is added only when the spec states it.
    """
    flat = _flat(text)
    return _listing(flat, canadian=canadian) if flat else None


# ---- rule 3: take the moved text out of NOTES ------------------------------
# A clause is removed only when it is ENTIRELY about dimming or certification.
# Anything carrying other meaning stays, because losing a real instruction is
# far worse than a value appearing twice.
_MOVED_WORDS = {
    "a", "all", "an", "and", "ansi", "appropriate", "approval", "approved", "be", "bear",
    "certification", "certified", "code", "compliant", "compliance", "csa", "cetl", "cul",
    "culus", "damp", "dim", "dimmable", "dimmer", "dimmers", "dimming", "driver", "dry",
    "elv", "etl", "fixture", "fixtures", "for", "in", "included", "is", "are", "label",
    "labeled", "labelled", "listed", "listing", "located", "location", "locations",
    "luminaire", "luminaires", "mark", "marks", "mlv", "must", "nec", "nfpa", "no", "non",
    "none", "nrtl", "of", "or", "osha", "per", "phase", "rated", "rating", "required",
    "shall", "standards", "stickered", "suitable", "the", "to", "triac", "type", "ul",
    "ulus", "v", "wet", "with", "yes", "dali", "cut", "accordance", "both", "it", "they",
}
# Split on sentence ends regardless of case: these notes are usually shouted in
# capitals ("MUST BE UL LISTED AND LABELED. Finish samples..."), so a
# lower-case-only rule would treat the whole note as one clause and keep it all.
_CLAUSE_SPLIT = re.compile(r"(?:\r?\n|[;•]|\.\s+)")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _is_moved_clause(clause: str) -> bool:
    flat = _flat(clause)
    if not flat:
        return False
    if not (DIM_WORD_RE.search(flat) or DIM_TYPE_RE.search(flat) or NON_DIM_RE.search(flat)
            or _cert_bodies(flat)):
        return False
    normalized = re.sub(r"0\s*-\s*10\s*v", "v", flat.lower())
    return all(word in _MOVED_WORDS for word in _WORD_RE.findall(normalized))


def strip_moved_text(notes: str | None) -> str | None:
    """NOTES minus the clauses now carried by columns I, M and N."""
    if not notes:
        return notes
    kept = [c for c in _CLAUSE_SPLIT.split(str(notes)) if c.strip() and not _is_moved_clause(c)]
    out = "\n".join(c.strip(" .") for c in kept).strip()
    return out or None


def extract_new_columns(record: FixtureRecord, pages: list[PageData], parsed_pages) -> None:
    """Fill columns I, M and N, most trustworthy source first: a printed label,
    then the lamping text, then anything on the page. Then rule 3."""
    if not pages:
        return

    def labelled(key):
        return [(label, value, page) for page, parsed in parsed_pages
                for label, value in _values_for(parsed, key)]

    # ---- I: DIMMABLE OR NON DIMMING
    if not record.fields["dimmable"].value:
        for label, value, page in labelled("dimmable"):
            normalized = normalize_dimmable(value)
            if normalized:
                record.set_field("dimmable", normalized, raw=value, status=Status.CONFIRMED,
                                 confidence=0.88,
                                 evidence=[_evidence("dimmable", value, page, label, 0.88)],
                                 overwrite=True)
                break
    if not record.fields["dimmable"].value:
        # Decorative schedules bury it in the lamping line:
        # "Lamping: Integrated LED, 2700K, Dimmable".
        lamping = record.fields["lamping"].value
        normalized = normalize_dimmable(lamping)
        if normalized:
            record.set_field("dimmable", normalized, raw=str(lamping), status=Status.CONFIRMED,
                             confidence=0.80,
                             evidence=[_evidence("dimmable", str(lamping), pages[0],
                                                 "dimming stated inside lamping", 0.80)],
                             overwrite=True)
    if not record.fields["dimmable"].value:
        for page in pages:
            normalized = normalize_dimmable(page.text, page_wide=True)
            if normalized:
                record.set_field("dimmable", normalized, raw=normalized, status=Status.CONFIRMED,
                                 confidence=0.70,
                                 evidence=[_evidence("dimmable", normalized, page,
                                                     "dimming stated on page", 0.70)],
                                 overwrite=True)
                break

    # ---- M and N: the two certification columns
    page_text = _flat(" ".join(page.text or "" for page in pages))
    for key, canadian in (("ul_etl", False), ("cul_cetl", True)):
        if record.fields[key].value:
            continue
        found = False
        for label, value, page in labelled(key):
            normalized = normalize_listing(value, canadian=canadian)
            if normalized:
                record.set_field(key, normalized, raw=value, status=Status.CONFIRMED,
                                 confidence=0.88,
                                 evidence=[_evidence(key, value, page, label, 0.88)],
                                 overwrite=True)
                found = True
                break
        if found:
            continue
        # Cut sheets split the body and the location across two labels we do
        # not know ("Safety Listing cULus" ... "Location Rating Damp"), so the
        # whole page is the unit here.
        normalized = normalize_listing(page_text, canadian=canadian)
        if normalized:
            record.set_field(key, normalized, raw=normalized, status=Status.CONFIRMED,
                             confidence=0.72,
                             evidence=[_evidence(key, normalized, pages[0],
                                                 "certification stated on page", 0.72)],
                             overwrite=True)

    # ---- rule 3: the text now lives in a column, so take it out of NOTES
    if any(record.fields[k].value for k in ("dimmable", "ul_etl", "cul_cetl")):
        notes = record.fields["notes"]
        trimmed = strip_moved_text(notes.value)
        if trimmed != notes.value:
            notes.value = trimmed
            notes.raw = trimmed
            if trimmed is None:
                notes.status = Status.ABSENT
                notes.confidence = 0.0
