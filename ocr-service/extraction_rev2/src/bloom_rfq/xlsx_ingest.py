"""Read a fixture schedule that arrived as a spreadsheet.

17 Nov 2026. Ritz Carlton Nizuc Cancun forwarded an RFQ whose only real
attachment was `Ritz Cancun - PA Residences - Lighting.xlsx`: an 18-fixture
lighting schedule with item codes, descriptions, finishes, model numbers,
commodity classes and quantities. The console typed it `kind="other"` at unpack
(`.xlsx` is bucketed there), classify fell to its `else` branch and recorded
"unsupported format (.xlsx) - not analysed", `needs_review` was then forced to
False for `kind == "other"`, and decide skipped the whole RFQ as `link_only`
with the message "Download the files and forward them as attachments" -- which
was false, because the schedule WAS attached. 18 quotable fixtures, invisible.

This module does not invent a second extractor. The contract in contract.py is
the spine: EXTRACTED_KEYS names the 17 fields an extractor owes, every value is
a FieldValue carrying status/confidence/evidence, and set_field() escalates a
disagreeing candidate to CONFLICT rather than overwriting. All the domain
knowledge already lives in normalize.py and rules.py as pure text -> value
functions. So the job here is only:

    spreadsheet cell -> raw field text -> the EXISTING normalizers -> FieldValue

and then review_fixes.apply(), so an Excel row gets the same 9 Nov corrections a
PDF row gets. The result is a real ExtractionResult, which means
build_factory_workbook() works on it untouched: 25 columns, the two formulas,
the yellow editable cells, contact scrubbing and verify().

Deliberate choices, recorded because they are judgements and not facts:

  * Pricing is dropped at READ time, by header name -- Unit Price, Extended
    Cost, and the BIDDER n blocks. This file is the designer's bid comparison:
    it carries eight bidders' numbers and USD/EUR/MXN conversion rates. Visual
    redaction is not enough for a spreadsheet, so these columns are never read
    into a field at all. Same failure class as the Bloom bid proposal leaking
    $2,268.00 into G11 of the Joe's Seafood test.
  * One row per item code, quantities SUMMED. R833A is scheduled in several
    areas (6L_54 Lift Lobby W1, 6L_55 Lift Lobby W2, ...) with a quantity each
    time. A factory quotes a fixture once, so the areas are recorded in NOTES
    and the quantities add up.
  * No UL/ETL inference. "Item Location: Indoor" and "Commodity: Outdoor" are
    suggestive, but a fabricated listing is worse than a blank one, so ul_etl
    and cul_cetl stay ABSENT unless the sheet states a mark.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .contract import EXTRACTED_KEYS
from .normalize import clean, normalize_quantity, split_material_finish
from .rules import (
    normalize_dimension_text,
    normalize_dimmable,
    normalize_listing,
    strip_moved_text,
    valid_fixture_type_candidate,
)
from .schema import Evidence, ExtractionResult, FixtureRecord, PageData, Status

try:  # review_fixes landed 10 Nov; tolerate its absence rather than fail a run
    from . import review_fixes
except Exception:  # pragma: no cover
    review_fixes = None  # type: ignore[assignment]


# --------------------------------------------------------------- header model
#
# Header text -> contract field key. Matched case-insensitively against the
# whole cell, after collapsing whitespace and dropping trailing numbering such
# as "No." Order matters: the first pattern that matches a header wins, so the
# more specific patterns come first.
HEADER_MAP: tuple[tuple[str, str], ...] = (
    # the item code, by every name a designer uses for it
    (r"^(?:ITEM\s*(?:CODE|NO\.?|#|NUMBER)|CODE|SPEC\.?\s*#|SPEC\.?\s*NO\.?|"
     r"TAG|MARK|TYPE\s*(?:MARK|TAG)?|FIXTURE\s*(?:TYPE|TAG|CODE)|"
     r"LUMINAIRE\s*(?:TYPE|TAG)|DESIGNATION|SYMBOL)$", "spec_number"),
    (r"^(?:DETAILED\s+)?DESCRIPTION(?:\s+OF\s+FIXTURE)?$", "description"),
    (r"^(?:FINISH(?:ES)?|FINISH\s*/\s*FABRIC.*|FINISHES?\s*/.*|"
     r"MATERIAL\s*(?:/|AND)\s*FINISH|FINISH\s*CODE)$", "_material_finish"),
    (r"^(?:MATERIAL|MATERIALS|BASE\s*METAL(?:\s*TYPE)?|"
     r"MATERIAL:?\s*BASE\s*METAL.*)$", "material"),
    (r"^(?:QTY\.?|QUANTITY|TOTAL\s*QTY\.?|QTY\s*REQ.*|NO\.?\s*OF\s*UNITS)$", "quantity"),
    (r"^(?:LAMPING|LAMP(?:ING)?\s*(?:TYPE|SPEC.*)?|BULB|BULB\s*TYPE|"
     r"SOURCE|LIGHT\s*SOURCE|LAMP\s*QTY\.?)$", "lamping"),
    (r"^(?:DIMMABLE|DIMMING|DIMMABLE\s*OR\s*NON\s*DIMMING|DIMMER)$", "dimmable"),
    (r"^(?:DIMENSIONS?|OVERALL\s*DIMENSIONS?.*|SIZE|DIMS?\.?)$", "dimensions_spec"),
    (r"^(?:SHADE|LAMPSHADE.*|DIFFUSER)$", "shade"),
    (r"^(?:SWITCH(?:\s*TYPE)?|SWITCHING|ON/OFF.*)$", "switch_type"),
    (r"^(?:UL\s*/?\s*ETL.*|UL(?:\s*LISTING|\s*LISTED|\s*RATING)?)$", "ul_etl"),
    (r"^(?:CUL\s*/?\s*CETL.*|C-?UL.*|CSA.*)$", "cul_cetl"),
    (r"^(?:CORD\s*COLOR|CORD\s*COLOUR|CORD)$", "cord_color"),
    (r"^(?:MOUNTING|MOUNT(?:\s*TYPE)?|INSTALLATION|COMMODITY|CATEGORY)$", "mounting"),
    (r"^(?:NOTES?|REMARKS?|COMMENTS?|SPECIAL\s*NOTES?)$", "notes"),
    # context columns: not fields of their own, but worth carrying into NOTES
    (r"^(?:AREA|ROOM|LOCATION|SUB-?\s*AREA|ITEM\s*LOCATION|SPACE)$", "_area"),
    (r"^(?:MODEL\s*(?:NO\.?|NUMBER|NAME)?|MANUFACTURER|MANUFACTURE|VENDOR|"
     r"SUPPLIER|MFR\.?)$", "_model"),
    (r"^(?:UNIT\s*OF\s*MEASURE|UOM|UNIT)$", "_uom"),
    (r"^(?:MANUFACTURING\s*LEAD\s*TIME|LEAD\s*TIME)$", "_lead"),
)

# Columns that must never be read into a field. A spreadsheet is not redactable
# the way a page is, so pricing is excluded at source rather than hidden later.
DENY_HEADER = re.compile(
    r"(?i)\b(?:BIDDER|UNIT\s*PRICE|EXTENDED\s*COST|TOTAL\s*COST|"
    r"COST|PRICE|MARGIN|MARKUP|BUDGET|CONVERSION|FOB|FREIGHT|DUTY|"
    r"TARIFF|DISCOUNT|QUOTE|USD|EUR|MXN|RMB)\b"
)

# A row is a data row when its code cell holds something code-shaped. Both the
# hyphenated house style (LT-157, CON-LTG-01) and the hyphen-less style this
# file uses (R832, R833A, R837D) are accepted here, because unlike a page of
# running prose a dedicated "Item Code" column is itself the evidence that the
# cell is a code. That is the same context-over-shape doctrine hyphenless.py
# applies to pages: the column admits, the shape alone never would.
CODE_CELL = re.compile(r"^[A-Z]{1,6}(?:[-_. ]?[A-Z0-9]{1,6}){0,3}$", re.I)
CODE_HAS_DIGIT = re.compile(r"\d")

# Cells that look code-shaped but are not items.
CODE_DENY = re.compile(
    r"(?i)^(?:N/?A|TBD|TBC|NONE|NIL|VARIES|EA|EACH|LOT|SET|PAIR|"
    r"YES|NO|SEE\s*NOTES?|EXISTING|OFOI|CFCI|BY\s*OTHERS?)$"
)

SHEET_DENY = re.compile(r"(?i)\b(?:instruction|legend|cover|index|summary|revision)\b")

# "Dimmable - TBC with lighting consultant" is an open question, not a stated
# capability. normalize_dimmable() sees the word and returns DIMMABLE, which is
# right for a spec sheet that asserts it and wrong for a schedule that defers
# it. The shared normalizer is not changed -- the PDF path depends on it -- so
# the deferral is detected here and the field is left ABSENT instead.
DIMMABLE_DEFERRED = re.compile(
    r"(?i)\bdimmab\w*\b[^;|\n]{0,40}?\b(?:TBC|TBD|TO\s+BE\s+"
    r"(?:CONFIRMED|DETERMINED|COORDINATED|ADVISED)|BY\s+OTHERS?|\?)"
)

# MOUNTING is a method, not a place. "Lighting - Outdoor" and "Indoor" describe
# where a fixture lives; writing either into MOUNTING would tell the factory
# nothing it can build to, so only these words are accepted as a mounting and
# anything else from a commodity column is carried as a note.
MOUNTING_WORDS = re.compile(
    r"(?i)\b(?:HARDWIRED|HARD\s*WIRED|PORTABLE|PLUG[-\s]?(?:IN|AND[-\s]?PLAY)?|"
    r"RECESSED|SURFACE|SEMI[-\s]?FLUSH|FLUSH|PENDANT|SUSPENDED|WALL|CEILING|"
    r"TRACK|MONOPOINT|POLE|BOLLARD|STAKE|TABLE|FLOOR|DESK|CLAMP|CORD)\b"
)

# A labelled sub-field inside a description cell. Drawn from the same
# vocabulary rules.py already uses for page text (LAMP_SUBFIELDS,
# BOUNDARY_LABELS), so a schedule and a spec sheet agree on what these are.
SUBFIELD_LABEL = re.compile(
    r"(?i)^(?:CORD\s*(?:LENGTH|TYPE|COLOU?R)?|DIMMAB\w*|DIMMING|DIMMER|"
    r"LAMPING|LAMP\s*(?:TYPE|QTY\.?|WATTAGE)?|BULB(?:\s*TYPE|\s*SHAPE)?|"
    r"SOCKET(?:\s*TYPE)?|WATTAGE|VOLTAGE|KELVINS?|COLOU?R\s*TEMP\w*|"
    r"DRIVER|SWITCH(?:\s*(?:TYPE|LOCATION|COLOU?R))?|PLUG(?:\s*STYLE)?|"
    r"WEIGHT|FINISH(?:ES)?|MATERIALS?|UL\s*(?:RATING|LISTING|LISTED)?|"
    r"INTEGRATED\s*LED|CERTIFICATION)\b"
)

# A pointer to another document is provenance, not a description of a fixture.
CROSS_REFERENCE = re.compile(
    r"(?i)^(?:(?:RESIDENTIAL\s+)?FF&E\s+)?(?:PDF|DWG|DRAWING|SHEET|REF(?:ERENCE)?|"
    r"SEE|REFER\s+TO|PER)\b.*$|^.*\bP\.?\s*\d{1,4}\s*$"
)


def _flatten(value: str | None) -> str | None:
    """One line. Schedule cells carry hard newlines inside a single value."""
    if value is None:
        return None
    return clean(re.sub(r"[\r\n]+", " ", str(value)))


def _norm_header(value: Any) -> str:
    text = clean(str(value)) if value is not None else None
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().upper().rstrip(":.")


def _field_for_header(header: str) -> str | None:
    if not header or DENY_HEADER.search(header):
        return None
    for pattern, key in HEADER_MAP:
        if re.match(pattern, header, re.I):
            return key
    return None


def _find_header_row(rows: list[tuple], limit: int = 30) -> tuple[int, dict[int, str]] | None:
    """The header row is the first row that labels an item-code column.

    Schedules carry title blocks, bidder names and currency tables above the
    table proper -- in the Ritz file the header is row 7, with "BIDDER 1..8" on
    row 4 and conversion rates on rows 1-3. So the header is found, never
    assumed to be row 1.
    """
    best: tuple[int, dict[int, str]] | None = None
    for index, row in enumerate(rows[:limit]):
        mapping: dict[int, str] = {}
        has_code = False
        for column, raw in enumerate(row):
            header = _norm_header(raw)
            key = _field_for_header(header)
            if key:
                mapping.setdefault(column, key)
                if key == "spec_number":
                    has_code = True
        if has_code and len(mapping) >= 3:
            return index, mapping
        if mapping and (best is None or len(mapping) > len(best[1])):
            best = (index, mapping)
    return best if best and len(best[1]) >= 4 else None


# ---------------------------------------------------------------- row reading
def _split_description(raw: str | None) -> dict[str, str | None]:
    """Pull fixture type, dimensions and the remainder out of a description.

    Schedules commonly pack several fields into one cell, delimited. The Ritz
    file writes "Wicker Ceiling Lamp | L4140 x W10280 x H600 mm | Custom
    dimension | Ref ...". Nothing is guessed: a leading segment becomes the
    fixture type only if valid_fixture_type_candidate() accepts it, and a
    segment becomes dimensions only if it carries a real measurement.
    """
    text = clean(raw)
    if not text:
        return {"fixture_type": None, "dimensions_spec": None, "rest": None}
    parts = [clean(p) for p in re.split(r"\s*[|\n]\s*", text)]
    parts = [p for p in parts if p]
    if not parts:
        return {"fixture_type": None, "dimensions_spec": None, "rest": None}

    fixture_type = None
    if valid_fixture_type_candidate(parts[0]) and len(parts) > 1:
        fixture_type = parts.pop(0)

    dimensions = None
    for index, part in enumerate(list(parts)):
        candidate = normalize_dimension_text(part)
        if candidate and re.search(r"\d", candidate) and re.search(
            r"(?i)\b(?:mm|cm|m|in|inch|\"|')\b|[LWHD]\s*\d", part
        ):
            dimensions = candidate
            parts.pop(index)
            break

    # A pointer to the source document ("Residential FF&E PDF p.66") is
    # provenance. It belongs in NOTES, not in DETAILED DESCRIPTION OF FIXTURE,
    # which the factory reads as what to build.
    references = [p for p in parts if CROSS_REFERENCE.match(p)]
    rest = [p for p in parts if p not in references]

    # Schedules pack labelled sub-fields into the description cell ("Cord
    # Length: -", "Dimmable - TBC with lighting consultant"). Bloom's own
    # sheets keep DETAILED DESCRIPTION OF FIXTURE short -- the Stonewright
    # sheet reads "CUSTOM BRANCH CHANDELIER" with dimensions in their own
    # column -- so a labelled sub-field goes to NOTES, and one whose value is
    # blank or a dash is dropped entirely rather than shipped as noise.
    subfields: list[str] = []
    body: list[str] = []
    for part in rest:
        label = SUBFIELD_LABEL.match(part)
        if label:
            value = clean(part[label.end():].lstrip(":-– ").strip())
            if value and value not in {"-", "--", "N/A", "NA", "TBD", "TBC"}:
                subfields.append(part)
            continue
        body.append(part)

    return {
        "fixture_type": fixture_type,
        "dimensions_spec": dimensions,
        # Keep the column populated: the body text if the cell had any, else
        # the fixture type, which is what Bloom's own description reads like.
        "rest": "; ".join(body) or fixture_type,
        "references": "; ".join(references) or None,
        "subfields": "; ".join(subfields) or None,
    }


def _ev(field: str, raw: str | None, row: int, header: str) -> Evidence:
    return Evidence(
        field=field,
        raw=raw,
        page=row,
        bbox=None,
        source="xlsx_cell",
        confidence=0.9,
        label=header,
    )


def _put(record: FixtureRecord, key: str, value, *, raw, row: int, header: str,
         confidence: float = 0.9, status: Status = Status.CONFIRMED) -> None:
    if value in (None, ""):
        return
    if key not in EXTRACTED_KEYS:
        return
    record.set_field(
        key,
        value,
        raw=raw,
        status=status,
        confidence=confidence,
        evidence=[_ev(key, raw, row, header)],
    )


def _record_from_cells(code: str, cells: dict[str, list[tuple[str, str]]],
                       row: int) -> FixtureRecord:
    """Build one FixtureRecord from a schedule row's mapped cells.

    `cells` maps a field key (or a "_" context key) to [(value, header), ...].
    Every value goes through the normalizer that already owns that field, so an
    Excel row and a PDF page reach the same conclusions by the same rules.
    """
    record = FixtureRecord(fixture_id=code, pages=[row])

    def first(key: str) -> tuple[str | None, str]:
        pairs = cells.get(key) or []
        for value, header in pairs:
            if _flatten(value):
                return _flatten(value), header
        return None, ""

    def joined(key: str) -> str:
        seen: list[str] = []
        for value, _ in (cells.get(key) or []):
            flat = _flatten(value)
            if flat and flat not in seen:
                seen.append(flat)
        return "; ".join(seen)

    _put(record, "spec_number", code, raw=code, row=row, header="Item Code")

    # ---- description, and the fields commonly packed inside it
    description, desc_header = first("description")
    parts = _split_description(description)
    if parts["rest"]:
        _put(record, "description", _flatten(parts["rest"]),
             raw=description, row=row, header=desc_header or "Description")
    if parts["fixture_type"]:
        _put(record, "fixture_type", parts["fixture_type"].upper(),
             raw=description, row=row, header=desc_header or "Description")
    if parts["dimensions_spec"]:
        _put(record, "dimensions_spec", parts["dimensions_spec"],
             raw=description, row=row, header=desc_header or "Description")

    # an explicit dimensions column beats one parsed out of prose
    dims, dims_header = first("dimensions_spec")
    if dims:
        normalized = normalize_dimension_text(dims)
        if normalized:
            record.set_field(
                "dimensions_spec", normalized, raw=dims, status=Status.CONFIRMED,
                confidence=0.95, evidence=[_ev("dimensions_spec", dims, row, dims_header)],
                overwrite=True,
            )

    # ---- an explicit fixture-type column, if the sheet has one
    typed, typed_header = first("fixture_type")
    if typed and valid_fixture_type_candidate(typed):
        record.set_field(
            "fixture_type", typed.upper(), raw=typed, status=Status.CONFIRMED,
            confidence=0.95, evidence=[_ev("fixture_type", typed, row, typed_header)],
            overwrite=True,
        )

    # ---- material / finish / shade / cord colour
    combined, combined_header = first("_material_finish")
    if combined:
        split = split_material_finish(combined)
        for key in ("material", "finish", "shade", "cord_color"):
            if split.get(key):
                _put(record, key, str(split[key]).upper(), raw=combined, row=row,
                     header=combined_header, confidence=0.85)
    material, material_header = first("material")
    if material:
        _put(record, "material", material.upper(), raw=material, row=row,
             header=material_header, confidence=0.95)
    for key in ("finish", "shade", "cord_color", "lamping", "switch_type"):
        value, header = first(key)
        if value:
            _put(record, key, value.upper(), raw=value, row=row, header=header)

    # ---- quantity
    qty_raw, qty_header = first("quantity")
    if qty_raw is not None:
        value, status = normalize_quantity(qty_raw)
        if value is not None:
            _put(record, "quantity", value, raw=qty_raw, row=row, header=qty_header,
                 status=Status.CONFIRMED if status == "confirmed" else Status.AMBIGUOUS)

    # ---- mounting. "Lighting - Hardwired" / "- Portable" / "- Outdoor" is a
    # commodity class, so keep only the part that speaks to mounting and let
    # review_fixes FIX 2 veto HARDWIRED on a portable lamp.
    mounting, mounting_header = first("mounting")
    commodity_note = None
    if mounting:
        tail = re.sub(r"(?i)^\s*lighting\s*[-:]\s*", "", mounting).strip() or mounting
        if MOUNTING_WORDS.search(tail):
            _put(record, "mounting", tail.upper(), raw=mounting, row=row,
                 header=mounting_header, confidence=0.8)
        else:
            # INDOOR / OUTDOOR and the like: a place, not a method.
            commodity_note = f"{_norm_header(mounting_header) or 'COMMODITY'}: {tail}"

    # ---- fields that are only ever stated, never inferred
    row_text = " ; ".join(
        f"{header}: {value}"
        for pairs in cells.values() for value, header in pairs if clean(value)
    )
    dimmable = normalize_dimmable(row_text)
    if dimmable and DIMMABLE_DEFERRED.search(row_text):
        dimmable = None   # "Dimmable - TBC with lighting consultant": unanswered
    if dimmable:
        _put(record, "dimmable", dimmable, raw=row_text[:300], row=row,
             header="row text", confidence=0.75)
    for key, canadian in (("ul_etl", False), ("cul_cetl", True)):
        listing = normalize_listing(row_text, canadian=canadian)
        if listing:
            _put(record, key, listing, raw=row_text[:300], row=row,
                 header="row text", confidence=0.75)

    # ---- notes: the sheet's own notes, plus context worth carrying
    note_bits: list[str] = []
    own_notes = joined("notes")
    if own_notes:
        note_bits.append(own_notes)
    for key, label in (("_model", "MODEL"), ("_area", "AREA"), ("_lead", "LEAD TIME")):
        value = joined(key)
        if value:
            note_bits.append(f"{label}: {value}")
    if parts.get("subfields"):
        note_bits.append(parts["subfields"])
    if parts.get("references"):
        note_bits.append(f"REF: {parts['references']}")
    if commodity_note:
        note_bits.append(commodity_note)
    raw_notes = "; ".join(b for b in note_bits if b)
    notes = strip_moved_text(_flatten(raw_notes)) if raw_notes else None
    notes = _flatten(notes)
    if notes:
        _put(record, "notes", notes.upper(), raw=raw_notes, row=row,
             header="notes", confidence=0.8)

    return record


def _merge(into: FixtureRecord, extra: FixtureRecord) -> None:
    """Fold a repeat of the same item code into the row already built.

    A schedule lists one fixture once per area. R833A is scheduled at 6L_54 and
    at 6L_55 with a quantity each time; the factory quotes it once, so the
    quantities add and the areas accumulate in NOTES. Spec fields are offered
    to set_field(), which keeps the first value and raises CONFLICT if the
    repeat disagrees -- a real signal that two rows share a code but not a
    specification.
    """
    into.pages.extend(p for p in extra.pages if p not in into.pages)

    a, b = into.fields.get("quantity"), extra.fields.get("quantity")
    if a is not None and b is not None and isinstance(b.value, int):
        if isinstance(a.value, int):
            a.value += b.value
            a.raw = f"{a.raw} + {b.raw}"
            a.evidence.extend(b.evidence)
        else:
            a.value, a.raw, a.status = b.value, b.raw, b.status
            a.evidence.extend(b.evidence)

    for key, value in extra.fields.items():
        if key == "quantity" or value.value in (None, ""):
            continue
        current = into.fields.get(key)
        if current is None or current.value in (None, ""):
            into.set_field(key, value.value, raw=value.raw, status=value.status,
                           confidence=value.confidence, evidence=value.evidence)
            continue
        if key == "notes":
            seen = {s.strip() for s in str(current.value).split(";")}
            additions = [s.strip() for s in str(value.value).split(";")
                         if s.strip() and s.strip() not in seen]
            if additions:
                current.value = "; ".join([str(current.value), *additions])
            continue
        into.set_field(key, value.value, raw=value.raw, status=value.status,
                       confidence=value.confidence, evidence=value.evidence)


def extract_xlsx(path: str | Path, output_dir: str | Path,
                 *, config: dict[str, Any] | None = None
                 ) -> tuple[ExtractionResult, dict[str, object]]:
    """Read a spreadsheet schedule into the same ExtractionResult a PDF yields."""
    import openpyxl

    path = Path(path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    pages: list[PageData] = []
    records: dict[str, FixtureRecord] = {}
    dropped_headers: set[str] = set()

    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        for sheet_index, name in enumerate(workbook.sheetnames, start=1):
            if SHEET_DENY.search(name or ""):
                warnings.append(f"sheet {name!r} skipped by name")
                continue
            worksheet = workbook[name]
            rows = [tuple(r) for r in worksheet.iter_rows(values_only=True)]
            if not rows:
                continue

            found = _find_header_row(rows)
            if not found:
                warnings.append(f"sheet {name!r}: no item-code header row found")
                continue
            header_index, mapping = found

            headers: dict[int, str] = {}
            for column, raw in enumerate(rows[header_index]):
                header = _norm_header(raw)
                if header and DENY_HEADER.search(header):
                    dropped_headers.add(header)
                if header:
                    headers[column] = header

            code_columns = [c for c, key in mapping.items() if key == "spec_number"]
            sheet_text: list[str] = []
            row_count = 0

            for offset, row in enumerate(rows[header_index + 1:], start=header_index + 2):
                code = None
                for column in code_columns:
                    candidate = clean(str(row[column])) if column < len(row) and row[column] is not None else None
                    if (candidate and CODE_CELL.match(candidate)
                            and CODE_HAS_DIGIT.search(candidate)
                            and not CODE_DENY.match(candidate)):
                        code = candidate.upper()
                        break
                if not code:
                    continue

                cells: dict[str, list[tuple[str, str]]] = {}
                for column, key in mapping.items():
                    if key == "spec_number" or column >= len(row):
                        continue
                    value = row[column]
                    if value is None:
                        continue
                    text = clean(str(value))
                    if not text or text.startswith("#"):   # #VALUE!, #REF! etc
                        continue
                    cells.setdefault(key, []).append((text, headers.get(column, key)))

                record = _record_from_cells(code, cells, offset)
                row_count += 1
                sheet_text.append(
                    " ".join(f"{h}: {v}" for pairs in cells.values() for v, h in pairs)
                )
                if code in records:
                    _merge(records[code], record)
                else:
                    records[code] = record

            pages.append(PageData(
                number=sheet_index,
                width=0.0,
                height=0.0,
                text="\n".join(sheet_text),
                words=[],
                text_source="xlsx",
                health=1.0,
                page_role="fixture_schedule",
                fixture_codes=sorted(records),
            ))
            if not row_count:
                warnings.append(f"sheet {name!r}: header found but no item rows read")
    finally:
        workbook.close()

    fixtures = list(records.values())

    if dropped_headers:
        warnings.append(
            "pricing columns were not read: "
            + ", ".join(sorted(dropped_headers)[:12])
        )

    # The same post-pass a PDF record gets, so an Excel row benefits from the
    # 9 Nov review fixes -- above all FIX 2, which stops a portable lamp being
    # written HARDWIRED. This sheet's Commodity column says "Lighting -
    # Portable" for exactly that case.
    if review_fixes is not None:
        for record in fixtures:
            try:
                changed = review_fixes.apply(record, pages)
                if changed:
                    record.flags.extend(changed)
            except Exception as exc:  # noqa: BLE001 - never lose a row to a fix
                warnings.append(f"{record.fixture_id}: review fixes failed ({exc})")

    for record in fixtures:
        record.flags.append(
            "read from a spreadsheet schedule; no cut sheet was supplied, so "
            "PHOTO/DRAWING is empty and there is no item PDF for this fixture"
        )

    result = ExtractionResult(
        source_pdf=str(path),
        pages=pages,
        fixtures=fixtures,
        warnings=warnings,
        project_name=None,
        model_backend="xlsx",
    )
    validation: dict[str, object] = {
        "review_required": True,   # a schedule without cut sheets always gets a look
        "fixture_count": len(fixtures),
        "fixture_issues": {r.fixture_id: list(r.flags) for r in fixtures},
        "pipeline_warnings": warnings,
    }
    return result, validation
