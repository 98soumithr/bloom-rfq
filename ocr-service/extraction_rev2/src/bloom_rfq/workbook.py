from __future__ import annotations

import re
from copy import copy
from io import BytesIO
from pathlib import Path

import openpyxl
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.pagebreak import Break

from .assets import workbook_ready_image
from .contract import ALWAYS_BLANK_KEYS, COLUMNS, FACTORY_COLUMN_COUNT, SHEET_COLUMNS
from .normalize import uppercase_export
from .schema import ExtractionResult


HEADER_ROW = 10
FIRST_DATA_ROW = 11
TEMPLATE_TERMS_START = 23
TEMPLATE_TERMS_END = 24
HEADER_BLUE = "5B9BD5"
EDITABLE_YELLOW = "FFD966"

# Column positions come from the contract so adding a column never needs
# hand-edited numbers here.
COL = {spec.key: index for index, spec in enumerate(SHEET_COLUMNS, 1)}
LAST_COL = FACTORY_COLUMN_COUNT
LAST_LETTER = get_column_letter(LAST_COL)
EDITABLE_KEYS = ("model_room_cost", "remarks", "unit_cost", "tooling_cost", "mr_qty")
# Written in Bloom's exact wording, including the lower-case "c" of cUL /
# cETL, so these are never passed through uppercase_export().
CANONICAL_CASE_KEYS = ("dimmable", "ul_etl", "cul_cetl")
EDITABLE_COLS = tuple(COL[key] for key in EDITABLE_KEYS)


def _total_formula(row: int) -> str:
    qty = get_column_letter(COL["quantity"])
    unit = get_column_letter(COL["unit_cost"])
    tooling = get_column_letter(COL["tooling_cost"])
    return (
        f'=IF(OR(NOT(ISNUMBER({qty}{row})),NOT(ISNUMBER({unit}{row}))),"",'
        f"{qty}{row}*{unit}{row}+N({tooling}{row}))"
    )


def _unit_total_formula(row: int) -> str:
    """Total including tooling, divided back out per unit. Bloom's formula."""
    qty = get_column_letter(COL["quantity"])
    total = get_column_letter(COL["total"])
    return f'=IF({total}{row}="","",{total}{row}/{qty}{row})'


class WorkbookBuildError(RuntimeError):
    pass


# ---------------------------------------------------------------- patch93
# A contact detail reaching the factory copy is the one failure mode with no
# recovery: the factory now has the designer's phone number. Jordan found a
# design firm's number in Summit House's NOTES on 9 Nov.
#
# Two layers. Every extracted text cell is scrubbed as it is written, and the
# finished sheet is rescanned before it is saved; a survivor raises rather
# than ships. The second layer exists because the first depends on a list of
# columns, and a column added later could quietly fall outside it.
CONTACT_PATTERNS = (
    (re.compile(r"\b(?:USA|UK|CAN)?\s*\(?P\)?\s*[:.]?\s*"
                r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b", re.I), "phone"),
    (re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), "phone"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}"), "email"),
    (re.compile(r"\b(?:https?://|www\.)\S+", re.I), "url"),
    (re.compile(r"\b[\w-]{2,}\.(?:COM|NET|ORG|CO|IO)\b", re.I), "domain"),
    (re.compile(r"\b\d{1,5}\s+[A-Z0-9][A-Z0-9.' -]{2,30}\s+"
                r"(?:STREET|ST|AVENUE|AVE|ROAD|RD|BOULEVARD|BLVD|DRIVE|DR|LANE|LN|"
                r"SUITE|STE|FLOOR|FL)\b\.?", re.I), "address"),
)


def strip_contacts(value):
    """Return (clean_value, [(kind, hit), ...]). Non-strings pass through."""
    if not isinstance(value, str) or not value.strip():
        return value, []
    found = []
    scrubbed = value
    for pattern, kind in CONTACT_PATTERNS:
        for hit in pattern.findall(scrubbed):
            found.append((kind, hit if isinstance(hit, str) else str(hit)))
        scrubbed = pattern.sub(" ", scrubbed)
    if not found:
        return value, []
    return re.sub(r"\s{2,}", " ", scrubbed).strip(" ;,.-") or None, found


class ContactLeak(WorkbookBuildError):
    """A contact detail survived into the finished factory sheet."""


# Every on-sheet column that can carry free text written by combine().
# Derived from the contract, so a column move cannot reopen the hole.
SCRUBBABLE_KEYS = tuple(
    c.key for c in SHEET_COLUMNS if c.source == "spec" and c.kind == "text"
)
SCRUB_COLS = frozenset(COL[k] for k in SCRUBBABLE_KEYS)


def _excel_literal(value):
    if isinstance(value, str) and value.startswith("="):
        return "'" + value
    return value


def _copy_cell(source, target) -> None:
    target.value = source.value
    _copy_style(source, target)


def _copy_style(source, target) -> None:
    if not source.has_style:
        return
    target.font = copy(source.font)
    target.fill = copy(source.fill)
    target.border = copy(source.border)
    target.alignment = copy(source.alignment)
    target.number_format = source.number_format
    target.protection = copy(source.protection)


def _copy_top(template_ws, ws) -> None:
    for row in range(1, HEADER_ROW + 1):
        ws.row_dimensions[row].height = template_ws.row_dimensions[row].height
        for col in range(1, LAST_COL + 1):
            if col <= template_ws.max_column:
                _copy_cell(template_ws.cell(row, col), ws.cell(row, col))
    for merged in template_ws.merged_cells.ranges:
        if merged.max_row <= HEADER_ROW and merged.max_col <= LAST_COL:
            ws.merge_cells(str(merged))


def _copy_terms(template_ws, ws, target_start: int) -> int:
    offset = target_start - TEMPLATE_TERMS_START
    for row in range(TEMPLATE_TERMS_START, TEMPLATE_TERMS_END + 1):
        target_row = row + offset
        ws.row_dimensions[target_row].height = template_ws.row_dimensions[row].height
        for col in range(1, LAST_COL + 1):
            if col <= template_ws.max_column:
                _copy_cell(template_ws.cell(row, col), ws.cell(target_row, col))
    for merged in template_ws.merged_cells.ranges:
        if merged.min_row >= TEMPLATE_TERMS_START and merged.max_row <= TEMPLATE_TERMS_END and merged.max_col <= LAST_COL:
            shifted = copy(merged)
            shifted.shift(0, offset)
            ws.merge_cells(str(shifted))
    for image in template_ws._images:
        anchor = getattr(image.anchor, "_from", None)
        if anchor is None or anchor.row + 1 < TEMPLATE_TERMS_START:
            continue
        new_image = XLImage(BytesIO(image._data()))
        new_image.width = image.width
        new_image.height = image.height
        new_image.anchor = f"{get_column_letter(anchor.col + 1)}{anchor.row + 1 + offset}"
        ws.add_image(new_image)
    # The source template stores internal margin/model-room formatting in
    # columns O:S. Those are not part of the item-row contract and
    # otherwise appear as unexplained purple/yellow blocks beside the terms.
    for row in range(target_start, TEMPLATE_TERMS_END + offset + 1):
        for col in range(12, LAST_COL + 1):
            cell = ws.cell(row, col)
            cell.value = None
            cell.fill = PatternFill(fill_type=None)
            cell.border = Border()
    return TEMPLATE_TERMS_END + offset


def _data_style_source(template_ws, key: str):
    source_by_key = {
        "image": "A12",
        "quantity": "R12",
        "unit_cost": "S12",
        "tooling_cost": "T12",
        "total": "U12",
        "unit_total": "V12",
        "mr_qty": "W12",
        "model_room_cost": "X12",
        "remarks": "Y12",
    }
    # J is the generic wrapped-text body cell in the new layout.
    return template_ws[source_by_key.get(key, "J12")]



def _uses_lamp_quantity_fallback(fixture) -> bool:
    return any(evidence.label == "lamp quantity fallback" for evidence in fixture.fields["quantity"].evidence)


def build_factory_workbook(
    result: ExtractionResult,
    template_path: str | Path,
    output_path: str | Path,
    *,
    project_name: str | None = None,
    vendor_name: str | None = None,
    review_required: bool = False,
) -> dict[str, object]:
    template_path, output_path = Path(template_path), Path(output_path)
    if not template_path.exists():
        raise WorkbookBuildError(f"template not found: {template_path}")
    # patch93: rev2_api catches an extract() exception, builds a workbook from
    # an empty ExtractionResult and still reports status=done; verify() then
    # returned ok=True because its per-row loop was an empty range. REICH
    # shipped that way: two images, no fixture rows. Fail instead.
    if not result.fixtures:
        raise WorkbookBuildError(
            "extraction produced zero fixtures; refusing to build a factory "
            "sheet that would ship empty and verify as passing"
        )
    source_wb = openpyxl.load_workbook(template_path)
    template_ws = source_wb.active

    wb = Workbook()
    ws = wb.active
    ws.title = template_ws.title or "FACTORY RFQ"
    ws.sheet_view.showGridLines = False
    _copy_top(template_ws, ws)
    if review_required:
        ws["F1"] = "DRAFT - REVIEW REQUIRED: SEE EXTRACTION JSON"
        ws["F1"].font = Font(bold=True, color="C00000", size=12)
    # Template instruction must agree with the editable yellow factory cells.
    ws["E8"] = "ENTER REMARKS AND COSTS IN YELLOW CELLS"
    ws["E9"] = "请在黄色单元格中填写备注及费用"
    if project_name:
        # G5 holds the printed "PROJECT NAME" label; F6 anchors the white entry box.
        ws["F6"] = str(project_name).upper()
        ws["F6"].font = Font(size=10, bold=True)
        ws["F6"].alignment = Alignment(horizontal="center", wrap_text=True, vertical="center")
    if vendor_name:
        ws["F2"] = str(vendor_name).upper()

    for index, spec in enumerate(SHEET_COLUMNS, 1):
        letter = get_column_letter(index)
        ws.column_dimensions[letter].width = spec.width
        cell = ws.cell(HEADER_ROW, index, spec.header)
        _copy_style(template_ws["I10"], cell)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        header_font = copy(template_ws["I10"].font)
        header_font.sz = max(8, float(header_font.sz or 8))
        header_font.bold = True
        cell.font = header_font
    ws.row_dimensions[HEADER_ROW].height = max(72, template_ws.row_dimensions[HEADER_ROW].height or 72)

    _stripped = []

    def _scrubbed(value, index, row, log):
        """patch93: remove any contact detail before the cell is written."""
        if index not in SCRUB_COLS:
            return value
        clean, hits = strip_contacts(value)
        for kind, hit in hits:
            log.append(f"{get_column_letter(index)}{row} {kind}: {hit}")
        return clean

    image_dir = output_path.parent / f"{output_path.stem}_images"
    for offset, fixture in enumerate(result.fixtures):
        row = FIRST_DATA_ROW + offset
        flat = fixture.flat_values()
        estimated_lines = 1
        for spec in SHEET_COLUMNS:
            value = flat.get(spec.key)
            if isinstance(value, str) and value:
                estimated_lines = max(estimated_lines, value.count("\n") + 1, int(len(value) / max(10, spec.width * 0.8)) + 1)
        # Excel's maximum row height is 409.5 points. Use nearly all of it so
        # wrapped descriptions/notes remain visible instead of being clipped.
        ws.row_dimensions[row].height = min(408, max(90 if fixture.image_path else 54, estimated_lines * 14 + 20))
        for index, spec in enumerate(SHEET_COLUMNS, 1):
            cell = ws.cell(row, index)
            _copy_style(_data_style_source(template_ws, spec.key), cell)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            body_font = copy(cell.font)
            body_font.sz = 9
            body_font.bold = False
            cell.font = body_font
            cell.protection = Protection(locked=True)
            if spec.key == "total":
                cell.value = _total_formula(row)
                cell.number_format = '$#,##0.00'
            elif spec.key == "unit_total":
                cell.value = _unit_total_formula(row)
                cell.number_format = '$#,##0.00'
            elif spec.key in ALWAYS_BLANK_KEYS:
                cell.value = None
            elif spec.key == "image":
                cell.value = None
            elif spec.key in CANONICAL_CASE_KEYS:
                cell.value = _excel_literal(
                    _scrubbed(flat.get(spec.key), index, row, _stripped))
            else:
                cell.value = _excel_literal(
                    _scrubbed(uppercase_export(flat.get(spec.key)), index, row, _stripped))
            if spec.key == "quantity":
                cell.number_format = '"LAMP QUANTITY "0' if _uses_lamp_quantity_fallback(fixture) else "0"
            elif spec.kind == "currency":
                cell.number_format = '$#,##0.00'
            if spec.key in EDITABLE_KEYS:
                cell.protection = Protection(locked=False)
                cell.fill = PatternFill("solid", fgColor=EDITABLE_YELLOW)
            if spec.key == "remarks":
                remarks_font = copy(cell.font)
                remarks_font.color = "FF0000"
                cell.font = remarks_font
        if fixture.image_path and Path(fixture.image_path).exists():
            ready = workbook_ready_image(fixture.image_path, image_dir / f"fixture_{offset + 1:03d}.jpg")
            image = XLImage(str(ready))
            image.width, image.height = 150, 92
            image.anchor = f"A{row}"
            ws.add_image(image)

    last_data_row = FIRST_DATA_ROW + len(result.fixtures) - 1
    totals_row = last_data_row + 1
    ws.row_dimensions[totals_row].height = 26
    label_col, total_col = COL["tooling_cost"], COL["total"]
    t = get_column_letter(total_col)
    ws.cell(totals_row, label_col, "TOTAL")
    ws.cell(totals_row, label_col).font = Font(bold=True)
    ws.cell(totals_row, total_col, f'=IF(COUNT({t}{FIRST_DATA_ROW}:{t}{last_data_row})=0,"",SUM({t}{FIRST_DATA_ROW}:{t}{last_data_row}))' if result.fixtures else None)
    ws.cell(totals_row, total_col).font = Font(bold=True)
    ws.cell(totals_row, total_col).number_format = '$#,##0.00'
    for col in range(1, LAST_COL + 1):
        ws.cell(totals_row, col).protection = Protection(locked=True)

    # Keep the template's terms in the same worksheet so generated workbooks
    # never add a second tab. A manual page break keeps the terms together when
    # printed without changing the item-row column contract.
    terms_start = totals_row + 3
    terms_end = _copy_terms(template_ws, ws, terms_start)
    for row in range(terms_start, terms_end + 1):
        if row <= terms_start + 1:
            ws.row_dimensions[row].height = max(165, ws.row_dimensions[row].height or 0)
        for col in range(1, 12):
            cell = ws.cell(row, col)
            alignment = copy(cell.alignment)
            alignment.wrap_text = True
            alignment.vertical = "top"
            cell.alignment = alignment
            font = copy(cell.font)
            font.sz = max(8, float(font.sz or 8))
            cell.font = font
    ws.row_breaks.append(Break(id=terms_start - 1))
    ws.freeze_panes = "B11"
    ws.print_title_rows = "$9:$10"
    ws.print_area = f"$A$1:${LAST_LETTER}${terms_end}"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_TABLOID
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.pageSetUpPr.autoPageBreaks = False
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_setup.scale = None
    ws.page_margins.left = 0.2
    ws.page_margins.right = 0.2
    ws.page_margins.top = 0.35
    ws.page_margins.bottom = 0.35
    ws.protection.sheet = True
    ws.protection.enable()

    # patch93: the strip above is the cure; this is the proof. Only the
    # extracted data rows are scanned -- the template's own header and terms
    # text is Bloom's own and belongs there.
    _residue = []
    for _row in range(FIRST_DATA_ROW, last_data_row + 1):
        for _col in range(1, LAST_COL + 1):
            _val = ws.cell(_row, _col).value
            if not isinstance(_val, str) or _val.startswith(("=", "'=")):
                continue
            for _kind, _hit in strip_contacts(_val)[1]:
                _residue.append(
                    f"{get_column_letter(_col)}{_row} {_kind}: {_hit}")
    if _residue:
        raise ContactLeak(
            f"{output_path}: contact details present in the finished sheet - "
            + "; ".join(_residue[:8]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    _report = verify_factory_workbook(output_path, len(result.fixtures))
    _report["contacts_stripped"] = _stripped
    return _report


def verify_factory_workbook(path: str | Path, expected_fixtures: int) -> dict[str, object]:
    wb = openpyxl.load_workbook(path, data_only=False)
    ws = wb.active
    problems: list[str] = []
    if len(wb.worksheets) != 1:
        problems.append("factory output must contain exactly one worksheet")
    if ws.max_column != FACTORY_COLUMN_COUNT:
        problems.append(f"factory output must contain exactly {LAST_COL} columns (A:{LAST_LETTER})")
    headers = [ws.cell(HEADER_ROW, index).value for index in range(1, LAST_COL + 1)]
    expected_headers = [column.header for column in SHEET_COLUMNS]
    if headers != expected_headers:
        problems.append(f"{LAST_COL}-column header contract does not match")
    last_data_row = FIRST_DATA_ROW + expected_fixtures - 1
    for row in range(FIRST_DATA_ROW, last_data_row + 1):
        quantity = ws.cell(row, COL["quantity"]).value
        if quantity is not None and (isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0):
            problems.append(f"quantity must be a positive integer or blank at {get_column_letter(COL['quantity'])}{row}")
        for column in range(1, FACTORY_COLUMN_COUNT + 1):
            expected_locked = column not in EDITABLE_COLS
            if ws.cell(row, column).protection.locked != expected_locked:
                problems.append(f"incorrect cell protection at {get_column_letter(column)}{row}")
        remarks_color = ws.cell(row, COL["remarks"]).font.color
        if remarks_color is None or remarks_color.type != "rgb" or remarks_color.rgb[-6:] != "FF0000":
            problems.append(f"remarks must use red font at {get_column_letter(COL['remarks'])}{row}")
        for key in ("blg_number", *EDITABLE_KEYS):
            if ws.cell(row, COL[key]).value is not None:
                problems.append(f"{key} must ship blank at row {row}")
        if ws.cell(row, COL["total"]).value != _total_formula(row):
            problems.append(f"bad total formula at {get_column_letter(COL['total'])}{row}")
        if ws.cell(row, COL["unit_total"]).value != _unit_total_formula(row):
            problems.append(f"bad unit total formula at {get_column_letter(COL['unit_total'])}{row}")
    if ws.page_setup.fitToWidth != 1 or ws.page_setup.fitToHeight != 0:
        problems.append("print pagination must be one page wide and unlimited pages tall")
    if ws.page_setup.scale is not None:
        problems.append("forced print scale must be disabled")
    if not ws.protection.sheet:
        problems.append("sheet protection disabled")
    if any(cell.comment for cells in ws.iter_rows() for cell in cells):
        problems.append("cell comments present; the factory sheet must carry no notes")
    for column in (EDITABLE_COLS if expected_fixtures else ()):
        if ws.cell(FIRST_DATA_ROW, column).protection.locked:
            problems.append(f"editable factory column {get_column_letter(column)} is locked")
    # patch93: an empty sheet used to pass, because every per-row check above
    # sits inside an empty range when expected_fixtures is 0.
    if expected_fixtures <= 0:
        problems.append("factory sheet has no fixture rows; nothing was verified")
    for row in range(FIRST_DATA_ROW, FIRST_DATA_ROW + max(0, expected_fixtures)):
        for column in range(1, FACTORY_COLUMN_COUNT + 1):
            value = ws.cell(row, column).value
            if not isinstance(value, str) or value.startswith(("=", "'=")):
                continue
            for kind, hit in strip_contacts(value)[1]:
                problems.append(
                    f"contact detail ({kind}) at "
                    f"{get_column_letter(column)}{row}: {hit}")
    return {
        "path": str(path),
        "fixtures": expected_fixtures,
        "images": len(ws._images),
        "print_area": str(ws.print_area),
        "ok": not problems,
        "problems": problems,
    }
