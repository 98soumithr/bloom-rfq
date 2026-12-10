from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .contract import COLUMNS

# Quantity's position in the review workbook, derived rather than hard-coded:
# the old literal 15 silently pointed at a different column whenever the
# contract was reordered.
QTY_COL = next(index for index, column in enumerate(COLUMNS, 1) if column.key == "quantity")
from .schema import ExtractionResult, FixtureRecord, Status


HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
def _excel_literal(value):
    if isinstance(value, str) and value.startswith("="):
        return "'" + value
    return value


def _review_value(fixture: FixtureRecord, key: str, value):
    """Expose non-numeric quantity decisions in the human review workbook."""
    if key == "quantity" and value is None and fixture.fields[key].status == Status.DEFERRED:
        return "TO BE CONFIRMED"
    return value


def _uses_lamp_quantity_fallback(fixture: FixtureRecord) -> bool:
    return any(evidence.label == "lamp quantity fallback" for evidence in fixture.fields["quantity"].evidence)


def write_review_workbook(result: ExtractionResult, validation: dict[str, object], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    items = wb.active
    items.title = f"ITEMS - {len(COLUMNS)} FIELDS"
    headers = [column.header for column in COLUMNS]
    items.append(headers)
    for cell in items[1]:
        cell.fill, cell.font = HEADER_FILL, Font(color="FFFFFF", bold=True)
    for fixture in result.fixtures:
        output = fixture.flat_values()
        values = [
            None if column.key == "image" else _excel_literal(_review_value(fixture, column.key, output[column.key]))
            for column in COLUMNS
        ]
        items.append(values)
        row = items.max_row
        if fixture.image_path and Path(fixture.image_path).exists():
            image = XLImage(str(fixture.image_path))
            image.width, image.height = 150, 92
            image.anchor = f"A{row}"
            items.add_image(image)
        quantity = fixture.fields["quantity"]
        if quantity.value is not None and _uses_lamp_quantity_fallback(fixture):
            # Keep an actual number for formulas/sorting while displaying the
            # source meaning requested by the user.
            items.cell(row, QTY_COL).number_format = '"LAMP QUANTITY "0'
        if quantity.evidence and quantity.warnings:
            evidence = quantity.evidence[0]
            comment_text = (
                f"Page {evidence.page} - {evidence.raw or quantity.raw}\n"
                f"Warning: {' | '.join(quantity.warnings)}"
            )
            items.cell(row, QTY_COL).comment = Comment(comment_text, "Bloom RFQ")
        estimated_lines = 1
        for column, value in zip(COLUMNS, values):
            if isinstance(value, str) and value:
                estimated_lines = max(
                    estimated_lines,
                    value.count("\n") + 1,
                    int(len(value) / max(10, column.width * 0.8)) + 1,
                )
        items.row_dimensions[row].height = min(408, max(76 if fixture.image_path else 54, estimated_lines * 10 + 16))
    items.freeze_panes = "A2"
    items.auto_filter.ref = items.dimensions
    for index, column in enumerate(COLUMNS, 1):
        width = 18 if column.key == "quantity" else min(42, max(10, column.width))
        items.column_dimensions[get_column_letter(index)].width = width
    for row in items.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    # The delivered workbook intentionally contains one visible sheet only.
    # QC, evidence, source pages, model provenance, and validation warnings are
    # retained in the adjacent extraction JSON instead of creating extra tabs.
    wb.save(path)
    return path
