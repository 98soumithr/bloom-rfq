"""
Bloom RFQ -> factory line-item sheet writer.

Template-copy strategy: never rebuild the workbook. We copy the real Bloom
factory sheet and write into it, so the bilingual terms block, the embedded
logo, landscape/fitToPage print setup, column widths and row heights survive
untouched.

Template facts (measured, not assumed):
  row 10          headers A..S
  row 11          Table4 header row, holds Column1..Column5 in M..Q
  rows 12..52     41 item rows, height 163.15
  row 53          totals row of Table4: M53=SUM(M12:M52), P53=SUM(P12:P52)
  rows 54..55     bilingual factory terms block
  print area      A1:S56, landscape, fitToPage
  M,N             formula columns (orange, locked)
  O,P,Q           Bloom internal margin block (yellow, locked, O hidden)
  R               MODEL ROOM COST
  S               REMARKS
  Table4          ref M11:Q53, autofilter M11:Q52, totals row present
"""

from __future__ import annotations

import shutil
from copy import copy
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import openpyxl
from openpyxl.styles import Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import TableFormula
from openpyxl.worksheet.worksheet import Worksheet

# ---------------------------------------------------------------------------
# Template geometry
# ---------------------------------------------------------------------------

SHEET_NAME = "Sheet1"
HEADER_ROW = 10
TABLE_HEADER_ROW = 11
FIRST_ITEM_ROW = 12
LAST_ITEM_ROW_IN_TEMPLATE = 52
TEMPLATE_CAPACITY = LAST_ITEM_ROW_IN_TEMPLATE - FIRST_ITEM_ROW + 1  # 41
TOTALS_ROW_IN_TEMPLATE = 53
ITEM_ROW_HEIGHT = 163.15
TABLE_NAME = "Table4"

CELL_PROJECT_NAME = "G5"
CELL_DATE = "J9"

# Six Build Spec v2 columns have no home in Bloom's template. SPEC25 inserts
# them; TEMPLATE19 leaves the template's own geometry alone. Both are real
# layouts, selected per run.
SPEC_INSERTS = (
    # (insert_before_letter, header, width, field)
    ("J", "DIMENSIONS (DRAWING)", 26.0, "dimensions_drawing"),
    ("J", "SHADE: STYLE / MATERIAL / DIMS", 26.0, "shade"),
    ("J", "SWITCH TYPE", 14.0, "switch_type"),
    ("J", "CORD COLOR", 12.0, "cord_color"),
    ("J", "MOUNTING", 16.0, "mounting"),
)
NOTES_HEADER = "NOTES"
NOTES_WIDTH = 30.0

# Build Spec v2's confirmed 20-column output, in its stated order. Costs sit
# at the far right, AFTER Remarks -- which is v2's ordering, not the
# template's. Two template columns are dropped because v2 does not list them:
# UNIT COST INC. TOOLING USD and MODEL ROOM COST.
SPEC20 = (
    ("A", "PHOTO / DRAWING", "image"),
    ("B", "FIXTURE TYPE", "fixture_type"),
    ("C", "SPEC. #", "spec_number"),
    ("D", "BLG #", "blg_number"),
    ("E", "DETAILED DESCRIPTION OF FIXTURE", "description"),
    ("F", "MATERIAL: BASE METAL TYPE", "material"),
    ("G", "FINISH: PLATED/PAINTED ETC", "finish"),
    ("H", "LAMPING: INTEGRATED OR SOCKET, QTY.", "lamping"),
    ("I", "OVERALL DIMENSIONS AND COMPONENT DIMENSIONS", "dimensions_spec"),
    ("J", "DIMENSIONS (DRAWING)", "dimensions_drawing"),
    ("K", "SHADE: STYLE / MATERIAL / DIMS", "shade"),
    ("L", "SWITCH TYPE", "switch_type"),
    ("M", "CORD COLOR", "cord_color"),
    ("N", "MOUNTING", "mounting"),
    ("O", "QTY.", "quantity"),
    ("P", "NOTES", "notes"),
    ("Q", "REMARKS", "remarks"),
    ("R", "UNIT COST USD", "unit_cost"),
    ("S", "TOOLING COST USD", "tooling_cost"),
    ("T", "TOTAL", "total"),
)
SPEC20_WIDTHS = {
    "J": 26.0, "K": 26.0, "L": 14.0, "M": 12.0, "N": 16.0, "P": 30.0,
    "Q": 25.25, "R": 11.25, "S": 14.0, "T": 17.75,
}

# Field -> column letter, for the 19-column Bloom template as it ships.
COLUMN_MAP: dict[str, str] = {
    "image": "A",            # asset track, left blank in v1
    "fixture_type": "B",
    "spec_number": "C",
    "blg_number": "D",       # structurally empty, never written
    "description": "E",
    "material": "F",
    "finish": "G",
    "lamping": "H",
    "dimensions_spec": "I",
    "quantity": "J",
    "unit_cost": "K",        # factory fills
    "tooling_cost": "L",     # factory fills
    "model_room_cost": "R",  # factory fills
    "remarks": "S",          # structurally empty, factory fills
}

ORPHAN_FIELDS = (
    "dimensions_drawing",
    "shade",
    "switch_type",
    "cord_color",
    "mounting",
    "notes",
)

# Never written by the generator, whatever the payload says.
ALWAYS_EMPTY = ("blg_number", "remarks", "unit_cost", "tooling_cost",
                "model_room_cost", "image")

TEXT_COLUMNS = ("B", "C", "D", "E", "F", "G", "H", "I", "S")
INTERNAL_COLUMNS = ("O", "P", "Q")
EDITABLE_COLUMNS = ("K", "L", "S")  # per Build Spec v2 Part 5


@dataclass(frozen=True)
class Layout:
    """Where every column sits after any structural edits.

    Inserting columns moves every letter to its right, so nothing downstream
    may hardcode a letter. Formulas, protection, print area and the internal
    block are all resolved through a Layout.
    """
    column_map: dict[str, str]
    quantity: str
    unit_cost: str
    tooling: str
    total: str
    unit_inc_tooling: str
    internal: tuple[str, ...]
    model_room: str
    remarks: str
    text_columns: tuple[str, ...]
    last_column: str

    @property
    def editable(self) -> tuple[str, ...]:
        return (self.unit_cost, self.tooling, self.remarks)


TEMPLATE19 = Layout(
    column_map=dict(COLUMN_MAP), quantity="J", unit_cost="K", tooling="L",
    total="M", unit_inc_tooling="N", internal=("O", "P", "Q"),
    model_room="R", remarks="S", text_columns=TEXT_COLUMNS, last_column="S",
)
# After O:Q are deleted for outbound views every column right of N shifts left
# by three, so REMARKS lands in P and MODEL ROOM COST in O.
EDITABLE_COLUMNS_OUTBOUND = ("K", "L", "P")

STRING_FIELDS = (
    "fixture_type", "spec_number", "description", "material", "finish",
    "lamping", "dimensions_spec", "dimensions_drawing", "shade",
    "switch_type", "cord_color", "mounting", "notes",
)


class SheetWriteError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Row capacity
# ---------------------------------------------------------------------------

def _expand_rows(ws: Worksheet, extra: int) -> None:
    """Grow the item block by `extra` rows, keeping Table4 and the totals row
    consistent. openpyxl does not rewrite formulas or table refs on insert, so
    every reference is re-stamped explicitly afterwards."""
    if extra <= 0:
        return

    insert_at = LAST_ITEM_ROW_IN_TEMPLATE + 1  # push the totals row down
    ws.insert_rows(insert_at, amount=extra)
    _shift_merges(ws, insert_at, extra)

    template_row = FIRST_ITEM_ROW
    for offset in range(extra):
        target = insert_at + offset
        ws.row_dimensions[target].height = ITEM_ROW_HEIGHT
        for col in range(1, 20):  # A..S
            letter = get_column_letter(col)
            src = ws[f"{letter}{template_row}"]
            dst = ws[f"{letter}{target}"]
            dst._style = copy(src._style)


def _shift_merges(ws: Worksheet, insert_at: int, extra: int) -> None:
    """Move merged ranges that sit below the insertion point.

    openpyxl's insert_rows moves cell values but leaves merged ranges where
    they were. Left unshifted, the template's terms-block merges (H54:K54,
    C54:E55) hover over what are now item rows and silently absorb writes to
    those cells without raising. This is the failure that must not survive.
    """
    # Shift the range objects in place. unmerge_cells cannot be used here:
    # insert_rows has already relocated the MergedCell placeholders, so
    # unmerging by the old address raises KeyError.
    for rng in ws.merged_cells.ranges:
        if rng.min_row >= insert_at:
            rng.shift(0, extra)


def _assert_writable(ws: Worksheet, first_row: int, last_row: int) -> None:
    """Refuse to write into any item row still covered by a merge."""
    blocked = []
    for rng in ws.merged_cells.ranges:
        if rng.min_row <= last_row and rng.max_row >= first_row:
            blocked.append(str(rng))
    if blocked:
        raise SheetWriteError(
            "item rows overlap merged ranges, writes would be silently "
            f"discarded: {', '.join(sorted(blocked))}")


def _shift_col_merges(ws: Worksheet, insert_at_col: int, count: int) -> None:
    """openpyxl's insert_cols leaves merged ranges behind, exactly as
    insert_rows does. Unshifted, the header merges (F2:I4, K9:L9) end up
    straddling the wrong columns and silently absorb writes."""
    for rng in ws.merged_cells.ranges:
        if rng.min_col >= insert_at_col:
            rng.shift(count, 0)
        elif rng.max_col >= insert_at_col:
            rng.expand(right=count)


def _insert_spec_columns(ws: Worksheet) -> Layout:
    """Insert the six Build Spec v2 columns the template lacks.

    Five go before Quantity (Dimensions-Drawing, Shade, Switch Type, Cord
    Color, Mounting); Notes goes immediately before Remarks, per the v2
    ordering. Everything to the right shifts, so a Layout is returned rather
    than any letter being assumed.
    """
    base = openpyxl.utils.column_index_from_string("J")
    ws.insert_cols(base, amount=len(SPEC_INSERTS))
    _shift_col_merges(ws, base, len(SPEC_INSERTS))

    style_source = "I"
    for offset, (_, header, width, _field) in enumerate(SPEC_INSERTS):
        letter = get_column_letter(base + offset)
        ws.column_dimensions[letter].width = width
        ws[f"{letter}{HEADER_ROW}"] = header
        ws[f"{letter}{HEADER_ROW}"]._style = copy(
            ws[f"{style_source}{HEADER_ROW}"]._style)
        for row in range(FIRST_ITEM_ROW, LAST_ITEM_ROW_IN_TEMPLATE + 1):
            ws[f"{letter}{row}"]._style = copy(ws[f"{style_source}{row}"]._style)

    shift = len(SPEC_INSERTS)

    def moved(letter: str) -> str:
        index = openpyxl.utils.column_index_from_string(letter)
        return get_column_letter(index + shift if index >= base else index)

    # Notes goes immediately before Remarks, which has already moved.
    notes_at = openpyxl.utils.column_index_from_string(moved("S"))
    ws.insert_cols(notes_at, amount=1)
    _shift_col_merges(ws, notes_at, 1)
    notes_letter = get_column_letter(notes_at)
    ws.column_dimensions[notes_letter].width = NOTES_WIDTH
    ws[f"{notes_letter}{HEADER_ROW}"] = NOTES_HEADER
    ws[f"{notes_letter}{HEADER_ROW}"]._style = copy(
        ws[f"{style_source}{HEADER_ROW}"]._style)
    for row in range(FIRST_ITEM_ROW, LAST_ITEM_ROW_IN_TEMPLATE + 1):
        ws[f"{notes_letter}{row}"]._style = copy(ws[f"{style_source}{row}"]._style)

    def final(letter: str) -> str:
        once = moved(letter)
        index = openpyxl.utils.column_index_from_string(once)
        return get_column_letter(index + 1 if index >= notes_at else index)

    column_map = {field: final(letter) for field, letter in COLUMN_MAP.items()}
    for offset, (_, _h, _w, field) in enumerate(SPEC_INSERTS):
        column_map[field] = get_column_letter(base + offset)
    column_map["notes"] = notes_letter

    text_columns = tuple(final(c) for c in TEXT_COLUMNS) + tuple(
        get_column_letter(base + i) for i in range(len(SPEC_INSERTS))
    ) + (notes_letter,)

    return Layout(
        column_map=column_map,
        quantity=final("J"), unit_cost=final("K"), tooling=final("L"),
        total=final("M"), unit_inc_tooling=final("N"),
        internal=tuple(final(c) for c in INTERNAL_COLUMNS),
        model_room=final("R"), remarks=final("S"),
        text_columns=text_columns, last_column=final("S"),
    )


def _build_spec20(ws: Worksheet) -> Layout:
    """Reshape the template into Build Spec v2's confirmed 20 columns.

    Three moves, in this order:
      1. delete N..S  -- unit-cost-inc-tooling, the O-Q margin block, model
         room cost and remarks. v2 lists none of them, and remarks is
         recreated later in its v2 position rather than dragged across.
      2. insert 5 before J  -- Dimensions (Drawing), Shade, Switch Type,
         Cord Color, Mounting.
      3. insert 2 before the cost columns  -- Notes then Remarks, which is
         what puts costs last, per v2's ordering.

    Note this leaves no internal margin block at all, so the 'internal' view
    is identical to 'factory' under spec20. v2 does not define one.
    """
    style_row_source = "I"

    # 1. strip everything v2 does not list
    ws.delete_cols(openpyxl.utils.column_index_from_string("N"), 6)
    if TABLE_NAME in ws.tables:
        del ws.tables[TABLE_NAME]

    # 2. the five spec columns before Quantity
    base = openpyxl.utils.column_index_from_string("J")
    ws.insert_cols(base, amount=5)
    _shift_col_merges(ws, base, 5)

    # 3. Notes and Remarks, ahead of the cost block
    notes_at = openpyxl.utils.column_index_from_string("P")
    ws.insert_cols(notes_at, amount=2)
    _shift_col_merges(ws, notes_at, 2)

    for letter, header, _field in SPEC20:
        ws[f"{letter}{HEADER_ROW}"] = header
        if letter in SPEC20_WIDTHS:
            ws.column_dimensions[letter].width = SPEC20_WIDTHS[letter]
        source_header = ws[f"{style_row_source}{HEADER_ROW}"]
        if ws[f"{letter}{HEADER_ROW}"].fill.start_color.rgb in (None, "00000000"):
            ws[f"{letter}{HEADER_ROW}"]._style = copy(source_header._style)
        for row in range(FIRST_ITEM_ROW, LAST_ITEM_ROW_IN_TEMPLATE + 1):
            cell = ws[f"{letter}{row}"]
            if cell._style == ws[f"ZZ{row}"]._style:  # untouched default
                cell._style = copy(ws[f"{style_row_source}{row}"]._style)

    column_map = {field: letter for letter, _h, field in SPEC20}
    text_columns = tuple(
        letter for letter, _h, field in SPEC20
        if field not in ("image", "quantity", "unit_cost", "tooling_cost",
                         "total")
    )
    return Layout(
        column_map=column_map, quantity="O", unit_cost="R", tooling="S",
        total="T", unit_inc_tooling="", internal=(), model_room="",
        remarks="Q", text_columns=text_columns, last_column="T",
    )


def _restamp_formulas(ws: Worksheet, last_item_row: int, L: Layout) -> None:
    totals_row = last_item_row + 1
    o, p, q = (L.internal + ("", "", ""))[:3]
    for row in range(FIRST_ITEM_ROW, last_item_row + 1):
        qty = ws[f"{L.quantity}{row}"].value
        ws[f"{L.total}{row}"] = (f"=+{L.quantity}{row}*{L.unit_cost}{row}"
                                 f"+{L.tooling}{row}")
        if p:
            ws[f"{p}{row}"] = f"=+{o}{row}*{L.quantity}{row}"
        # Division by quantity: only safe when quantity is a positive number.
        # A null quantity would otherwise ship a #DIV/0! to the factory.
        has_qty = isinstance(qty, (int, float)) and qty
        if L.unit_inc_tooling:
            ws[f"{L.unit_inc_tooling}{row}"] = (
                f"=+{L.total}{row}/{L.quantity}{row}" if has_qty else None)
        if q:
            ws[f"{q}{row}"] = (
                f"=+{o}{row}/{L.unit_inc_tooling}{row}" if has_qty else None)

    ws[f"{L.total}{totals_row}"] = (
        f"=SUM({L.total}{FIRST_ITEM_ROW}:{L.total}{last_item_row})")
    if p:
        ws[f"{p}{totals_row}"] = f"=SUM({p}{FIRST_ITEM_ROW}:{p}{last_item_row})"
    if q:
        ws[f"{q}{totals_row}"] = (
            f"=+{o}{totals_row}/{L.unit_inc_tooling}{totals_row}")


def _retarget_table(ws: Worksheet, last_item_row: int, L: Layout) -> None:
    table = ws.tables.get(TABLE_NAME)
    if table is None:
        return
    totals_row = last_item_row + 1
    o, p, q = L.internal
    first, last = L.total, q
    table.ref = f"{first}{TABLE_HEADER_ROW}:{last}{totals_row}"
    if table.autoFilter is not None:
        table.autoFilter.ref = f"{first}{TABLE_HEADER_ROW}:{last}{last_item_row}"
    for column in table.tableColumns:
        if column.totalsRowFormula is None:
            continue
        if column.name == "Column1":
            column.totalsRowFormula = TableFormula(
                attr_text=f"SUM({L.total}{FIRST_ITEM_ROW}:{L.total}{last_item_row})")
        elif column.name == "Column4":
            column.totalsRowFormula = TableFormula(
                attr_text=f"SUM({p}{FIRST_ITEM_ROW}:{p}{last_item_row})")
        elif column.name == "Column5":
            column.totalsRowFormula = TableFormula(
                attr_text=f"+{o}{totals_row}/{L.unit_inc_tooling}{totals_row}")


def _drop_internal_columns(ws: Worksheet, L: Layout) -> None:
    """Remove the Bloom margin block entirely for outbound views.

    Hiding is not enough: a factory unhides a column in two clicks. Table4
    spans M:Q, so the table definition goes first or the workbook is corrupt.
    """
    if TABLE_NAME in ws.tables:
        del ws.tables[TABLE_NAME]
    first = openpyxl.utils.column_index_from_string(L.internal[0])
    ws.delete_cols(first, len(L.internal))


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _norm_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.upper()  # all-caps applied at write time, never at extraction


def _norm_quantity(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value or None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value else None
    return None


def _write_item(ws: Worksheet, row: int, item: dict[str, Any],
                L: Layout) -> None:
    for field, letter in L.column_map.items():
        if field in ALWAYS_EMPTY:
            continue
        cell = ws[f"{letter}{row}"]
        if field == "quantity":
            cell.value = _norm_quantity(item.get("quantity"))
        else:
            cell.value = _norm_string(item.get(field))
    for letter in L.text_columns:
        ws[f"{letter}{row}"].number_format = "@"


def _clear_unused_rows(ws: Worksheet, first_unused: int, last: int,
                       L: Layout) -> None:
    targets = [c for c in (L.total, L.unit_inc_tooling) if c]
    targets += list(L.internal[1:3])
    for row in range(first_unused, last + 1):
        for letter in targets:
            ws[f"{letter}{row}"] = None


def generate_sheet(
    items: Iterable[dict[str, Any]],
    template_path: str | Path,
    output_path: str | Path,
    *,
    view: str = "factory",
    columns: str = "spec20",
    project_name: str | None = None,
    quote_date: date | None = None,
) -> dict[str, Any]:
    """Populate the Bloom factory sheet. Returns a verification report."""
    items = list(items)
    if not items:
        raise SheetWriteError("no items supplied")
    if view not in ("factory", "client", "internal"):
        raise SheetWriteError(f"unknown view {view!r}")
    if columns not in ("spec20", "spec25", "template19"):
        raise SheetWriteError(f"unknown columns {columns!r}")

    template_path = Path(template_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(template_path, output_path)

    wb = openpyxl.load_workbook(output_path)
    ws = wb[SHEET_NAME]

    # Column edits before row edits: inserting columns is a horizontal shift
    # that must not have to reason about an already-grown item block.
    if columns == "spec20":
        layout = _build_spec20(ws)
    elif columns == "spec25":
        layout = _insert_spec_columns(ws)
    else:
        layout = TEMPLATE19

    extra = max(0, len(items) - TEMPLATE_CAPACITY)
    _expand_rows(ws, extra)
    last_item_row = FIRST_ITEM_ROW + max(len(items), TEMPLATE_CAPACITY) - 1

    if project_name:
        ws[CELL_PROJECT_NAME] = project_name.upper()
    ws[CELL_DATE] = (quote_date or date.today()).isoformat()

    _assert_writable(ws, FIRST_ITEM_ROW, last_item_row)
    for index, item in enumerate(items):
        _write_item(ws, FIRST_ITEM_ROW + index, item, layout)

    _restamp_formulas(ws, last_item_row, layout)
    _retarget_table(ws, last_item_row, layout)
    _clear_unused_rows(ws, FIRST_ITEM_ROW + len(items), last_item_row, layout)

    if view in ("factory", "client") and layout.internal:
        _drop_internal_columns(ws, layout)
        shift = len(layout.internal)
        first_internal = openpyxl.utils.column_index_from_string(
            layout.internal[0])

        def after_drop(letter: str) -> str:
            index = openpyxl.utils.column_index_from_string(letter)
            return get_column_letter(
                index - shift if index > first_internal else index)

        layout = Layout(
            column_map={f: after_drop(c) for f, c in layout.column_map.items()},
            quantity=after_drop(layout.quantity),
            unit_cost=after_drop(layout.unit_cost),
            tooling=after_drop(layout.tooling),
            total=after_drop(layout.total),
            unit_inc_tooling=after_drop(layout.unit_inc_tooling),
            internal=(), model_room=after_drop(layout.model_room),
            remarks=after_drop(layout.remarks),
            text_columns=tuple(after_drop(c) for c in layout.text_columns),
            last_column=after_drop(layout.last_column),
        )

    # Protection: only Remarks, Unit Cost and Tooling Cost editable.
    editable = layout.editable
    for row in range(FIRST_ITEM_ROW, last_item_row + 1):
        for col in range(1, ws.max_column + 1):
            letter = get_column_letter(col)
            cell = ws[f"{letter}{row}"]
            cell.protection = Protection(
                locked=letter not in editable,
                hidden=False,
            )
    ws.protection.sheet = True
    ws.protection.enable()

    # Deleting the internal block leaves empty trailing columns behind, which
    # inflate max_column and can extend a user's selection past the data.
    last_index = openpyxl.utils.column_index_from_string(layout.last_column)
    if ws.max_column > last_index:
        ws.delete_cols(last_index + 1, ws.max_column - last_index)

    ws.print_area = (f"'{SHEET_NAME}'!$A$1:${layout.last_column}"
                     f"${last_item_row + 4}")

    wb.save(output_path)
    report = verify_sheet(output_path, expected_items=len(items), view=view,
                          layout=layout)
    report["columns"] = columns
    return report


# ---------------------------------------------------------------------------
# Verification: reopen and probe, never trust the write
# ---------------------------------------------------------------------------

def verify_sheet(path: str | Path, *, expected_items: int, view: str,
                 layout: Layout) -> dict[str, Any]:
    problems: list[str] = []
    wb = openpyxl.load_workbook(path)
    ws = wb[SHEET_NAME]
    L = layout

    last_item_row = FIRST_ITEM_ROW + max(expected_items, TEMPLATE_CAPACITY) - 1
    totals_row = last_item_row + 1

    blg = L.column_map["blg_number"]
    written = 0
    for row in range(FIRST_ITEM_ROW, FIRST_ITEM_ROW + expected_items):
        if (ws[f"{L.column_map['fixture_type']}{row}"].value
                or ws[f"{L.column_map['description']}{row}"].value):
            written += 1
        for letter in L.text_columns:
            value = ws[f"{letter}{row}"].value
            if isinstance(value, str) and value != value.upper():
                problems.append(f"{letter}{row} not uppercase")
        qty = ws[f"{L.quantity}{row}"].value
        if qty is not None and not isinstance(qty, (int, float)):
            problems.append(f"{L.quantity}{row} quantity is not numeric")
        if ws[f"{blg}{row}"].value is not None:
            problems.append(f"{blg}{row} BLG number must ship empty")
        if ws[f"{L.remarks}{row}"].value is not None:
            problems.append(f"{L.remarks}{row} remarks must ship empty")
        if (qty in (None, 0) and L.unit_inc_tooling
                and ws[f"{L.unit_inc_tooling}{row}"].value is not None):
            problems.append(f"{L.unit_inc_tooling}{row} division formula "
                            f"present with no quantity")

    if written != expected_items:
        problems.append(f"wrote {written} item rows, expected {expected_items}")

    expected_sum = f"=SUM({L.total}{FIRST_ITEM_ROW}:{L.total}{last_item_row})"
    if ws[f"{L.total}{totals_row}"].value != expected_sum:
        problems.append(
            f"totals row {L.total}{totals_row} is "
            f"{ws[f'{L.total}{totals_row}'].value!r}, expected {expected_sum!r}")

    if view in ("factory", "client"):
        if TABLE_NAME in ws.tables:
            problems.append("internal Table4 still present on outbound view")
        if L.internal:
            problems.append("internal columns not dropped on outbound view")
        if str(ws[f"{L.remarks}{HEADER_ROW}"].value or "").strip() != "REMARKS":
            problems.append("remarks column not where expected after shift")
        if L.model_room and ws[f"{L.model_room}{HEADER_ROW}"].value != "MODEL ROOM COST":
            problems.append("model room column not where expected after shift")

    if not ws.protection.sheet:
        problems.append("sheet protection not enabled")
    for letter in L.editable:
        if ws[f"{letter}{FIRST_ITEM_ROW}"].protection.locked:
            problems.append(f"{letter} should be unlocked but is locked")

    if not (ws[f"A{totals_row + 1}"].value or ws["A54"].value):
        problems.append("factory terms block missing")

    return {
        "path": str(path),
        "view": view,
        "items_written": written,
        "last_item_row": last_item_row,
        "totals_row": totals_row,
        "rows_inserted": max(0, expected_items - TEMPLATE_CAPACITY),
        "column_count": ws.max_column,
        "columns_written": sorted(set(L.column_map.values())),
        "protected": bool(ws.protection.sheet),
        "ok": not problems,
        "problems": problems,
    }
