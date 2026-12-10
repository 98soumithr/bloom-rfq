from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnSpec:
    key: str
    header: str
    source: str
    kind: str = "text"
    always_blank: bool = False
    width: float = 16.0
    # False = the pipeline still extracts this field, but it is not written as
    # a column on the factory sheet. Bloom dropped DIMENSIONS (DRAWING) from
    # the sheet on 31 Oct 2026; the value still feeds the dimensions text and
    # the internal review workbook.
    in_sheet: bool = True


# Column order, headers and widths are read from Bloom's own template
# (Bloom_Factory_Cost_Sheet_BLANK.xlsx, 31 Oct 2026) rather than from the
# covering email, which abbreviated several headers.
COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("image", "PHOTO / DRAWING", "extracted", "image", width=25),
    ColumnSpec("fixture_type", "FIXTURE TYPE", "spec", width=18),
    ColumnSpec("spec_number", "SPEC. #", "spec", width=12),
    ColumnSpec("blg_number", "BLG #", "none", always_blank=True, width=10),
    ColumnSpec("description", "DETAILED DESCRIPTION OF FIXTURE", "spec", width=38),
    ColumnSpec("material", "MATERIAL: BASE METAL TYPE", "spec", width=22),
    ColumnSpec("finish", "FINISH: PLATED/PAINTED/PVD", "spec", width=22),
    ColumnSpec("lamping", "LAMPING: INTEGRATED STRIP LIGHT OR MODULE OR SOCKET, QTY.", "spec", width=24),
    ColumnSpec("dimmable", "DIMMABLE OR NON DIMMING", "spec", width=14),
    ColumnSpec("dimensions_spec", "OVERALL DIMENSIONS AND COMPONENT DIMENSIONS", "spec", width=27),
    ColumnSpec("shade", "LAMPSHADE: STYLE / MATERIAL / DIMS", "spec", width=22),
    ColumnSpec("switch_type", "SWITCH TYPE ON/OFF OR ROTARY DIMMER", "spec", width=14),
    ColumnSpec("ul_etl", "UL/ETL DRY OR DAMP", "spec", width=14),
    ColumnSpec("cul_cetl", "cUL/cETL DRY OR DAMP", "spec", width=14),
    ColumnSpec("cord_color", "CORD COLOR", "spec", width=13),
    ColumnSpec("mounting", "MOUNTING", "spec", width=16),
    ColumnSpec("notes", "NOTES", "spec", width=34),
    ColumnSpec("quantity", "QUANTITY", "spec", "integer", width=12),
    ColumnSpec("unit_cost", "UNIT COST", "factory", "currency", always_blank=True, width=13),
    ColumnSpec("tooling_cost", "TOOLING FEE", "factory", "currency", always_blank=True, width=13),
    ColumnSpec("total", "TOTAL COST INC. TOOLING FEE", "formula", "formula", width=16),
    ColumnSpec("unit_total", "UNIT COST INC. TOOLING FEE", "formula", "formula", width=16),
    ColumnSpec("mr_qty", "MR QTY", "factory", "integer", always_blank=True, width=10),
    ColumnSpec("model_room_cost", "MODEL ROOM COST", "factory", "currency", always_blank=True, width=14),
    ColumnSpec("remarks", "VENDOR REMARKS", "none", always_blank=True, width=20),
    # Extracted and still used, but no longer a column on the factory sheet.
    ColumnSpec("dimensions_drawing", "DIMENSIONS (DRAWING)", "drawing", width=23, in_sheet=False),
)

# What actually gets written to the factory sheet, in order: A:Y.
SHEET_COLUMNS: tuple[ColumnSpec, ...] = tuple(c for c in COLUMNS if c.in_sheet)

COLUMN_KEYS = tuple(c.key for c in COLUMNS)
FACTORY_COLUMN_COUNT = 25
if len(SHEET_COLUMNS) != FACTORY_COLUMN_COUNT:
    raise RuntimeError(
        "Factory sheet requires exactly %d columns (A:Y), found %d"
        % (FACTORY_COLUMN_COUNT, len(SHEET_COLUMNS))
    )
if len(set(COLUMN_KEYS)) != len(COLUMN_KEYS):
    raise RuntimeError("Factory sheet column keys must be distinct")

EXTRACTED_KEYS = tuple(
    c.key for c in COLUMNS if not c.always_blank and c.kind not in {"formula", "image"}
)
ALWAYS_BLANK_KEYS = frozenset(c.key for c in COLUMNS if c.always_blank)


def contract_as_dicts() -> list[dict[str, object]]:
    return [c.__dict__.copy() for c in COLUMNS]
