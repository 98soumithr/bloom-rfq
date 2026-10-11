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


COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("image", "PHOTO / DRAWING", "extracted", "image", width=25),
    ColumnSpec("fixture_type", "FIXTURE TYPE", "spec", width=18),
    ColumnSpec("spec_number", "SPEC. #", "spec", width=12),
    ColumnSpec("blg_number", "BLG #", "none", always_blank=True, width=10),
    ColumnSpec("description", "DETAILED DESCRIPTION OF FIXTURE", "spec", width=38),
    ColumnSpec("material", "MATERIAL: BASE METAL TYPE", "spec", width=22),
    ColumnSpec("finish", "FINISH: PLATED/PAINTED ETC", "spec", width=22),
    ColumnSpec("lamping", "LAMPING: INTEGRATED OR SOCKET, QTY.", "spec", width=24),
    ColumnSpec("dimensions_spec", "OVERALL DIMENSIONS AND COMPONENT DIMENSIONS", "spec", width=27),
    ColumnSpec("dimensions_drawing", "DIMENSIONS (DRAWING)", "drawing", width=23),
    ColumnSpec("shade", "SHADE: STYLE / MATERIAL / DIMS", "spec", width=22),
    ColumnSpec("switch_type", "SWITCH TYPE", "spec", width=14),
    ColumnSpec("cord_color", "CORD COLOR", "spec", width=13),
    ColumnSpec("mounting", "MOUNTING", "spec", width=16),
    ColumnSpec("quantity", "QTY.", "spec", "integer", width=9),
    ColumnSpec("notes", "NOTES", "spec", width=34),
    # Factory-filled; always ships blank. How it gets populated is decided later.
    ColumnSpec("model_room_cost", "MODEL ROOM COST", "factory", "currency", always_blank=True, width=14),
    ColumnSpec("remarks", "REMARKS", "none", always_blank=True, width=20),
    ColumnSpec("unit_cost", "UNIT COST USD", "factory", "currency", always_blank=True, width=13),
    ColumnSpec("tooling_cost", "TOOLING COST USD", "factory", "currency", always_blank=True, width=14),
    ColumnSpec("total", "TOTAL", "formula", "formula", width=16),
)

COLUMN_KEYS = tuple(c.key for c in COLUMNS)
FACTORY_COLUMN_COUNT = 21
if len(COLUMNS) != FACTORY_COLUMN_COUNT or len(set(COLUMN_KEYS)) != FACTORY_COLUMN_COUNT:
    raise RuntimeError("Factory sheet requires exactly 21 distinct columns (A:U)")
EXTRACTED_KEYS = tuple(
    c.key for c in COLUMNS if not c.always_blank and c.kind not in {"formula", "image"}
)
ALWAYS_BLANK_KEYS = frozenset(c.key for c in COLUMNS if c.always_blank)


def contract_as_dicts() -> list[dict[str, object]]:
    return [c.__dict__.copy() for c in COLUMNS]
