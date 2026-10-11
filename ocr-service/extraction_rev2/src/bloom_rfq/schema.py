from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .contract import COLUMNS, EXTRACTED_KEYS


class Status(StrEnum):
    CONFIRMED = "confirmed"
    AMBIGUOUS = "ambiguous"
    DEFERRED = "deferred"
    ABSENT = "absent"
    CONFLICT = "conflict"


@dataclass
class Evidence:
    field: str
    raw: str | None
    page: int
    bbox: tuple[float, float, float, float] | None = None
    source: str = "native_text"
    confidence: float = 0.0
    label: str | None = None
    model: str | None = None


@dataclass
class FieldValue:
    value: str | int | None = None
    raw: str | None = None
    status: Status = Status.ABSENT
    confidence: float = 0.0
    evidence: list[Evidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add(self, evidence: Evidence) -> None:
        self.evidence.append(evidence)


@dataclass
class FixtureRecord:
    fixture_id: str
    pages: list[int]
    fields: dict[str, FieldValue] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    image_path: str | None = None

    def __post_init__(self) -> None:
        for key in EXTRACTED_KEYS:
            self.fields.setdefault(key, FieldValue())

    def set_field(
        self,
        key: str,
        value: str | int | None,
        *,
        raw: str | None,
        status: Status,
        confidence: float,
        evidence: list[Evidence] | None = None,
        warnings: list[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        current = self.fields.setdefault(key, FieldValue())
        if current.value is not None and not overwrite:
            if value is not None and str(current.value).strip().upper() != str(value).strip().upper():
                current.status = Status.CONFLICT
                current.warnings.append(f"conflicting candidate: {value}")
                current.evidence.extend(evidence or [])
            return
        current.value = value
        current.raw = raw
        current.status = status
        current.confidence = confidence
        current.evidence.extend(evidence or [])
        current.warnings.extend(warnings or [])

    def flat_values(self) -> dict[str, Any]:
        values = {key: field.value for key, field in self.fields.items()}
        values.update(
            {
                "image": self.image_path,
                "blg_number": None,
                "remarks": None,
                "unit_cost": None,
                "tooling_cost": None,
                "total": None,
            }
        )
        return {column.key: values.get(column.key) for column in COLUMNS}


@dataclass
class PageData:
    number: int
    width: float
    height: float
    text: str
    words: list[dict[str, Any]]
    text_source: str
    health: float
    image_path: str | None = None
    page_role: str = "unknown"
    fixture_codes: list[str] = field(default_factory=list)
    supplemental_ocr: dict[str, str] = field(default_factory=dict)
    unlimited_ocr_text: str | None = None
    dimension_callouts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ExtractionResult:
    source_pdf: str
    pages: list[PageData]
    fixtures: list[FixtureRecord]
    warnings: list[str] = field(default_factory=list)
    project_name: str | None = None
    model_backend: str = "rules"
    version: str = "9.4.0"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_contract"] = [column.__dict__.copy() for column in COLUMNS]
        payload["output_rows"] = [fixture.flat_values() for fixture in self.fixtures]
        return payload

    @property
    def source_name(self) -> str:
        return Path(self.source_pdf).name
