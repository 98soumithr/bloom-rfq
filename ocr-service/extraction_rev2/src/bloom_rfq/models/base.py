from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ModelField:
    text: str | None
    bbox: tuple[float, float, float, float] | None = None
    confidence: float = 0.0


@dataclass
class ModelPageResult:
    page_role: str = "unknown"
    fixture_code: str | None = None
    fields: dict[str, ModelField] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class VisionBackend(Protocol):
    name: str

    def analyze(self, image_path: str, *, known_fixture: str | None = None) -> ModelPageResult:
        ...


class NullBackend:
    name = "rules"

    def analyze(self, image_path: str, *, known_fixture: str | None = None) -> ModelPageResult:
        return ModelPageResult(fixture_code=known_fixture)

