from __future__ import annotations

import re

from .contract import EXTRACTED_KEYS
from .schema import ExtractionResult, FixtureRecord, Status
from .roster import normalize_code


MATERIAL_SURFACE_ONLY = re.compile(r"(?i)^(?:MATTE|SATIN|BRUSHED|POLISHED|PAINTED|PLATED|ANTIQUE|BLACK|WHITE|GOLD|SILVER|PATINA)\b")


def validate_fixture(record: FixtureRecord, *, minimum_confidence: float = 0.58) -> list[str]:
    issues: list[str] = list(record.flags)
    for key in EXTRACTED_KEYS:
        field = record.fields[key]
        if field.status == Status.AMBIGUOUS:
            issues.append(f"{key}: ambiguous evidence")
        if field.status == Status.CONFLICT:
            issues.append(f"{key}: conflicting evidence")
        if field.value is not None and field.confidence < minimum_confidence:
            issues.append(f"{key}: low confidence {field.confidence:.2f}")
    material = str(record.fields["material"].value or "")
    finish = str(record.fields["finish"].value or "")
    if material and MATERIAL_SURFACE_ONLY.search(material):
        issues.append("material appears to contain only a surface treatment")
    if material and finish and material.upper() == finish.upper():
        issues.append("material and finish are identical")
    qty = record.fields["quantity"]
    if qty.status == Status.AMBIGUOUS:
        issues.append("quantity is ambiguous")
    if qty.value is not None and (not isinstance(qty.value, int) or qty.value <= 0):
        issues.append("quantity must be a positive integer")
    intentional_lamp_fallback = any(evidence.label == "lamp quantity fallback" for evidence in qty.evidence)
    if qty.raw and re.search(r"(?i)LAMP\s*(?:QTY|QUANTITY)", qty.raw):
        issues.append("fixture quantity may be lamp quantity")
    if not record.fields["spec_number"].value:
        issues.append("spec number absent")
    for key in ("fixture_type", "description", "quantity"):
        field = record.fields[key]
        if field.value is None:
            if key == "quantity" and field.status == Status.DEFERRED:
                issues.append("quantity: TO BE CONFIRMED from source quantity schedule")
            else:
                issues.append(f"{key}: required output value absent")
    populated = sum(record.fields[key].value not in {None, ""} for key in EXTRACTED_KEYS)
    if populated < 4:
        issues.append(f"insufficient extraction: only {populated} extracted fields populated")
    length_limits = {
        "material": 240,
        "finish": 300,
        "dimensions_spec": 300,
        "dimensions_drawing": 300,
        "shade": 300,
        "switch_type": 220,
        "cord_color": 120,
        "mounting": 220,
    }
    for key, limit in length_limits.items():
        value = record.fields[key].value
        if isinstance(value, str) and len(value) > limit:
            issues.append(f"{key}: probable cross-column contamination ({len(value)} characters)")
    contamination_patterns = {
        "description": r"(?i)\b(?:PRIOR TO (?:FABRICATION|ORDER)|SUBMITTED (?:FOR|TO)|SHOP DRAWINGS?|PROTOTYPE SAMPLE)\b",
        "dimensions_spec": r"(?i)\b(?:BASE MATERIAL\s*/\s*COLOR|JOB\s*#|INTEGRATED LED PANEL|METAL FINISH)\b",
        "shade": r"(?i)\b(?:DIMMER|ORDER\.?\s+STOCK|\d{2,4}\s*ROOMS|SHADE FABRIC\s+G?O)\b",
        "lamping": r"(?i)\b(?:SHOP DRAWINGS?|PROTOTYPE SAMPLE|SUBMITTED FOR APPROVAL|PRIOR TO FABRICATION)\b|BULB QUANTITY\s*:\s*[][|}]",
    }
    for key, pattern in contamination_patterns.items():
        value = record.fields[key].value
        if isinstance(value, str) and re.search(pattern, value):
            issues.append(f"{key}: probable cross-column/OCR contamination")
    mounting = str(record.fields["mounting"].value or "")
    if re.search(r"(?i)PLUG[ -]?IN", mounting) and not record.fields["switch_type"].value:
        issues.append("switch: portable fixture switch not extracted")
    record.flags = sorted(set(record.flags + issues))
    return issues


def validate_result(result: ExtractionResult, *, minimum_confidence: float = 0.58) -> dict[str, object]:
    fixture_issues = {fixture.fixture_id: validate_fixture(fixture, minimum_confidence=minimum_confidence) for fixture in result.fixtures}
    fixture_issues = {key: value for key, value in fixture_issues.items() if value}
    pipeline_warnings = list(result.warnings)
    if not result.fixtures:
        pipeline_warnings.append("no fixtures extracted")
    for page in result.pages:
        if "failed:" in page.text_source or "no reliable text" in page.text_source:
            pipeline_warnings.append(f"page {page.number}: {page.text_source}")
    expected_codes: list[str] = []
    for page in result.pages:
        if page.page_role != "schedule":
            continue
        for code in page.fixture_codes:
            normalized = normalize_code(code)
            if normalized not in expected_codes:
                expected_codes.append(normalized)
    actual_codes = {normalize_code(fixture.fixture_id) for fixture in result.fixtures}
    missing_codes = [code for code in expected_codes if code not in actual_codes]
    if missing_codes:
        pipeline_warnings.append(f"roster incomplete: missing fixture(s) {', '.join(missing_codes)}")

    pages_by_number = {page.number: page for page in result.pages}
    for fixture in result.fixtures:
        fixture_code = normalize_code(fixture.fixture_id)
        foreign_codes = sorted({
            normalize_code(code)
            for number in fixture.pages
            if number in pages_by_number
            if pages_by_number[number].page_role != "schedule"
            for code in pages_by_number[number].fixture_codes
            if normalize_code(code) in set(expected_codes) and normalize_code(code) != fixture_code
        })
        if foreign_codes:
            issue = f"page grouping includes other fixture(s): {', '.join(foreign_codes)}"
            fixture_issues.setdefault(fixture.fixture_id, []).append(issue)
    return {
        "source": result.source_pdf,
        "fixture_count": len(result.fixtures),
        "review_required": bool(fixture_issues or pipeline_warnings),
        "fixture_issues": fixture_issues,
        "pipeline_warnings": pipeline_warnings,
    }
