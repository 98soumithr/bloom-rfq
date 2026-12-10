from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .assets import (
    crop_model_image,
    embedded_product_pages,
    extract_embedded_product_image,
    fallback_page_thumbnail,
    select_product_page,
)
from .models.base import ModelPageResult
from .models.document_ocr import parse_backend_chain, supplement_with_document_backups
from .models.qwen import load_backend
from .normalize import normalize_quantity, split_material_finish
from .pdf_ingest import ingest_pdf
from .project_name import extract_project_name
from .roster import build_roster, normalize_code
from .rules import extract_rule_fields, has_dimension_measurement
from .schema import Evidence, ExtractionResult, FixtureRecord, PageData, Status
from .validate import validate_result
from .drawing_fields import extract_drawing_callouts


DEFAULT_CONFIG = {
    "render_dpi": 220,
    "ocr_languages": "eng",
    "minimum_native_text_health": 0.62,
    "ocr_backend": "auto",
    "unlimited_ocr_model": "mlx-community/Unlimited-OCR-4bit",
    "unlimited_ocr_max_tokens": 8192,
    "unlimited_ocr_max_pages_per_fixture": 4,
    "document_ocr_fallbacks": [],
    "document_ocr_endpoints": {},
    "document_ocr_models": {},
    "document_ocr_max_tokens": 4096,
    "document_ocr_max_pages_per_fixture": 2,
    "document_ocr_timeout": 300,
    "document_ocr_api_key": None,
    "model_backend": "rules",
    "mlx_model": "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
    "transformers_model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "model_max_tokens": 900,
    "minimum_export_confidence": 0.58,
    "embed_images": True,
}


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if path:
        config.update(json.loads(Path(path).read_text()))
    config.update(overrides or {})
    return config


def _model_status(value: str | None, confidence: float) -> Status:
    if value is None:
        return Status.ABSENT
    return Status.CONFIRMED if confidence >= 0.7 else Status.AMBIGUOUS


def _claim_supported(page: PageData, text: str) -> bool:
    def tokens(value: str) -> set[str]:
        import re

        return {token for token in re.findall(r"[A-Z0-9]+", value.upper()) if len(token) > 1}

    expected = tokens(text)
    if not expected:
        return False
    observed = tokens(page.text)
    return len(expected & observed) / len(expected) >= 0.65


def _merge_model_page(record: FixtureRecord, page: PageData, model_result: ModelPageResult, assets_dir: Path) -> None:
    if model_result.page_role != "unknown" and page.page_role in {"unknown", "other"}:
        page.page_role = model_result.page_role
    if model_result.fixture_code and normalize_code(model_result.fixture_code) != normalize_code(record.fixture_id):
        record.flags.append(f"model fixture-code disagreement on page {page.number}: {model_result.fixture_code}")
    for key, candidate in model_result.fields.items():
        if key == "product_image":
            if candidate.bbox and candidate.confidence >= 0.55 and not record.image_path:
                record.image_path = crop_model_image(page, candidate.bbox, assets_dir / f"{record.fixture_id.replace('/', '_')}.jpg")
            continue
        if key not in record.fields or not candidate.text:
            continue
        if key == "dimensions_drawing" and (
            page.page_role != "drawing" or not has_dimension_measurement(candidate.text)
        ):
            continue
        if key == "dimensions_spec" and not has_dimension_measurement(candidate.text):
            continue
        evidence = Evidence(
            field=key,
            raw=candidate.text,
            page=page.number,
            bbox=candidate.bbox,
            source="vision_model",
            confidence=candidate.confidence,
            model="qwen",
        )
        supported = _claim_supported(page, candidate.text)
        confidence = candidate.confidence if supported else min(candidate.confidence, 0.5)
        value: str | int | None = candidate.text
        status = _model_status(candidate.text, confidence)
        if key == "quantity":
            value, quantity_status = normalize_quantity(candidate.text)
            status = Status(quantity_status)
            if not supported and status == Status.CONFIRMED:
                value, status = None, Status.AMBIGUOUS
        component_material = key == "material" and bool(
            re.search(r"(?i)\b(?:MATERIAL\s*[12]|BASE MATERIAL|BODY MATERIAL|WD-1 MATERIAL)\b", candidate.text)
        )
        component_finish = key == "finish" and bool(
            re.search(r"(?i)\bMATERIAL\s*[12]\s*(?:\(FINISH\)|FINISH)\b", candidate.text)
        )
        if key in {"material", "finish", "shade", "cord_color"} and not (component_material or component_finish):
            split = split_material_finish(candidate.text)
            routed = split.get(key)
            if routed:
                value = routed
        record.set_field(
            key,
            value,
            raw=candidate.text,
            status=status,
            confidence=confidence,
            evidence=[evidence],
            warnings=[] if supported else ["model claim not corroborated by page text/OCR"],
            overwrite=False,
        )


def extract(
    pdf_path: str | Path,
    output_dir: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> tuple[ExtractionResult, dict[str, object]]:
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {**DEFAULT_CONFIG, **(config or {})}
    if config.get("model_backend") not in {"rules", "off"} or config.get("ocr_backend") not in {"auto", "tesseract"} or config.get("document_ocr_fallbacks"):
        raise ValueError("Private mode permits rules and local Tesseract only; remote and downloading model backends are disabled")
    requested_ocr = str(config.get("ocr_backend", "auto"))
    document_backends = {
        "paddle-vl",
        "paddleocr-vl",
        "glm-ocr",
        "hunyuan-ocr",
        "qwen3-vl",
        "monkey-ocr",
        "unlimited",
    }
    supplemental_chain: list[str] = []
    if requested_ocr in document_backends:
        supplemental_chain.extend(parse_backend_chain([requested_ocr]))
    supplemental_chain.extend(parse_backend_chain(config.get("document_ocr_fallbacks") or []))
    supplemental_chain = list(dict.fromkeys(supplemental_chain))
    pages = ingest_pdf(
        pdf_path,
        output_dir / "work",
        dpi=int(config["render_dpi"]),
        languages=str(config["ocr_languages"]),
        minimum_health=float(config["minimum_native_text_health"]),
        ocr_backend="auto" if requested_ocr in document_backends else requested_ocr,
    )
    roster = build_roster(pages)
    pipeline_warnings: list[str] = []
    if supplemental_chain and roster:
        pipeline_warnings.extend(
            supplement_with_document_backups(
                pages,
                roster,
                chain=supplemental_chain,
                endpoints=dict(config.get("document_ocr_endpoints") or {}),
                model_ids=dict(config.get("document_ocr_models") or {}),
                max_tokens=int(config.get("document_ocr_max_tokens") or 4096),
                max_pages_per_fixture=int(config.get("document_ocr_max_pages_per_fixture") or 2),
                timeout=float(config.get("document_ocr_timeout") or 300),
                api_key=config.get("document_ocr_api_key"),
                unlimited_model=str(config["unlimited_ocr_model"]),
            )
        )
    if not roster:
        result = ExtractionResult(
            str(pdf_path),
            pages,
            [],
            warnings=pipeline_warnings + ["no fixture roster could be established"],
            project_name=extract_project_name(pages, pdf_path),
        )
        return result, validate_result(result)

    backend = load_backend(
        str(config["model_backend"]),
        mlx_model=str(config["mlx_model"]),
        transformers_model=str(config["transformers_model"]),
        max_tokens=int(config["model_max_tokens"]),
    )
    fixtures: list[FixtureRecord] = []
    assets_dir = output_dir / "assets"
    by_page = {page.number: page for page in pages}
    try:
        for fixture_id, page_numbers in roster:
            record = FixtureRecord(fixture_id=fixture_id, pages=page_numbers)
            fixture_pages = [by_page[number] for number in page_numbers]
            extract_rule_fields(record, fixture_pages)
            extract_drawing_callouts(record, fixture_pages)
            if backend.name != "rules":
                for page in fixture_pages:
                    try:
                        model_result = backend.analyze(page.image_path or "", known_fixture=fixture_id)
                        _merge_model_page(record, page, model_result, assets_dir)
                    except Exception as exc:  # pragma: no cover - model/runtime dependent
                        record.flags.append(f"model failure page {page.number}: {exc}")
            if bool(config.get("embed_images", True)) and not record.image_path:
                image_page = select_product_page(fixture_pages)
                image_output = assets_dir / f"{fixture_id.replace('/', '_')}.jpg"
                for candidate_page in embedded_product_pages(fixture_pages):
                    record.image_path = extract_embedded_product_image(pdf_path, candidate_page, image_output)
                    if record.image_path:
                        break
                if not record.image_path:
                    record.flags.append("product image not identified; image cell left blank for review")
            fixtures.append(record)
    finally:
        close = getattr(backend, "close", None)
        if close:
            close()
    result = ExtractionResult(
        source_pdf=str(pdf_path),
        pages=pages,
        fixtures=fixtures,
        model_backend=backend.name,
        warnings=pipeline_warnings + list(getattr(backend, "load_warnings", [])),
        project_name=extract_project_name(pages, pdf_path),
    )
    validation = validate_result(result, minimum_confidence=float(config["minimum_export_confidence"]))
    return result, validation


def write_json(result: ExtractionResult, validation: dict[str, object], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"extraction": result.to_dict(), "validation": validation}, indent=2, default=str))
    return path

# --- extractor switch (rfqx / vision / rules) ----------------------------
# REV2_EXTRACTOR selects the extraction engine. Same (ExtractionResult,
# validation) contract for all three, so rev2_api.py is unchanged.
#   vision -> Claude vision backend (bloom_rfq.vision_extract)
#   rfqx   -> /opt/rfqx text/layout extractor
#   else   -> original rules pipeline
_rules_extract = extract


def extract(pdf_path, work_dir, config=None, **kwargs):  # noqa: F811
    import os
    # A schedule that arrived as a spreadsheet. Dispatched on suffix ahead of
    # the REV2_EXTRACTOR switch: there are no page renders in a workbook, so
    # the vision backend has nothing to read either. See xlsx_ingest.py.
    from pathlib import Path as _Path
    if _Path(str(pdf_path)).suffix.lower() in {".xlsx", ".xlsm"}:
        from bloom_rfq.xlsx_ingest import extract_xlsx
        return extract_xlsx(pdf_path, work_dir, config=config)
    mode = os.environ.get("REV2_EXTRACTOR", "rules").lower()
    if mode == "vision":
        from bloom_rfq.vision_extract import extract as _vision_extract
        return _vision_extract(pdf_path, work_dir, config=config)
    if mode == "rfqx":
        import sys
        if "/opt/rfqx" not in sys.path:
            sys.path.insert(0, "/opt/rfqx")
        from rfqx.rev2_adapter import extract as _rfqx_extract
        return _rfqx_extract(pdf_path, work_dir, config=config)
    return _rules_extract(pdf_path, work_dir, config=config, **kwargs)
# --- end extractor switch ------------------------------------------------
