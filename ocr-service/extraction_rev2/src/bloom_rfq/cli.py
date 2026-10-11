from __future__ import annotations
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from . import __version__
from .pipeline import extract, load_config, write_json
from .schema import ExtractionResult
from .workbook import build_factory_workbook

def build_parser():
    parser = argparse.ArgumentParser(description="Local lighting RFQ PDF to 20-column Excel")
    parser.add_argument("--version", action="version", version=f"bloom-rfq {__version__}")
    parser.add_argument("pdf", help="one PDF or a directory of PDFs")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--template", required=True, help="factory Excel template")
    parser.add_argument("--project", help="override the project name read from the PDF header")
    parser.add_argument("--vendor")
    parser.add_argument("--config")
    parser.add_argument("--model", choices=["rules", "off"], default=None)
    parser.add_argument("--ocr", choices=["auto", "tesseract"], default=None)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--keep-work", action="store_true", help="retain local page images for debugging")
    parser.add_argument("--strict-review", action="store_true", help="exit 2 if a saved workbook needs review; default exits 0 when fixtures were exported")
    return parser

def _run_one(args):
    source, output = Path(args.pdf).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    overrides = {"embed_images": not args.no_images}
    if args.model:
        overrides["model_backend"] = args.model
    if args.ocr:
        overrides["ocr_backend"] = args.ocr
    config = load_config(args.config, overrides)
    if not Path(args.template).is_file():
        raise ValueError(f"Template not found: {args.template}")
    work = Path(tempfile.mkdtemp(prefix="rfq-", dir=output))
    try:
        try:
            result, validation = extract(source, work, config=config)
        except Exception as exc:
            result = ExtractionResult(str(source), [], [], warnings=[f"{type(exc).__name__}: {exc}"])
            validation = {"review_required": True, "fixture_count": 0,
                          "fixture_issues": {}, "pipeline_warnings": result.warnings}
        workbook_path = output / f"{source.stem}_FACTORY.xlsx"
        report = build_factory_workbook(result, args.template, workbook_path,
                                       project_name=args.project or result.project_name,
                                       vendor_name=args.vendor,
                                       review_required=bool(validation['review_required']))
        if not report['ok']:
            raise RuntimeError(f"Workbook verification failed: {report['problems']}")
        if not args.keep_work:
            for page in result.pages:
                page.image_path = None
            for fixture in result.fixtures:
                fixture.image_path = None
        write_json(result, validation, output / f"{source.stem}_extraction.json")
        status = 'failed' if not result.fixtures else ('saved_needs_review' if validation['review_required'] else 'saved')
        print(json.dumps({"status": status, "source": str(source), "workbook": str(workbook_path), "validation": validation}, indent=2))
        return 2 if not result.fixtures or (getattr(args, 'strict_review', False) and validation['review_required']) else 0
    finally:
        if not args.keep_work:
            shutil.rmtree(work)
            shutil.rmtree(output / f"{source.stem}_FACTORY_images", ignore_errors=True)

def main():
    args = build_parser().parse_args()
    source = Path(args.pdf)
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == '.pdf') if source.is_dir() else [source]
    if not paths or not all(p.is_file() for p in paths):
        raise SystemExit("No input PDFs found")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise SystemExit("Duplicate PDF names would overwrite outputs; rename the inputs")
    code = 0
    for path in paths:
        args.pdf = str(path)
        code = max(code, _run_one(args))
    raise SystemExit(code)

if __name__ == "__main__":
    main()
