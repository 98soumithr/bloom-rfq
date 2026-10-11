"""Third-party code vendored verbatim from the live extraction service.

`bloom_rfq/` and `templates/` are byte-identical copies (see PROVENANCE.md5). Never edit
them; wrap them instead (rfq_console/sheetbuild.py). Only the workbook side is used here
(schema, contract, workbook, assets, normalize); the extraction pipeline itself is not
imported, so pdfplumber / tesseract are not needed by the orchestrator.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent
TEMPLATE = VENDOR_DIR / "templates" / "Larger_line item sheet for factory that bloom made.xlsx"
PROVENANCE = VENDOR_DIR / "PROVENANCE.md5"


def provenance() -> dict[str, str]:
    """{relative path: expected md5} from PROVENANCE.md5."""
    out: dict[str, str] = {}
    for line in PROVENANCE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        md5, rel = line.split("  ", 1)
        out[rel] = md5
    return out


def verify_provenance() -> list[str]:
    """Files whose bytes no longer match the recorded md5 (empty list = untouched)."""
    bad = []
    for rel, md5 in provenance().items():
        p = VENDOR_DIR / rel
        if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest() != md5:
            bad.append(rel)
    return bad
