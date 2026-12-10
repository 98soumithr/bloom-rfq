"""Factory-sheet building, wrapped around the vendored bloom_rfq code (never modified).

* `fixture_from_review(d)` rebuilds a FixtureRecord from a review-JSON fixture.
* `fixture_from_fields(...)` makes one from body data (body-only RFQs).
* `build(...)` calls the vendored `build_factory_workbook` ONCE; its built-in verify runs
  before Q is touched (the contract says Q ships blank).
* `postprocess(...)` opens the finished file with openpyxl, writes "Yes" into column Q (MODEL
  ROOM COST) of every item row when requested, scrubs redactor-register names from the text
  cells B–P of the item rows, saves, and re-checks the structure. The round trip keeps images,
  the U formula, sheet protection (no password) and the print setup (EXTRACTION_ANALYSIS.md §3).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .vendor import TEMPLATE
from .vendor.bloom_rfq.contract import COLUMNS
from .vendor.bloom_rfq.schema import Evidence, ExtractionResult, FieldValue, FixtureRecord, Status
from .vendor.bloom_rfq.workbook import COL, FIRST_DATA_ROW, build_factory_workbook, verify_factory_workbook

Q_COL = COL["model_room_cost"]          # 17 = Q
QTY_COL = COL["quantity"]               # 15 = O
SCRUB_COLS = range(2, 17)               # B..P
Q_BLANK_PROBLEM = re.compile(r"^model_room_cost must ship blank at row \d+$")
LETTERS = {i: spec.header for i, spec in enumerate(COLUMNS, 1)}


# ---------------------------------------------------------------- fixtures
def _evidence(e: dict) -> Evidence:
    bbox = e.get("bbox")
    return Evidence(field=e.get("field", ""), raw=e.get("raw"), page=int(e.get("page") or 0),
                    bbox=tuple(bbox) if isinstance(bbox, list) else bbox, source=e.get("source", "native_text"),
                    confidence=float(e.get("confidence") or 0.0), label=e.get("label"), model=e.get("model"))


def fixture_from_review(d: dict, image_path: str | None = None) -> FixtureRecord:
    fields = {}
    for key, fv in (d.get("fields") or {}).items():
        try:
            status = Status(fv.get("status") or "absent")
        except ValueError:
            status = Status.ABSENT
        fields[key] = FieldValue(value=fv.get("value"), raw=fv.get("raw"), status=status,
                                 confidence=float(fv.get("confidence") or 0.0),
                                 evidence=[_evidence(e) for e in fv.get("evidence") or [] if isinstance(e, dict)],
                                 warnings=list(fv.get("warnings") or []))
    return FixtureRecord(fixture_id=d.get("fixture_id") or "", pages=list(d.get("pages") or []), fields=fields,
                         flags=list(d.get("flags") or []), image_path=image_path)


def fixture_from_fields(fixture_id: str, values: dict, image_path: str | None = None) -> FixtureRecord:
    fx = FixtureRecord(fixture_id=fixture_id, pages=[1], image_path=image_path)
    for key, value in values.items():
        if key in fx.fields and value not in (None, ""):
            fx.set_field(key, value, raw=str(value), status=Status.CONFIRMED, confidence=1.0,
                         evidence=[Evidence(field=key, raw=str(value), page=0, source="email body", confidence=1.0,
                                            label="email body")])
    return fx


def set_quantity(fx: FixtureRecord, qty: int, raw: str) -> None:
    fx.set_field("quantity", int(qty), raw=raw, status=Status.CONFIRMED, confidence=1.0, overwrite=True,
                 evidence=[Evidence(field="quantity", raw=raw, page=0, source="email body", confidence=1.0,
                                    label="email body quantity")])


def value(fx: FixtureRecord, key: str):
    f = fx.fields.get(key)
    return f.value if f else None


def set_value(fx: FixtureRecord, key: str, val) -> None:
    fx.fields[key].value = val


def put(fx: FixtureRecord, key: str, val) -> None:
    """Overwrite a field with a checked value (tag rename, Claude correction)."""
    fx.set_field(key, val, raw=str(val), status=Status.CONFIRMED, confidence=1.0, overwrite=True)


# ---------------------------------------------------------------- build
def build(fixtures: list[FixtureRecord], out_path: Path, project_name: str) -> dict:
    """One call to the vendored builder. review_required=False keeps the template's vendor-name
    prompt in F1: the review banner would point factories at a JSON they never receive."""
    result = ExtractionResult("combined", [], fixtures)
    report = build_factory_workbook(result, TEMPLATE, out_path, project_name=project_name, review_required=False)
    return dict(report)


# ---------------------------------------------------------------- scrub
LEGAL_SUFFIX = re.compile(r"[\s,]+(?:inc|llc|ltd|co|corp|corporation|company|group|studio|studios|design|designs|"
                          r"associates|partners|pllc|pc|plc|gmbh|llp)\.?$", re.I)
GENERIC = {"hotel", "resort", "design", "studio", "group", "lighting", "project", "the", "and", "inc", "llc",
           "company", "interiors", "architects", "residences", "tower", "suites"}


def name_variants(entity: dict) -> list[str]:
    """Canonical name plus safe variants: '&' <-> 'and', legal suffix dropped, any listed variants/heads.

    Single generic words are never used (they would wipe spec text)."""
    raw = [entity.get("name") or entity.get("canonical") or ""]
    raw += [v for v in entity.get("variants") or [] if isinstance(v, str)]
    raw += [v for v in entity.get("heads") or [] if isinstance(v, str)]
    out: list[str] = []
    for n in raw:
        n = re.sub(r"\s+", " ", n).strip(" ,.")
        if not n:
            continue
        cands = set()
        for base in {n, re.sub(r"\s*&\s*", " and ", n), re.sub(r"\band\b", "&", n, flags=re.I)}:
            cands.add(base)
            short = re.sub(r"(?:\s*(?:&|\band\b))+$", "", LEGAL_SUFFIX.sub("", base), flags=re.I).strip(" ,.")
            # a shortened form must stay multi-word: "Brass Design" must never become "Brass"
            if short and len(short.split()) >= 2:
                cands.add(short)
        for c in cands:
            words = c.split()
            if len(c) < 4:
                continue
            if len(words) == 1 and c.lower() in GENERIC:
                continue
            if c.lower() not in (o.lower() for o in out):
                out.append(c)
    return sorted(out, key=len, reverse=True)


def name_patterns(entities: list[dict]) -> list[tuple[str, re.Pattern]]:
    pats = []
    for e in entities:
        for v in name_variants(e):
            body = r"\s+".join(re.escape(w) for w in v.split())
            pats.append((v, re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])", re.I)))
    return pats


def _tidy(text: str) -> str:
    t = re.sub(r"[ \t]{2,}", " ", text)
    t = re.sub(r"\s*\|\s*(?:\|\s*)+", " | ", t)          # "a |  | b" -> "a | b"
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"^[\s|,;/–-]+|[\s|,;/–-]+$", "", t)       # dangling separators at the ends
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


# Labels whose value identifies the job or a party, never the fixture ("PROJECT NAME: INTERCON TSQ PRODUCT
# NAME: DESK LAMP" -> "PRODUCT NAME: DESK LAMP"). The value runs to the next "Label:" or the end of the line.
PARTY_LABEL = re.compile(r"(?<![A-Za-z])(?:project\s*(?:name|code|no\.?|number|#)|job\s*(?:name|no\.?|number|#)|"
                         r"ship\s*to(?:\s*address)?|client|owner|purchaser|procurement(?:\s*agent)?|designer|"
                         r"architect|prepared\s*(?:by|for)|issued\s*(?:by|to))\s*[:#]"
                         r"[^\n:]*?(?=\s+[A-Za-z][A-Za-z .&/]{0,30}:|\n|$)", re.I)


def scrub_text(text: str, patterns: list[tuple[str, re.Pattern]]) -> tuple[str, list[str]]:
    hits: list[str] = []
    out = text
    for name, pat in patterns:
        if pat.search(out):
            hits.append(name)
            out = pat.sub("", out)
    if PARTY_LABEL.search(out):
        hits.append("project/party label")
        out = PARTY_LABEL.sub("", out)
    return (_tidy(out), hits) if hits else (text, [])


def leak_check(path: Path, n_rows: int, patterns: list[tuple[str, re.Pattern]]) -> list[str]:
    """Every name still present in an item row (B–P) after scrubbing, as 'CELL: name'."""
    import openpyxl
    from openpyxl.utils import get_column_letter

    ws = openpyxl.load_workbook(path).active
    found = []
    for i in range(n_rows):
        r = FIRST_DATA_ROW + i
        for c in SCRUB_COLS:
            v = ws.cell(r, c).value
            if isinstance(v, str):
                found += [f"{get_column_letter(c)}{r}: {name}" for name, pat in patterns if pat.search(v)]
    return found


# ---------------------------------------------------------------- post-process
@dataclass
class PostResult:
    scrubbed: list[dict]
    q_rows: int
    recheck: dict


def postprocess(path: Path, *, n_rows: int, row_codes: list[str], q_yes: bool,
                patterns: list[tuple[str, re.Pattern]], images_before: int) -> PostResult:
    import openpyxl
    from openpyxl.utils import get_column_letter

    wb = openpyxl.load_workbook(path)
    ws = wb.active
    scrubbed: list[dict] = []
    for i in range(n_rows):
        r = FIRST_DATA_ROW + i
        for c in SCRUB_COLS:
            cell = ws.cell(r, c)
            if not isinstance(cell.value, str) or not cell.value:
                continue
            new, hits = scrub_text(cell.value, patterns)
            if hits:
                scrubbed.append({"cell": f"{get_column_letter(c)}{r}", "column": LETTERS.get(c, ""),
                                 "code": row_codes[i] if i < len(row_codes) else "", "names": hits,
                                 "before": cell.value, "after": new})
                cell.value = new or None
        if q_yes:
            ws.cell(r, Q_COL).value = "Yes"
    wb.save(path)
    return PostResult(scrubbed, n_rows if q_yes else 0, recheck(path, n_rows, q_yes, images_before))


def recheck(path: Path, n_rows: int, q_yes: bool, images_before: int) -> dict:
    """Structural re-check after post-processing: the vendored verify minus the Q-blank rule when Q
    was written on purpose, plus Q values, image count and protection."""
    import openpyxl

    rep = verify_factory_workbook(path, n_rows)
    problems = [p for p in rep["problems"] if not (q_yes and Q_BLANK_PROBLEM.match(p))]
    ws = openpyxl.load_workbook(path).active
    for i in range(n_rows):
        r = FIRST_DATA_ROW + i
        q = ws.cell(r, Q_COL).value
        if q_yes and q != "Yes":
            problems.append(f"Q{r} should be 'Yes'")
        if ws.cell(r, Q_COL).protection.locked:
            problems.append(f"Q{r} became locked")
    if rep["images"] != images_before:
        problems.append(f"image count changed from {images_before} to {rep['images']}")
    if ws.protection.password:
        problems.append("sheet protection gained a password")
    return {"ok": not problems, "problems": problems, "images": rep["images"], "print_area": rep["print_area"]}
