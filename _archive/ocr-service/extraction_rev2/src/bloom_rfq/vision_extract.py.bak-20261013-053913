"""
Vision extractor for Bloom RFQ — REV2_EXTRACTOR=vision branch.

Returns EXACTLY what bloom_rfq.pipeline.extract returns:
    (ExtractionResult, validation_dict)
so rev2_api.py (and the rfqx adapter contract) consume it unchanged.

Approach (engine-swap inside the extract stage, not an architecture change):
  1. render every page to JPEG
  2. per-page CLASSIFY  -> spec | schedule | design_board | cover_mood | shop_drawing | other
                           (so shop-drawings + mood/cover pages are skipped, not quoted)
  3. per lighting-bearing page: DETECT distinct fixtures (name, qty, dims, finish, material, lamping, mounting, location)
  4. CONSOLIDATE across pages: dedupe by normalized name, merge fields
  5. per fixture: save the page image as its item image
  6. build ExtractionResult + validation

Only the ANTHROPIC_API_KEY env var + anthropic SDK are required (both present in ocr-service).
Model matches the rest of the system: claude-sonnet-4-6.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import pypdfium2 as pdfium

try:
    import anthropic
except Exception as _exc:
    anthropic = None

from bloom_rfq.schema import ExtractionResult, FieldValue, FixtureRecord

try:
    from bloom_rfq.normalize import normalize_quantity
except Exception:
    def normalize_quantity(v):
        import re as _re
        if v in (None, ""):
            return (None, "absent")
        m = _re.search(r"\d+", str(v))
        return (int(m.group(0)), "confirmed") if m else (None, "absent")

MODEL = os.environ.get("VISION_MODEL", "claude-sonnet-4-6")
RENDER_SCALE = float(os.environ.get("VISION_RENDER_SCALE", "2.0"))
MAX_TOKENS = int(os.environ.get("VISION_MAX_TOKENS", "2000"))

FIELD_KEYS = (
    "fixture_type", "description", "finish", "material", "lamping",
    "dimensions_spec", "quantity", "mounting", "shade", "location", "notes",
)

CORE = ("fixture_type", "quantity")


def _client():
    if anthropic is None:
        raise RuntimeError("anthropic SDK not available in this environment")
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    return anthropic.Anthropic(api_key=key)


def _img_block(jpg_path):
    data = base64.standard_b64encode(jpg_path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def _ask_json(client, jpg_path, prompt):
    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": [_img_block(jpg_path), {"type": "text", "text": prompt}]}],
    )
    text = resp.content[0].text if resp.content else ""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
        return None


CLASSIFY_PROMPT = """You are triaging one page of a lighting RFQ package sent to a custom lighting factory.
Classify this page into exactly one category. Be strict about the difference between a page that
LISTS the fixtures to quote versus a page that merely SHOWS a finished room.

- "spec"         : a fixture specification page — one or more fixtures each shown with its own specs
                   (dimensions, finish, lamping) laid out to be quoted.
- "schedule"     : a fixture schedule/table listing many fixtures with quantities.
- "lighting_board": a dedicated lighting page that LISTS each distinct fixture as its own labelled
                   product image/tile with a location caption (e.g. a board titled "LIGHTING" with
                   tiles "Fixtures @ PDR", "Main Dining Pendants", "Sconce @ Corridor"). THIS is the
                   authoritative roster of distinct fixtures.
- "render"       : a photorealistic RENDER or perspective view of a finished room/space. Fixtures are
                   visible installed in the scene, sometimes with call-out labels, but the page is a
                   picture of a room, NOT a list of the fixture set. Reference only — NOT a roster.
- "cover_mood"   : a cover page, pure mood/material board, or narrative with NO specific lighting
                   fixtures listed as products.
- "shop_drawing" : an architectural/technical DRAWING sheet — elevations, plans, sections, details,
                   reflected ceiling plans (RCP), or shop-coordination drawings. Signs: a title block
                   with a sheet number (e.g. "A9.3a"), detail call-outs numbered like "DETAIL 1",
                   "ELEVATION", "RCP", scale bars ("3/4\\" = 1'-0\\""), dimension strings, grid lines,
                   or line-art depictions of fixtures rather than photographs. These are coordination
                   drawings, NOT a quotable fixture roster — classify as shop_drawing and skip them,
                   EVEN IF fixtures are labelled on the sheet. The quotable roster lives on a
                   lighting_board or spec page with product photos, not on a drawing sheet.
- "other"        : anything else (floor plan, thank-you, acoustics, non-lighting).

Reply ONLY with JSON: {"category":"...","has_lighting":true|false,"why":"short reason"}"""

DETECT_PROMPT = """This page is from a lighting RFQ sent to a custom lighting factory.
Identify every DISTINCT lighting fixture a bidder would quote from THIS page. A table lamp, sconce, pendant,
chandelier, picture/art light each count. Do NOT include non-lighting items (acoustic panels, furniture, millwork).
Two fixtures shown side by side are TWO fixtures. Do not merge distinct fixtures.

For each fixture return:
- spec_code: the item code, specification number, or fixture tag printed on the page for this fixture.
  Look carefully for codes like "LT-01", "LT-05", "SC-03", "WL-12", "FX-001", "FFE-001", "PL-2",
  or any short alphanumeric tag (letters + numbers, often with a dash) that serves as a reference ID.
  These codes are usually printed prominently near the fixture title, in a header, or in a label field
  (e.g. "ITEM CODE:", "SPEC #:", "FIXTURE TAG:", "TYPE:"). Return the code EXACTLY as printed.
  If no code is visible, return null.
- name: short fixture type + location if given (e.g. "Sconce @ Nightstands", "Main Dining Pendant")
- quantity: as literally written (e.g. "QTY 10", "10 each") or null
- dimensions: any dimension text, or null
- finish: finish/material-finish text, or null
- material: material text, or null
- lamping: bulb/lamp text, or null
- mounting: mounting text, or null
- shade: shade text, or null
- location: room/area if stated, or null
- notes: brief extra descriptive detail, or null

Return ONLY a JSON array (one object per distinct fixture). If none, return []."""


def _norm_name(s):
    s = re.sub(r"\s+", " ", (s or "").strip().lower())
    s = re.sub(r"[^\w@ ]", "", s)
    return s


# ---------- spec-code validation ----------

_STRONG_CODE = re.compile(
    r"^[A-Z]{1,4}-\d{1,4}[A-Z]?$"          # LT-01, SC-03, FX-001
    r"|^[A-Z]{1,3}-[A-Z]{1,3}-\d{1,4}$"     # PD-LT-01
    r"|^[A-Z]{2,4}\d{1,4}$"                  # LT01
    r"|^FFE-?\d{1,4}$",                       # FFE-001
    re.I,
)

_NOISE_CODES = frozenset({
    "UL", "ETL", "CSA", "CE", "LED", "CRI", "IP65", "IP44", "IP20",
    "120V", "277V", "240V", "347V", "480V", "12V", "24V",
    "USA", "UK", "EU", "AU", "NZ",
})


def _is_valid_spec_code(code: str | None) -> bool:
    """Return True if code looks like a real fixture spec code, not noise."""
    if not code:
        return False
    cleaned = code.strip().upper()
    if cleaned in _NOISE_CODES:
        return False
    if not re.search(r"\d", cleaned):
        return False
    # Must be short alphanumeric with dashes
    if len(cleaned) > 20:
        return False
    return bool(_STRONG_CODE.match(cleaned))


def _code_for(name, idx, spec_code=None):
    """Build a fixture code. Prefer spec_code when it looks real."""
    if spec_code:
        cleaned = re.sub(r"[^A-Za-z0-9-]", "", spec_code.strip()).upper()
        if _is_valid_spec_code(cleaned):
            return cleaned
    # Fallback: slugify the descriptive name
    base = re.sub(r"[^A-Za-z0-9]+", "-", (name or "").strip()).strip("-").upper()
    base = re.sub(r"-{2,}", "-", base)
    return base[:40] if base else f"LT-{idx:03d}"


def _merge(into, src):
    for k in FIELD_KEYS:
        v = src.get(k)
        if v and not into.get(k):
            into[k] = v
    if src.get("notes") and len(str(src.get("notes", ""))) > len(str(into.get("notes", ""))):
        into["notes"] = src["notes"]
    # Keep spec_code if found in either source
    if src.get("spec_code") and not into.get("spec_code"):
        into["spec_code"] = src["spec_code"]
    # Merge pages
    if src.get("_pages"):
        into.setdefault("_pages", [])
        for p in src["_pages"]:
            if p not in into["_pages"]:
                into["_pages"].append(p)


def extract(pdf_path, work_dir, config=None):
    pdf_path = Path(pdf_path)
    work_dir = Path(work_dir)
    (work_dir / "pages").mkdir(parents=True, exist_ok=True)
    (work_dir / "images").mkdir(parents=True, exist_ok=True)

    client = _client()
    doc = pdfium.PdfDocument(str(pdf_path))
    n_pages = len(doc)

    page_jpgs = []
    for i in range(n_pages):
        jpg = work_dir / "pages" / f"p{i+1}.jpg"
        doc[i].render(scale=RENDER_SCALE).to_pil().convert("RGB").save(str(jpg), quality=85)
        page_jpgs.append(jpg)

    warnings = []
    page_categories = {}
    raw = []

    for i, jpg in enumerate(page_jpgs):
        pageno = i + 1
        cls = _ask_json(client, jpg, CLASSIFY_PROMPT) or {}
        cat = cls.get("category", "other")
        page_categories[pageno] = cat
        if cat not in ("spec", "schedule", "lighting_board"):
            continue
        items = _ask_json(client, jpg, DETECT_PROMPT) or []
        if isinstance(items, dict):
            items = [items]
        for it in items:
            if not isinstance(it, dict):
                continue
            nm = it.get("name") or it.get("fixture_type")
            if not nm:
                continue
            raw.append((pageno, it))

    merged = {}
    order = []
    for pageno, it in raw:
        name = it.get("name") or it.get("fixture_type") or ""
        spec_code = it.get("spec_code")
        key = _norm_name(name)
        if not key:
            continue
        rec = {
            "fixture_type": name,
            "description": it.get("notes") or name,
            "finish": it.get("finish"),
            "material": it.get("material"),
            "lamping": it.get("lamping"),
            "dimensions_spec": it.get("dimensions"),
            "quantity": it.get("quantity"),
            "mounting": it.get("mounting"),
            "shade": it.get("shade"),
            "location": it.get("location"),
            "notes": it.get("notes"),
            "spec_code": spec_code,
            "_page": pageno,
            "_pages": [pageno],
        }
        if key in merged:
            _merge(merged[key], rec)
        else:
            merged[key] = rec
            order.append(key)

    fixtures = []
    issues = {}
    for idx, key in enumerate(order, 1):
        data = merged[key]
        code = _code_for(data.get("fixture_type", ""), idx, data.get("spec_code"))
        suffix = 1
        base_code = code
        existing = {f.fixture_id for f in fixtures}
        while code in existing:
            suffix += 1
            code = f"{base_code}-{suffix}"
        # Use all pages where this fixture was found
        fixture_pages = sorted(set(data.get("_pages", [data.get("_page", 1)])))
        rec = FixtureRecord(code, fixture_pages)
        for k in FIELD_KEYS:
            v = data.get(k)
            if v in (None, ""):
                continue
            raw_val = v
            if k == "quantity":
                qty_int, _ = normalize_quantity(v)
                if qty_int is None:
                    continue
                v = qty_int
            try:
                rec.fields[k] = FieldValue(value=v, raw=str(raw_val))
            except TypeError:
                rec.fields[k] = FieldValue(v, str(raw_val))
        # Set spec_number from spec_code if available
        if data.get("spec_code") and _is_valid_spec_code(data["spec_code"]):
            try:
                rec.fields["spec_number"] = FieldValue(
                    value=data["spec_code"].strip().upper(),
                    raw=data["spec_code"],
                )
            except TypeError:
                rec.fields["spec_number"] = FieldValue(
                    data["spec_code"].strip().upper(),
                    data["spec_code"],
                )
        try:
            src_jpg = work_dir / "pages" / f"p{data.get('_page',1)}.jpg"
            img_out = work_dir / "images" / f"{code.replace('/', '_')}.jpg"
            if src_jpg.exists():
                img_out.write_bytes(src_jpg.read_bytes())
                rec.image_path = str(img_out)
        except Exception as exc:
            rec.flags.append(f"image copy failed: {exc}")
        missing = [k for k in CORE if not data.get(k)]
        if missing:
            flags = [f"{k} not found (vision)" for k in missing]
            rec.flags.extend(flags)
            issues[code] = flags
        fixtures.append(rec)

    if not fixtures:
        warnings.append("vision: no lighting fixtures found in document")

    result = ExtractionResult(str(pdf_path), [], fixtures, warnings=warnings, model_backend="vision")

    validation = {
        "review_required": bool(issues or not fixtures),
        "fixture_count": len(fixtures),
        "fixture_issues": issues,
        "pipeline_warnings": warnings,
        "extractor": "vision",
        "page_categories": page_categories,
    }
    return result, validation
