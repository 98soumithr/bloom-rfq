"""
Per-item asset extraction: spec pages split out, images cut from the clean source.

Mount in ocr-service main.py, next to the existing routers:
    from routes_assets import router as assets_router
    app.include_router(assets_router)

One endpoint:
  /rfq/assets   PDF + items JSON -> per-item spec PDF and images, base64.

Deliberately separate from /rfq/extract. That endpoint costs model calls; this
one is pure deterministic PDF work, so it can be re-run freely while tuning the
folder logic without spending anything.

No PyMuPDF anywhere in here -- AGPL, and we have a full source delivery
obligation. pikepdf for page splitting, pdfplumber for image geometry,
pdftoppm via pdf2image for rasterising, Pillow for the crop.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pdfplumber
import pikepdf
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pdf2image import convert_from_bytes
from PIL import Image

import item_map

router = APIRouter(prefix="/rfq", tags=["rfq"])

# Rasterising resolution for cropped images. 200 is comfortably enough to paste
# into a client quote document without the file sizes getting silly.
RENDER_DPI = int(os.environ.get("BLOOM_RENDER_DPI", "200"))

# An embedded image smaller than this in either direction is almost always a
# logo, a bullet glyph, or a line-art fragment rather than a fixture photo.
MIN_IMAGE_PX = int(os.environ.get("BLOOM_MIN_IMAGE_PX", "90"))

# Drawings are vector, so they have no embedded raster to pull. Where a page
# has plenty of vector content and few or no usable rasters, we crop the
# densest region of the rendered page instead.
DRAWING_VECTOR_FLOOR = int(os.environ.get("BLOOM_DRAWING_VECTOR_FLOOR", "40"))


def _safe(code: str) -> str:
    """Item codes are the client's own and contain dots and the odd slash.

    Dropbox rejects a specific set of characters in path segments. Strip those
    and nothing else -- the code is how Jenny and Chris refer to the item and
    how the factory quotes it back, so it should survive recognisably.
    """
    out = "".join("-" if c in '/\\:*?"<>|' else c for c in (code or ""))
    out = out.strip().strip(".")
    return out or "UNKNOWN"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _split_pages(pdf_bytes: bytes, pages: list[int]) -> bytes | None:
    """Pull a page range out into its own PDF. Page numbers are 1-based."""
    if not pages:
        return None
    with pikepdf.open(io.BytesIO(pdf_bytes)) as src:
        total = len(src.pages)
        wanted = [n for n in pages if 1 <= n <= total]
        if not wanted:
            return None
        out = pikepdf.Pdf.new()
        for n in wanted:
            out.pages.append(src.pages[n - 1])
        buf = io.BytesIO()
        out.save(buf)
        return buf.getvalue()


def _page_rasters(pdf_bytes: bytes, page_no: int) -> list[dict]:
    """Bounding boxes of embedded raster images on one page, in PDF points."""
    found: list[dict] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        if page_no < 1 or page_no > len(pdf.pages):
            return found
        page = pdf.pages[page_no - 1]
        pw, ph = float(page.width), float(page.height)
        for im in page.images:
            x0, x1 = float(im["x0"]), float(im["x1"])
            top, bottom = float(im["top"]), float(im["bottom"])
            w, h = x1 - x0, bottom - top
            if w <= 0 or h <= 0:
                continue
            # Full-bleed background scans are the whole page, not a fixture.
            if w > pw * 0.95 and h > ph * 0.95:
                continue
            found.append({"x0": x0, "top": top, "x1": x1, "bottom": bottom,
                          "w": w, "h": h})
        found.sort(key=lambda b: b["w"] * b["h"], reverse=True)
    return found


def _vector_density(pdf_bytes: bytes, page_no: int) -> tuple[int, dict | None]:
    """Count vector objects and return the box that contains them."""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        if page_no < 1 or page_no > len(pdf.pages):
            return 0, None
        page = pdf.pages[page_no - 1]
        objs = list(page.lines) + list(page.curves) + list(page.rects)
        if not objs:
            return 0, None
        x0 = min(float(o["x0"]) for o in objs)
        x1 = max(float(o["x1"]) for o in objs)
        top = min(float(o["top"]) for o in objs)
        bottom = max(float(o["bottom"]) for o in objs)
        return len(objs), {"x0": x0, "top": top, "x1": x1, "bottom": bottom}


def _crop(page_img: Image.Image, box: dict, page_w: float, page_h: float,
          pad: float = 4.0) -> Image.Image | None:
    """Crop a rendered page using a box expressed in PDF points."""
    sx = page_img.width / page_w
    sy = page_img.height / page_h
    left = max(0, int((box["x0"] - pad) * sx))
    top = max(0, int((box["top"] - pad) * sy))
    right = min(page_img.width, int((box["x1"] + pad) * sx))
    bottom = min(page_img.height, int((box["bottom"] + pad) * sy))
    if right - left < MIN_IMAGE_PX or bottom - top < MIN_IMAGE_PX:
        return None
    return page_img.crop((left, top, right, bottom))


def _encode_png(img: Image.Image) -> bytes | None:
    """Encode, and refuse to hand back anything that will not reopen.

    The demo run wrote one corrupt PNG. A broken file sitting in an item
    folder still reads as 'done' to whoever is checking what is missing, so
    it is better to return nothing and say so.
    """
    buf = io.BytesIO()
    try:
        img.convert("RGB").save(buf, format="PNG", optimize=True)
    except Exception:
        return None
    data = buf.getvalue()
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        return None
    return data if len(data) > 512 else None



# --- image classification ----------------------------------------------------
# Nothing here deletes. Each image gets a role; the role becomes part of the
# filename; a human decides what to remove.

# A drawing crop covering this share of the rendered page, AND carrying this
# many words, is a prose page rather than a drawing. Both conditions required:
# a genuine drawing that fills the page carries callouts, not sixty words.
FULL_PAGE_COVERAGE = 0.75
FULL_PAGE_WORDS = 60

# Tuned against real output. Logo wordmarks read at 72-96 confidence; the only
# fragments OCR finds on a product photograph are punctuation-laden noise, which
# the alphabetic-ratio test rejects.
LOGO_WORD_CONF = 45.0
LOGO_WORD_MIN_ALPHA = 3
LOGO_WORD_ALPHA_RATIO = 0.6

VISION_MODEL = os.environ.get("VISION_MODEL", "claude-sonnet-4-6")
VISION_ENABLED = os.environ.get("RFQ_VISION", "1") not in ("0", "false", "no")
VISION_MIN_PX = 120          # below this, not worth a call
VISION_TIMEOUT = 25.0

_VISION_PROMPT = (
    "This image was cropped out of a lighting specification document. "
    "Classify it as exactly one of:\n"
    "  product_photo     - a photograph or render of the light fixture itself\n"
    "  technical_drawing - an elevation, section or dimensioned drawing\n"
    "  logo              - a company logo or wordmark\n"
    "  page_fragment     - a slab of page text, a table, a form or checkboxes\n"
    "  unclear           - none of the above, or you cannot tell\n"
    "Reply with the single word only."
)
_VISION_ROLES = {"product_photo", "technical_drawing", "logo",
                 "page_fragment", "unclear"}

# Roles that never reach an item folder. "unclear" is deliberately absent:
# an extra file is cheaper than a missing product photo.
DROP_ROLES = {"LOGO", "PAGE", "logo", "page_fragment"}


def _confident_words(img) -> int:
    """How many real words are printed in this crop.

    A logo carries its own wordmark and reads confidently. A product photograph
    yields only noise. Returns 0 if OCR is unavailable -- keep the image.
    """
    try:
        import pytesseract
        from PIL import ImageOps

        data = pytesseract.image_to_data(
            ImageOps.contain(img.convert("RGB"), (1600, 1600)),
            config="--psm 3", timeout=25,
            output_type=pytesseract.Output.DICT)
        n = 0
        for text, conf in zip(data["text"], data["conf"]):
            text = str(text).strip()
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                continue
            if conf < LOGO_WORD_CONF or not text:
                continue
            alpha = sum(ch.isalpha() for ch in text)
            if alpha >= LOGO_WORD_MIN_ALPHA and alpha / len(text) >= LOGO_WORD_ALPHA_RATIO:
                n += 1
        return n
    except Exception:
        return 0


def _classify_vision(png_bytes: bytes, width: int, height: int) -> str | None:
    """Ask Claude what this crop is. None on any failure -- caller keeps it."""
    if not VISION_ENABLED or min(width, height) < VISION_MIN_PX:
        return None
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import base64
        import httpx

        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": VISION_MODEL, "max_tokens": 16,
                  "messages": [{"role": "user", "content": [
                      {"type": "image", "source": {
                          "type": "base64", "media_type": "image/png",
                          "data": base64.b64encode(png_bytes).decode()}},
                      {"type": "text", "text": _VISION_PROMPT}]}]},
            timeout=VISION_TIMEOUT)
        r.raise_for_status()
        for block in r.json().get("content", []):
            if block.get("type") == "text":
                word = block["text"].strip().lower().split()[0].strip(".,")
                if word in _VISION_ROLES:
                    return word
        return None
    except Exception:
        return None


def _assets_for_item(pdf_bytes: bytes, pages: list[int]) -> tuple[list[dict], list[str]]:
    """Return the images for one item, plus notes on anything that misfired."""
    images: list[dict] = []
    notes: list[str] = []
    # Studio logos sit at the top of every page and get cropped once per page.
    # Byte-identical output across pages is branding, never a product, so hash
    # what we keep and skip repeats. Per item, not per document -- see header.
    seen_hashes: set[str] = set()
    dupes = 0
    tally: dict[str, int] = {}
    if not pages:
        return images, ["no pages mapped to this item"]

    for page_no in pages:
        try:
            rendered = convert_from_bytes(
                pdf_bytes, dpi=RENDER_DPI,
                first_page=page_no, last_page=page_no)
        except Exception as exc:
            notes.append(f"page {page_no}: render failed ({exc})")
            continue
        if not rendered:
            notes.append(f"page {page_no}: render produced nothing")
            continue
        page_img = rendered[0]

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            page = pdf.pages[page_no - 1]
            pw, ph = float(page.width), float(page.height)

        rasters = _page_rasters(pdf_bytes, page_no)
        kept = 0
        for idx, box in enumerate(rasters):
            crop = _crop(page_img, box, pw, ph)
            if crop is None:
                continue
            data = _encode_png(crop)
            if data is None:
                notes.append(f"page {page_no}: image {idx} failed to encode, suppressed")
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                dupes += 1
                continue
            seen_hashes.add(digest)
            # Step 1: a wordmark means branding. Step 2 only for what is left.
            if _confident_words(crop):
                role = "LOGO"
            else:
                role = _classify_vision(data, crop.width, crop.height) or (
                    "photo" if kept == 0 else f"image_{kept}")
            tally[role] = tally.get(role, 0) + 1
            if role in DROP_ROLES:
                # Skip before encoding to base64 and shipping it. kept is not
                # incremented, so the next real image is still "photo".
                continue
            images.append({"role": role,
                           "filename": f"p{page_no}_{role}.png",
                           "page": page_no,
                           "width": crop.width, "height": crop.height,
                           "b64": _b64(data)})
            kept += 1

        # Technical drawings are vector, so nothing above will have caught
        # them. Crop the region holding the vector content instead.
        vcount, vbox = _vector_density(pdf_bytes, page_no)
        if vcount >= DRAWING_VECTOR_FLOOR and vbox:
            crop = _crop(page_img, vbox, pw, ph, pad=6.0)
            if crop is not None:
                data = _encode_png(crop)
                if data is None:
                    notes.append(f"page {page_no}: drawing crop failed to encode")
                elif hashlib.sha256(data).hexdigest() in seen_hashes:
                    dupes += 1
                else:
                    seen_hashes.add(hashlib.sha256(data).hexdigest())
                    # Text is vector too, so on a prose page the "drawing"
                    # bounding box is the whole page.
                    if (crop.width * crop.height
                            >= page_img.width * page_img.height * FULL_PAGE_COVERAGE
                            and _confident_words(crop) >= FULL_PAGE_WORDS):
                        drole = "PAGE"
                    else:
                        drole = "drawing"
                    tally[drole] = tally.get(drole, 0) + 1
                    if drole in DROP_ROLES:
                        continue
                    images.append({"role": drole,
                                   "filename": f"p{page_no}_{drole}.png",
                                   "page": page_no,
                                   "width": crop.width, "height": crop.height,
                                   "b64": _b64(data)})

        if kept == 0 and vcount < DRAWING_VECTOR_FLOOR:
            notes.append(f"page {page_no}: no usable image found")

    # Report rather than hide it: the count tells you the filter is working
    # without opening the output folder, and a high number means the source
    # carries heavy page branding.
    if dupes:
        notes.append(f"{dupes} duplicate image(s) suppressed (repeated logo or header art)")
    if tally:
        notes.append("images classified: " + ", ".join(
            f"{n} {r}" for r, n in sorted(tally.items(), key=lambda kv: -kv[1])))
    junk = sum(tally.get(r, 0) for r in DROP_ROLES)
    if junk:
        notes.append(f"{junk} image(s) dropped as branding or page furniture")

    return images, notes


@router.post("/map")
async def map_only(file: UploadFile = File(...)) -> JSONResponse:
    """PDF in, page-to-item mapping out. No model calls, no cost, no writes.

    Run this first on any new RFQ. It shows which pages belong to which item
    and, just as usefully, which pages belong to nothing.
    """
    payload = await file.read()
    try:
        result = item_map.map_pages(payload)
    except Exception as exc:
        raise HTTPException(400, f"could not map: {exc}") from exc
    result["source_filename"] = file.filename
    return JSONResponse(result)


@router.post("/assets")
async def assets(file: UploadFile = File(...),
                 items: str = Form(default="")) -> JSONResponse:
    """PDF in, per-item assets back.

    `items` is optional. Pass the array from /rfq/extract to use its roster.
    Leave it out and the pages are mapped here instead, from the codes printed
    on them -- no model call involved.

    Entries that arrive without page numbers get them filled in from that same
    mapping, so a roster that knows the items but not their pages still works.
    """
    pdf_bytes = await file.read()
    try:
        with pikepdf.open(io.BytesIO(pdf_bytes)) as probe:
            page_count = len(probe.pages)
    except Exception as exc:
        raise HTTPException(400, f"could not open PDF: {exc}") from exc

    mapping = item_map.map_pages(pdf_bytes)
    by_code = {i["anchor_code"]: i["page_numbers"] for i in mapping["items"]}

    parsed: list[dict] = []
    if items.strip():
        try:
            parsed = json.loads(items)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"items is not valid JSON: {exc}") from exc
        if isinstance(parsed, dict):
            parsed = parsed.get("items", [])
        if not isinstance(parsed, list):
            raise HTTPException(400, "items must be a JSON array")

    source = "supplied roster"
    if not parsed:
        parsed = [{"anchor_code": i["anchor_code"],
                   "page_numbers": i["page_numbers"]}
                  for i in mapping["items"]]
        source = "mapped from the PDF"

    out: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    filled: list[str] = []

    for entry in parsed:
        raw_code = entry.get("anchor_code") or entry.get("code") or ""
        code = _safe(str(raw_code))
        # Two items sharing a code would collide in the folder tree. Suffix
        # rather than overwrite, and say so in the notes.
        if code in seen:
            seen[code] += 1
            note_dupe = f"duplicate code, stored as {code}-{seen[code]}"
            code = f"{code}-{seen[code]}"
        else:
            seen[code] = 0
            note_dupe = None

        # /rfq/extract returns page_numbers; earlier drafts and the roster
        # stage use pages. Accept either rather than depending on which
        # stage of the pipeline handed us this entry.
        raw_pages = (entry.get("page_numbers")
                     or entry.get("pages")
                     or entry.get("page")
                     or [])
        if isinstance(raw_pages, (int, str)):
            raw_pages = [raw_pages]
        pages = [int(p) for p in raw_pages
                 if isinstance(p, int) or str(p).strip().isdigit()]

        # A roster entry with no pages is recoverable: the code is printed on
        # the pages themselves, so look it up rather than giving up.
        if not pages:
            pages = by_code.get(str(raw_code).strip(), [])
            if pages:
                filled.append(str(raw_code))

        spec = _split_pages(pdf_bytes, pages)
        images, notes = _assets_for_item(pdf_bytes, pages)
        if note_dupe:
            notes.append(note_dupe)
        if str(raw_code) in filled:
            notes.append("pages were not supplied, mapped from the PDF")

        out.append({
            "anchor_code": code,
            "original_code": str(raw_code),
            "pages": pages,
            "spec_pdf_b64": _b64(spec) if spec else None,
            "spec_filename": f"{code}_spec.pdf" if spec else None,
            "images": images,
            "image_count": len(images),
            "notes": notes,
            "ok": bool(spec) and bool(images),
        })

    mapped = {p for e in out for p in e["pages"]}
    unmapped = [n for n in range(1, page_count + 1) if n not in mapped]

    return JSONResponse({
        "source_filename": file.filename,
        "page_count": page_count,
        "item_count": len(out),
        "roster_source": source,
        "items": out,
        "unmapped_pages": unmapped,
        "mapping": {
            "roster_source": mapping["roster_source"],
            "warnings": mapping["warnings"],
            "page_detail": mapping["page_detail"],
        },
        "summary": {
            "items_with_spec": sum(1 for e in out if e["spec_pdf_b64"]),
            "items_with_images": sum(1 for e in out if e["images"]),
            "items_needing_attention": [e["anchor_code"] for e in out if not e["ok"]],
            "pages_filled_from_mapping": filled,
        },
    })
