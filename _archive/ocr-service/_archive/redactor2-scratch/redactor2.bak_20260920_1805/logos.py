"""
Logo detection.

Two routes, because Swish leaked logos by both.

1. EMBEDDED IMAGES. The Vertie Estudio logo is one embedded image reused on
   three pages. logo_sweep asked Claude separately per page at default
   temperature and got two yes and one no, so page 18 shipped with the logo on
   it. Here each unique image hash is classified ONCE and the verdict is applied
   to every copy. Deterministic by construction, and cheaper.

2. VECTOR / FLATTENED MARKS. The Carroll Adams red slash is drawn, not placed,
   so it has no image object and no text. Only vision finds it. Boxes come back
   as page fractions, which are approximate -- so every box is SNAPPED to the
   actual ink inside it before painting. That is what stops a loose box eating a
   drawing, and what stops a tight one leaving the slash behind.

Guardrails kept from logo_sweep, which were sound: area cap, count cap, and the
words-underneath check. Fail-open is NOT kept: a failed call now marks the page
unverified instead of quietly passing it.
"""
from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from .claude import Claude, ClaudeError
from .detect import Candidate

MAX_BOX_AREA = 0.06
MAX_BOXES = 8
MAX_WORDS_UNDER = 6
SNAP_PAD = 4

IMAGE_PROMPT = """This image was extracted from a lighting specification document.

Classify it as exactly one of:
  logo             a company logo, wordmark, brand emblem or studio signature
  product_photo    a photograph or render of a light fixture or furnishing
  technical_drawing a line drawing, elevation, plan or diagram
  decorative       a background texture, pattern or stock photo with no branding
  other

Reply with JSON only: {"kind":"logo","what":"short description","confidence":0.9}
"""

PAGE_PROMPT = """This is a page from a lighting specification that will be sent to \
an overseas factory. Any company logo, wordmark or brand emblem must be removed, \
including ones DRAWN as vector artwork (a coloured slash, a monogram, a graphic \
mark) which carry no text.

Find every remaining company logo, wordmark or brand emblem on this page.

Do NOT report: the light fixture itself, product photographs, technical drawings, \
dimension callouts, tables, body text, page numbers, or plain labels such as \
NOTES or QUANTITY.

Reply with JSON only, coordinates as fractions of page width and height, origin \
top-left:
{"logos":[{"x0":0.0,"y0":0.0,"x1":0.0,"y1":0.0,"what":"short description"}]}
If there are none: {"logos":[]}
"""


def classify_images(claude: Claude, page_pngs: dict[int, "object"],
                    images_by_page: dict[int, list[dict]],
                    max_images: int = 40) -> tuple[dict[str, dict], list[str]]:
    """Classify each unique embedded image once, keyed by content hash."""
    verdicts: dict[str, dict] = {}
    errors: list[str] = []
    first_seen: dict[str, dict] = {}
    for page, items in images_by_page.items():
        for im in items:
            h = im.get("hash")
            if not h or h in first_seen:
                continue
            if im["area_frac"] > 0.35:          # a background, not a logo
                continue
            first_seen[h] = im

    for h, im in list(first_seen.items())[:max_images]:
        png = page_pngs.get(im["page"])
        if png is None:
            continue
        try:
            with Image.open(png) as page_img:
                crop = page_img.convert("RGB").crop(
                    (max(0, im["x0"]), max(0, im["y0"]),
                     min(page_img.width, im["x1"]),
                     min(page_img.height, im["y1"])))
                if min(crop.size) < 16:
                    continue
                buf = io.BytesIO()
                crop.save(buf, format="PNG")
            res = claude.ask_json(IMAGE_PROMPT, images=[buf.getvalue()],
                                  max_tokens=200)
            verdicts[h] = {"kind": str(res.get("kind", "other")),
                           "what": str(res.get("what", ""))[:80]}
        except ClaudeError as exc:
            errors.append(f"image {h[:8]}: {exc}")
        except Exception as exc:
            errors.append(f"image {h[:8]}: {type(exc).__name__}")
    return verdicts, errors


def candidates_from_images(images_by_page: dict[int, list[dict]],
                           verdicts: dict[str, dict]) -> list[Candidate]:
    out: list[Candidate] = []
    for page, items in images_by_page.items():
        for im in items:
            v = verdicts.get(im.get("hash", ""))
            if not v or v["kind"] != "logo":
                continue
            out.append(Candidate(
                page=page, text=f"[image logo: {v['what']}]",
                box=(im["x0"], im["y0"], im["x1"], im["y1"]),
                source="image_logo", kind="logo",
                context=v["what"]))
    return out


def sweep_page(claude: Claude, png_path, page_no: int,
               words) -> tuple[list[Candidate], str | None]:
    """Vision pass for logos with no image object (vector marks)."""
    try:
        with Image.open(png_path) as img:
            rgb = img.convert("RGB")
            W, H = rgb.size
            small = rgb.copy()
            small.thumbnail((1400, 1400))
            buf = io.BytesIO()
            small.save(buf, format="PNG", optimize=True)
            arr = np.asarray(rgb.convert("L"))
    except Exception as exc:
        return [], f"page {page_no}: cannot open ({type(exc).__name__})"

    try:
        res = claude.ask_json(PAGE_PROMPT, images=[buf.getvalue()], max_tokens=700)
    except ClaudeError as exc:
        return [], f"page {page_no}: {exc}"

    boxes = res.get("logos", []) or []
    if len(boxes) > MAX_BOXES:
        return [], f"page {page_no}: {len(boxes)} boxes proposed, cap {MAX_BOXES}"

    out: list[Candidate] = []
    for b in boxes:
        try:
            x0, x1 = sorted((float(b["x0"]), float(b["x1"])))
            y0, y1 = sorted((float(b["y0"]), float(b["y1"])))
        except Exception:
            continue
        area = (x1 - x0) * (y1 - y0)
        if area <= 0 or area > MAX_BOX_AREA:
            continue
        px = (int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))
        snapped = _snap_to_ink(arr, px)
        if snapped is None:
            continue
        if _words_under(words, snapped) > MAX_WORDS_UNDER:
            continue
        out.append(Candidate(
            page=page_no, text=f"[vector logo: {str(b.get('what', ''))[:60]}]",
            box=snapped, source="vision_logo", kind="logo",
            context=str(b.get("what", ""))[:120]))
    return out, None


def _snap_to_ink(gray: np.ndarray, box: tuple[int, int, int, int]):
    """Shrink a model-proposed box to the actual marked pixels inside it.

    Model coordinates are approximate. Snapping turns an approximate box into an
    exact one, which is what lets us paint confidently without covering spec text
    that happens to sit nearby.
    """
    H, W = gray.shape
    x0, y0, x1, y1 = (max(0, box[0]), max(0, box[1]),
                      min(W, box[2]), min(H, box[3]))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    region = gray[y0:y1, x0:x1]
    ink = region < 235
    if ink.mean() < 0.01:
        return None
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    return (max(0, x0 + int(cols[0]) - SNAP_PAD),
            max(0, y0 + int(rows[0]) - SNAP_PAD),
            min(W, x0 + int(cols[-1]) + SNAP_PAD),
            min(H, y0 + int(rows[-1]) + SNAP_PAD))


def _words_under(words, box) -> int:
    n = 0
    for w in words:
        if (w.x0 >= box[0] - 2 and w.x1 <= box[2] + 2
                and w.y0 >= box[1] - 2 and w.y1 <= box[3] + 2):
            alpha = sum(c.isalpha() for c in w.text)
            if alpha >= 3:
                n += 1
    return n
