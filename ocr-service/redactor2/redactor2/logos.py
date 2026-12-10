"""
Logo detection. Two routes, because Swish leaked logos by both.

1. EMBEDDED IMAGES. The Vertie Estudio logo is one embedded image reused on
   three pages. The old logo_sweep asked Claude separately per page at default
   temperature and got two yes and one no, so page 18 shipped with the logo on
   it. Here each unique image hash is classified ONCE and the verdict applied to
   every copy. Deterministic by construction, and cheaper.

2. ARTWORK MARKS. The Carroll Adams red slash is drawn, not placed, so it has
   no image object and no text. Only vision finds it. Those boxes now come from
   the single page-structure call in L2 rather than a separate sweep, and they
   are the ONE case where a box cannot come from word geometry -- so they are
   snapped to the actual ink inside them before painting, and they keep the
   area, count and words-underneath guards -- plus the product-content test,
   because area cannot tell a wordmark from the product photo beside it.

A wordmark's strapline ("STUDIOS" under a logo) is text, so it belongs to the
identity spans, not here. That split is deliberate: the embedded image bbox
covers only the artwork, which is why half a wordmark survived on five pages of
the Sunset Station output.
"""
from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image, ImageOps

from . import geom
from .claude import Claude, ClaudeError
from .detect import Candidate, make

MAX_BOX_AREA = 0.06
MAX_BOXES = 8
MAX_WORDS_UNDER = 6

# The embedded-image route asks Claude to choose between `logo` and
# `product_photo` (IMAGE_PROMPT below), so a photograph never reaches
# candidates_from_images. The artwork route had no such category: the
# page-structure call returns a box plus a free-text `what`, and the only
# guards were geometric. On a generated body-spec page the product photo is the
# single graphic on a page of text, so it looks exactly like a wordmark -- and
# SYNDICATE shipped with it painted out at 4% of the page, under MAX_BOX_AREA,
# the guard that exists to stop this. LANDMARK p.10 lost two material swatches
# the same way at 2%. Area cannot answer "is this an identity or the product?".
#
# The model already said what it saw. Trust its words over the geometry: when
# the description names product or material content and nothing mark-like, it
# is what the factory is being asked to quote, and painting it destroys the
# thing the document is for. Fails safe -- any hint of a mark (logo, wordmark,
# emblem, brand, certification ...) still paints, so a logo ON a swatch paints.
PRODUCT_CONTENT = re.compile(
    r"product (?:photo|image|shot|picture)"
    r"|(?:material|finish|fabric|colou?r) swatch"
    r"|finish sample|swatch of|fixture (?:photo|image)", re.I)
MARK_WORDS = re.compile(
    r"logo|wordmark|word mark|emblem|brand|monogram|lettermark|letter mark"
    r"|badge|certification|certif|trademark|insignia|crest", re.I)


def is_product_content(what: str) -> bool:
    """The model's own description says this is the product, not an identity."""
    w = str(what or "")
    return bool(PRODUCT_CONTENT.search(w)) and not MARK_WORDS.search(w)

IMAGE_PROMPT = """This image was extracted from a lighting specification document.

Classify it as exactly one of:
  logo               a company logo, wordmark, brand emblem or studio signature
  product_photo      a photograph or render of a light fixture or furnishing
  technical_drawing  a line drawing, elevation, plan or diagram
  decorative         a background texture, pattern or stock photo with no branding
  other

Reply with JSON only: {"kind":"logo","what":"short description","confidence":0.9}
"""


def classify_images(claude: Claude, page_pngs: dict, images_by_page: dict,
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
            if im["area_frac"] > 0.35:        # a background, not a logo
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


def candidates_from_images(images_by_page: dict,
                           verdicts: dict[str, dict]) -> list[Candidate]:
    out: list[Candidate] = []
    for page, items in images_by_page.items():
        for im in items:
            v = verdicts.get(im.get("hash", ""))
            if not v or v["kind"] != "logo":
                continue
            if is_product_content(v.get("what", "")):
                continue
            out.append(Candidate(
                page=page, text=f"[image logo: {v['what']}]",
                boxes=[(im["x0"], im["y0"], im["x1"], im["y1"])],
                source="image_logo", kind="logo", context=v["what"],
                reason="embedded image classified as a logo"))
    return out


def candidates_from_artwork(structure: dict, png_path, pr) -> list[Candidate]:
    """Artwork logos proposed by the page-structure call, snapped to ink.

    Guards kept from the old sweep because they were sound: an area cap (a box
    over 6% of the page is the model having misunderstood, and painting it
    would eat a drawing), a count cap, and the words-underneath check (a block
    of text is not a logo).
    """
    boxes = structure.get("artwork_logos", []) or []
    if not boxes or len(boxes) > MAX_BOXES:
        return []
    try:
        with Image.open(png_path) as img:
            rgb = img.convert("RGB")
            W, H = rgb.size
            gray = np.asarray(ImageOps.grayscale(rgb))
    except Exception:
        return []

    out: list[Candidate] = []
    for b in boxes:
        what = str(b.get("what", ""))
        if is_product_content(what):
            pr.notes.append(f"artwork mark left alone as product content: {what[:70]}")
            continue
        area = (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
        if area <= 0 or area > MAX_BOX_AREA:
            continue
        px = (int(b["x0"] * W), int(b["y0"] * H),
              int(b["x1"] * W), int(b["y1"] * H))
        snapped = geom.snap_to_ink(gray, px)
        if snapped is None:
            continue
        if _words_under(pr.words, snapped) > MAX_WORDS_UNDER:
            continue
        out.append(Candidate(
            page=pr.page, text=f"[artwork logo: {b.get('what', '')[:60]}]",
            boxes=[snapped], source="artwork_logo", kind="logo",
            context=str(b.get("what", ""))[:120],
            reason="vector/flattened mark, snapped to ink"))
    return out


def candidates_from_unread(findings: list[dict], page: int) -> list[Candidate]:
    """Boxes for ink that no OCR pass read and vision judged identifying."""
    return [Candidate(page=page, text=f"[unread mark: {f['what']}]",
                      boxes=[tuple(f["box"])], source="unread", kind="logo",
                      context=f["what"][:120],
                      confidence=float(f.get("confidence", 0.5)),
                      reason="unreadable ink, vision says it identifies a party")
            for f in findings]


def _words_under(words, box) -> int:
    n = 0
    for w in words:
        if (w.x0 >= box[0] - 2 and w.x1 <= box[2] + 2
                and w.y0 >= box[1] - 2 and w.y1 <= box[3] + 2):
            if sum(c.isalpha() for c in w.text) >= 3:
                n += 1
    return n
