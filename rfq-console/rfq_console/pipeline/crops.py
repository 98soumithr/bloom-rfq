"""Product photo crops for the factory sheet (column A) and the item folders.

Decision 4 Oct 2026 (MonteCedro): column A showed whole spec pages — on a Bloom proposal that is Bloom's
logo and unit prices going to the factory, and with two items per page the same page twice. Now each item
gets its own product photo cut from the PDF:

1. The page's embedded images, minus logos (the same box repeated in the header/footer band on several
   pages, or a wide strip at the very top), tiny marks and full-page scans.
2. When several items share a page, each item owns the band from its printed code down to the next item's
   code; the images centred in that band are its photos.
3. The item's largest photo plus any photo stacked in the same column (detail views) are cut out as one
   picture, rendered from the PDF at print quality.

No embedded photo (a scanned page, a vector drawing, a text-only bulb spec) -> no crop; then column A and
<CODE>.jpg use the REDACTED factory copy of the item's first page (never the original page, which carries the
client's and designer's names). <CODE> PAGE.jpg is always the original whole page (internal item folder only).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

HEADER_BAND = 0.18     # top share of the page where a repeated mark is a logo
FOOTER_BAND = 0.12
MIN_SIDE_PT = 30
MIN_AREA_SHARE = 0.004
MAX_AREA_SHARE = 0.70  # a full-page scan is not a product photo
PAD_PT = 3
TARGET_PX = 1000


def _box(o) -> tuple[float, float, float, float]:
    l, b, r, t = o.get_bounds()
    return (min(l, r), min(b, t), max(l, r), max(b, t))


def _sig(box) -> tuple:
    return tuple(round(v / 3) for v in box)


def page_images(pdf, index: int) -> list[tuple[float, float, float, float]]:
    import pypdfium2.raw as pdfium_c

    page = pdf[index]
    try:
        return [_box(o) for o in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=5)]
    finally:
        page.close()


def repeated_marks(pdf) -> set[tuple]:
    """Image boxes printed at the same place on 2+ pages (letterhead logos)."""
    seen: Counter = Counter()
    for i in range(len(pdf)):
        seen.update({_sig(b) for b in page_images(pdf, i)})
    return {s for s, n in seen.items() if n >= 2}


def candidates(boxes, W: float, H: float, repeated: set) -> list[tuple]:
    out = []
    for box in boxes:
        l, b, r, t = box
        w, h = r - l, t - b
        area = w * h
        cy = (b + t) / 2
        if w < MIN_SIDE_PT or h < MIN_SIDE_PT or area < MIN_AREA_SHARE * W * H or area > MAX_AREA_SHARE * W * H:
            continue
        in_band = cy > H * (1 - HEADER_BAND) or cy < H * FOOTER_BAND
        if in_band and _sig(box) in repeated:
            continue  # letterhead logo
        if cy > H * 0.88 and w / max(h, 1) >= 2.0 and area < 0.05 * W * H:
            continue  # a wordmark strip at the very top
        out.append(box)
    return out


def code_y(page, code: str) -> float | None:
    """Vertical position (PDF points, top of the text) of the first printing of the code on the page."""
    from .items import normalize_code

    tp = page.get_textpage()
    try:
        n = tp.count_chars()
        for form in dict.fromkeys([code, normalize_code(code) or code, (normalize_code(code) or code).replace("-", "")]):
            s = tp.search(form, match_case=False)
            hit = s.get_next()
            while hit:
                i, k = hit
                # 4 Oct 2026 (Houston): whole codes only -- KMDL-501-LT must not be found inside DKMDL-501-LT.
                before = tp.get_text_range(i - 1, 1) if i > 0 else ""
                after = tp.get_text_range(i + k, 1) if i + k < n else ""
                if not (before[:1].isalnum() or before[:1] in "-." or after[:1].isalnum()
                        or (after[:1] in "-." and tp.get_text_range(i + k + 1, 1)[:1].isalnum())):
                    return tp.get_charbox(i)[3]
                hit = s.get_next()
    finally:
        tp.close()
    return None


def pick(boxes: list[tuple], code: str | None, codes_y: dict[str, float]) -> list[tuple]:
    """The photos that belong to `code` on a page whose item codes print at `codes_y`."""
    if not boxes:
        return []
    mine = boxes
    if code in codes_y and len(codes_y) > 1:
        ys = sorted(codes_y.values(), reverse=True)
        top = codes_y[code]
        below = [y for y in ys if y < top]
        upper = top + 30 if top < max(ys) else float("inf")
        lower = (below[0] + 30) if below else float("-inf")
        mine = [bx for bx in boxes if lower < (bx[1] + bx[3]) / 2 <= upper]
    elif code not in codes_y and len(codes_y) > 1:
        return []  # several items on the page and this one's code is not printed: no guess
    if not mine:
        return []
    main = max(mine, key=lambda bx: (bx[2] - bx[0]) * (bx[3] - bx[1]))
    # detail views stacked in the same column go with the main photo
    return [bx for bx in mine if min(bx[2], main[2]) - max(bx[0], main[0]) > 0.3 * min(bx[2] - bx[0], main[2] - main[0])]


def _is_blank_crop(img) -> bool:
    """True when the crop is a flat block of colour, not a photograph.

    16 Oct 2026 (Summit House): SPK-301-DL.jpg shipped as a solid black banner,
    because pick() takes the largest image on the page and nothing ever looks at
    the result. Measured over 36 real crops from the 15 Oct runs: the highest
    dominant-bucket share of a genuine product photo was 92.3% (LT-0200 factory
    page), while the black banner was 98.3% with a mean luminance of 4/255. Only a DARK flat block is rejected: a bright one (LA-903, LT-17) is a real photo on a white ground. Both
    conditions are required - plenty of good crops are "mostly white" because
    spec sheets put products on a white ground (DF-901 is 90.6% at mean 251).
    """
    h = img.convert("L").histogram()
    n = sum(h) or 1
    dominant = max(sum(h[i:i + 16]) for i in range(0, 256, 16)) / n
    mean = sum(i * c for i, c in enumerate(h)) / n
    return dominant >= 0.95 and mean < 40


def render_crop(page, boxes: list[tuple], dest: Path) -> Path | None:
    W, H = page.get_size()
    l = max(0.0, min(b[0] for b in boxes) - PAD_PT)
    bt = max(0.0, min(b[1] for b in boxes) - PAD_PT)
    r = min(W, max(b[2] for b in boxes) + PAD_PT)
    t = min(H, max(b[3] for b in boxes) + PAD_PT)
    scale = min(6.0, max(2.0, TARGET_PX / max(r - l, t - bt, 1)))
    img = page.render(scale=scale, crop=(l, bt, W - r, H - t)).to_pil().convert("RGB")
    if _is_blank_crop(img):
        return None   # a banner or blank panel, not the product: fall back to the redacted page
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=90)
    return dest


def crop_items(src: Path, items: list[dict], out_dir: Path,
               texts_by_page: dict[int, str] | None = None,
               redacted_pdf: Path | None = None, page_index=None) -> dict[str, Path]:
    """items: [{"code", "pages": [1-based]}] of ONE document -> {code: crop path} for the items that have a photo."""
    import pypdfium2 as pdfium

    from .project_name import dropbox_safe

    out: dict[str, Path] = {}
    pdf = pdfium.PdfDocument(str(src))
    # The crop is rendered from the redacted copy when there is one; boxes are
    # still found on the original, whose layout analysis is the known-good one.
    rpdf = None
    if redacted_pdf is not None and page_index is not None:
        try:
            if Path(redacted_pdf).exists():
                rpdf = pdfium.PdfDocument(str(redacted_pdf))
        except Exception:  # noqa: BLE001 - no redacted copy: handled below
            rpdf = None
    try:
        repeated = repeated_marks(pdf)
        codes = [it["code"] for it in items if it.get("code")]
        cache: dict[int, tuple] = {}
        texts_by_page = texts_by_page or {}
        drawing_page_flags: dict[int, bool] = {}
        for it in items:
            for p in it.get("pages") or []:
                if not isinstance(p, int) or not 1 <= p <= len(pdf):
                    continue
                if p not in cache:
                    page = pdf[p - 1]
                    try:
                        W, H = page.get_size()
                        rot = page.get_rotation()
                        ys = {c: y for c in codes if (y := code_y(page, c)) is not None}
                    finally:
                        page.close()
                    boxes = candidates(page_images(pdf, p - 1), W, H, repeated) if rot == 0 else []
                    cache[p] = (boxes, ys, W * H)
                    share = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) / max(W * H, 1)
                    drawing_page_flags[p] = is_drawing_page(pdf, p - 1, texts_by_page.get(p, ""), share)
                boxes, ys = cache[p][0], cache[p][1]
                chosen = pick(boxes, it["code"], ys)
                if not chosen:
                    continue
                # 11 Oct 2026 (Hotel Vin GR-501): on an engineering drawing the
                # only embedded rasters are usually the title-block logo and a
                # thumbnail. Cutting one of those out and calling it the product
                # photo is worse than having none -- and the whole page goes to
                # the factory as the drawing anyway. Take a crop here only when
                # it is big enough to be the product.
                if drawing_page_flags.get(p):
                    page_area = max(cache[p][2] if len(cache[p]) > 2 else 0, 1)
                    share = sum((b[2] - b[0]) * (b[3] - b[1]) for b in chosen) / page_area
                    if share < DRAW_MIN_CROP_SHARE:
                        continue
                dest = out_dir / f"{dropbox_safe(it['code'], 'ITEM')}.jpg"
                if redacted_pdf is not None and page_index is not None:
                    # Never cut from the original: the box can take in a logo
                    # or a name sitting beside the product (FFE-022-0, 11 Oct).
                    try:
                        ridx = page_index(p)
                    except Exception:  # noqa: BLE001
                        ridx = None
                    if not rpdf or not ridx or not 1 <= ridx <= len(rpdf):
                        continue   # the redactor dropped the page: no crop
                    page = rpdf[ridx - 1]
                else:
                    page = pdf[p - 1]
                try:
                    made = render_crop(page, chosen, dest)
                    if made is not None:
                        out[it["code"]] = made
                finally:
                    page.close()
                break
    finally:
        pdf.close()
        if rpdf is not None:
            rpdf.close()
    return out


# --------------------------------------------------------------------------
# Is this page an engineering drawing, or a page with a product photo on it?
#
# 11 Oct 2026 (Hotel Vin Guestroom): the factory got GR-501 DRAWING 1.jpg --
# a spec sheet the vision model had called a drawing -- while the real CAD
# elevations for 8 of 12 items were never flagged at all. Claude's answer
# varies run to run and the image payload cap can drop the very page that
# carries the drawing, so there has to be a reading of the page itself that
# does not depend on a model.
#
# The signal is how a draughtsman writes: dimension strings are turned on
# their side to run along vertical extension lines. Nothing else in these
# documents sets text at an angle. Measured over 218 pages of the ten RFQs
# run on 10-11 Oct:
#
#   engineering drawings (10 pages)        9 .. 94 rotated text runs
#   Bloom priced line-item tables (6)      0
#   photo / presentation pages (3)         0
#   manufacturer spec sheets (19)          0
#
# No overlap. The price tables matter most: they carry Bloom's unit prices
# and their DIMENSIONS column trips any "lots of measurements" rule, so a
# text-only test would have sent Bloom's prices to the factory as a picture.
#
# A drawing laid out with purely horizontal dimension text would score zero,
# so a second path accepts a page that is dense in vector strokes, carries
# plenty of measurements and is not covered in photographs. A drawing that is
# itself a scan -- no text objects, no path objects -- is invisible to both;
# that page still relies on the model and on add_title_block_pages.

DRAW_MIN_ROT = 4          # rotated text runs: drawings score 9+, nothing else scores any
DRAW_MIN_DIMS = 3         # corroboration, so a sideways watermark alone is not a drawing
DRAW_MIN_PATHS = 150      # vector strokes, for a drawing dimensioned horizontally
DRAW_FALLBACK_DIMS = 8
DRAW_MAX_PHOTO = 0.08     # a page this covered in photographs is a presentation page
DRAW_MIN_CROP_SHARE = 0.010   # on a drawing page, a smaller mark is a logo, not the product

_DIM_RE = None


def _dim_re():
    """Measurements as a drawing prints them: 12", 14 1/4", 3'-0", O558, 108mm."""
    global _DIM_RE
    if _DIM_RE is None:
        import re
        _DIM_RE = re.compile(
            r'\d+\s*(?:[-\u2013]\s*)?(?:\d+\s*/\s*\d+|[\u00bc\u00bd\u00be\u2150-\u215e])?\s*'
            r'(?:["\u201d\u2033]|\'\')'
            r"|\d+\s*['\u2019\u2032]\s*[-\u2013]?\s*\d*\s*(?:[\"\u201d\u2033])?"
            r'|\u00d8\s*\d+|\bDIA\.?\s*\d+|\b\d+\s*(?:mm|cm)\b', re.I)
    return _DIM_RE


def page_geometry(pdf, index: int) -> dict:
    """Rotated text runs and vector stroke count for one page (0-based)."""
    import pypdfium2.raw as pdfium_c

    page = pdf[index]
    try:
        rot = texts = 0
        for o in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=4):
            texts += 1
            try:
                m = o.get_matrix()
                a, b, c, d = m.a, m.b, m.c, m.d
            except Exception:  # noqa: BLE001 - an object without a readable matrix is not evidence
                continue
            scale = max(abs(a), abs(b), abs(c), abs(d), 1e-9)
            if max(abs(b), abs(c)) / scale > 0.25:
                rot += 1
        paths = sum(1 for _ in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH], max_depth=4))
        return {"rotated_text": rot, "texts": texts, "paths": paths}
    except Exception:  # noqa: BLE001 - an unreadable page is simply not evidence of a drawing
        return {"rotated_text": 0, "texts": 0, "paths": 0}
    finally:
        try:
            page.close()
        except Exception:  # noqa: BLE001
            pass


def is_drawing_page(pdf, index: int, text: str, photo_share: float = 0.0) -> bool:
    """True when page `index` (0-based) reads as an engineering drawing."""
    dims = len(_dim_re().findall(text or ""))
    g = page_geometry(pdf, index)
    if g["rotated_text"] >= DRAW_MIN_ROT and dims >= DRAW_MIN_DIMS:
        return True
    return (g["paths"] >= DRAW_MIN_PATHS and dims >= DRAW_FALLBACK_DIMS
            and photo_share < DRAW_MAX_PHOTO)


MIN_TEXTS_FOR_AN_OPINION = 10   # fewer than this and the page is a scan: no opinion


def reads_as_not_a_drawing(pdf, index: int, text: str) -> bool:
    """Positive evidence that page `index` (0-based) is NOT an engineering
    drawing: it has real text objects, none set at an angle, few vector
    strokes and almost no measurements.

    Deliberately one-sided. A scanned drawing carries no text objects and is
    exempt, so this never contradicts the model on a page it cannot read.
    """
    g = page_geometry(pdf, index)
    if g["texts"] < MIN_TEXTS_FOR_AN_OPINION:
        return False
    dims = len(_dim_re().findall(text or ""))
    return (g["rotated_text"] == 0 and g["paths"] < DRAW_MIN_PATHS
            and dims < DRAW_FALLBACK_DIMS)


def not_drawing_pages_of(src, pages: list[int], texts: list[str] | None = None) -> list[int]:
    """Which of `pages` (1-based) positively read as something other than a drawing."""
    import pypdfium2 as pdfium

    texts = texts or []
    out = []
    try:
        pdf = pdfium.PdfDocument(str(src))
    except Exception:  # noqa: BLE001
        return out
    try:
        for p in pages:
            if not isinstance(p, int) or not 1 <= p <= len(pdf):
                continue
            t = texts[p - 1] if 0 < p <= len(texts) else ""
            if reads_as_not_a_drawing(pdf, p - 1, t):
                out.append(p)
    finally:
        pdf.close()
    return sorted(set(out))


def drawing_pages_of(src, pages: list[int], texts: list[str] | None = None) -> list[int]:
    """Which of `pages` (1-based) of the PDF at `src` are engineering drawings."""
    import pypdfium2 as pdfium

    texts = texts or []
    found = []
    try:
        pdf = pdfium.PdfDocument(str(src))
    except Exception:  # noqa: BLE001 - unreadable document: say nothing rather than guess
        return found
    try:
        rep = repeated_marks(pdf)
        for p in pages:
            if not isinstance(p, int) or not 1 <= p <= len(pdf):
                continue
            page = pdf[p - 1]
            try:
                W, H = page.get_size()
            finally:
                page.close()
            boxes = candidates(page_images(pdf, p - 1), W, H, rep)
            share = sum(((b[2] - b[0]) * (b[3] - b[1])) / max(W * H, 1) for b in boxes)
            t = texts[p - 1] if 0 < p <= len(texts) else ""
            if is_drawing_page(pdf, p - 1, t, share):
                found.append(p)
    finally:
        pdf.close()
    return sorted(set(found))


def render_factory_page(factory_pdf: Path, index: int, dest: Path, width: int = 1600) -> Path | None:
    """Page `index` (1-based) of the redacted factory PDF as a JPEG, or None when it does not exist."""
    import pypdfium2 as pdfium

    if not factory_pdf or not factory_pdf.exists():
        return None
    pdf = pdfium.PdfDocument(str(factory_pdf))
    try:
        if not 1 <= index <= len(pdf):
            return None
        page = pdf[index - 1]
        try:
            w, h = page.get_size()
            img = page.render(scale=min(4.0, width / max(w, h, 1))).to_pil().convert("RGB")
        finally:
            page.close()
    finally:
        pdf.close()
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=85)
    return dest
