from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from .schema import PageData


def crop_model_image(page: PageData, bbox: tuple[float, float, float, float], output_path: Path) -> str | None:
    if not page.image_path:
        return None
    image = Image.open(page.image_path).convert("RGB")
    x0, y0, x1, y1 = bbox
    if max(bbox) <= 1000:
        x0, x1 = x0 / 1000 * image.width, x1 / 1000 * image.width
        y0, y1 = y0 / 1000 * image.height, y1 / 1000 * image.height
    else:
        x0, x1 = x0 / page.width * image.width, x1 / page.width * image.width
        y0, y1 = y0 / page.height * image.height, y1 / page.height * image.height
    pad_x = max(6, (x1 - x0) * 0.04)
    pad_y = max(6, (y1 - y0) * 0.04)
    box = (
        max(0, int(x0 - pad_x)),
        max(0, int(y0 - pad_y)),
        min(image.width, int(x1 + pad_x)),
        min(image.height, int(y1 + pad_y)),
    )
    if box[2] - box[0] < 80 or box[3] - box[1] < 80:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(box).save(output_path, quality=92)
    return str(output_path)


def fallback_page_thumbnail(page: PageData, output_path: Path) -> str | None:
    """Compatibility hook: page screenshots are never product images."""
    return None


def _is_document_image(image: Image.Image) -> bool:
    """Reject embedded spec sheets, even when scaled inside another page.

    OCR runs locally. If screening cannot run, reject the candidate rather
    than substitute a potentially incorrect document image.
    """
    import pytesseract
    try:
        check = ImageOps.contain(image.convert("RGB"), (1800, 1800))
        data = pytesseract.image_to_data(check, config="--psm 11", timeout=30,
                                         output_type=pytesseract.Output.DICT)
        words = [str(t).strip() for t, c in zip(data['text'], data['conf'])
                 if float(c) >= 45 and len(str(t).strip()) >= 2]
        return len(words) >= 25
    except (pytesseract.TesseractError, RuntimeError, OSError):
        return True


def extract_embedded_product_image(
    pdf_path: str | Path,
    page: PageData,
    output_path: Path,
) -> str | None:
    """Extract the largest useful raster from a fixture rendering page.

    Lighting bid packages commonly place the product rendering and the design
    studio logo as separate PDF images. Selecting by pixel area retains the
    product itself without exporting the surrounding title block, callouts, or
    specification table.
    """
    try:
        with pdfium.PdfDocument(str(pdf_path)) as document:
            pdf_page = document[page.number - 1]
            candidates = []
            try:
                for obj in pdf_page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
                    bitmap = obj.get_bitmap()
                    try:
                        image = bitmap.to_pil().copy()
                    finally:
                        bitmap.close()
                    width, height = image.size
                    if min(width, height) < 48 or max(width, height) < 120 or width / height > 8:
                        continue
                    x0, y0, x1, y1 = obj.get_bounds()
                    # Exclude wide, shallow header branding from product candidates.
                    if y0 > page.height * .84 and (y1-y0) < page.height * .12 and (x1-x0) / max(y1-y0, 1) > 3:
                        continue
                    if abs((x1-x0)*(y1-y0)) > page.width*page.height*.8:
                        continue
                    if y1 < page.height * .15:
                        continue  # footer logos
                    if _is_document_image(image):
                        continue
                    candidates.append(image)
                if not candidates:
                    return None
                image = max(candidates, key=lambda im: im.width*im.height).convert("RGB")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                image.thumbnail((1400, 1200))
                image.save(output_path, quality=92)
                return str(output_path)
            finally:
                pdf_page.close()
    except Exception:
        return None


def select_product_page(pages: list[PageData]) -> PageData:
    """Prefer a clean product rendering over spec tables and drawings."""
    priorities = ("rendering", "manufacturer_datasheet", "spec", "drawing")
    for role in priorities:
        match = next((page for page in pages if page.page_role == role), None)
        if match is not None:
            return match
    return pages[0]


def embedded_product_pages(pages: list[PageData]) -> list[PageData]:
    """Order pages most likely to contain a standalone product raster."""
    priority = {"spec": 0, "manufacturer_datasheet": 1, "rendering": 2, "drawing": 3}
    return sorted(pages, key=lambda page: (priority.get(page.page_role, 4), page.number))


def workbook_ready_image(source: str | Path, output_path: Path, size: tuple[int, int] = (360, 220)) -> Path:
    image = Image.open(source).convert("RGB")
    contained = ImageOps.contain(image, size)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(contained, ((size[0] - contained.width) // 2, (size[1] - contained.height) // 2))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=90)
    return output_path


# --- product image selection v2 (rank by size on the page, not pixel count) ---
# A studio wordmark is often a small placement of a very high-resolution raster,
# so pixel area picked logos over renders. Rank by placed area and drop art that
# repeats across the document (branding), sits in a header/footer band, or is tiny.
PRODUCT_IMAGE_V2 = True
_REPEATED_ART_CACHE: dict = {}


def _image_key(image) -> str:
    import hashlib
    return hashlib.md5(image.convert("RGB").tobytes()).hexdigest()


def repeated_art_keys(pdf_path, min_pages: int = 3) -> set:
    """Keys of rasters drawn on >= min_pages pages: logos, borders, title blocks."""
    from pathlib import Path as _Path
    import pypdfium2 as pdfium
    path = _Path(pdf_path)
    try:
        stamp = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        stamp = (str(path), 0, 0)
    if stamp in _REPEATED_ART_CACHE:
        return _REPEATED_ART_CACHE[stamp]
    pages_by_key: dict = {}
    try:
        with pdfium.PdfDocument(str(path)) as document:
            for index in range(len(document)):
                page = document[index]
                try:
                    for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
                        bitmap = obj.get_bitmap()
                        try:
                            image = bitmap.to_pil()
                        finally:
                            bitmap.close()
                        pages_by_key.setdefault(_image_key(image), set()).add(index)
                finally:
                    page.close()
    except Exception:
        return set()
    keys = {key for key, pages in pages_by_key.items() if len(pages) >= min_pages}
    _REPEATED_ART_CACHE[stamp] = keys
    return keys


def extract_embedded_product_image(pdf_path, page, output_path):  # noqa: F811
    import pypdfium2 as pdfium
    from pathlib import Path as _Path
    output_path = _Path(output_path)
    branding = repeated_art_keys(pdf_path)
    try:
        with pdfium.PdfDocument(str(pdf_path)) as document:
            pdf_page = document[page.number - 1]
            best = None
            try:
                for obj in pdf_page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
                    bitmap = obj.get_bitmap()
                    try:
                        image = bitmap.to_pil().copy()
                    finally:
                        bitmap.close()
                    width, height = image.size
                    if min(width, height) < 48 or max(width, height) < 120 or width / height > 8:
                        continue
                    if _image_key(image) in branding:
                        continue                                   # logo / border / title block
                    x0, y0, x1, y1 = obj.get_bounds()
                    placed_w, placed_h = abs(x1 - x0), abs(y1 - y0)
                    placed_area = placed_w * placed_h
                    page_area = max(page.width * page.height, 1)
                    if placed_w < 30 or placed_h < 30 or placed_area < page_area * 0.008:
                        continue                                   # too small on the page to be the product
                    if y0 > page.height * 0.88 or y1 < page.height * 0.12:
                        continue                                   # header / footer band
                    if placed_area > page_area * 0.8:
                        continue                                   # page-sized artwork
                    if _is_document_image(image):
                        continue                                   # an embedded spec sheet
                    if best is None or placed_area > best[0]:
                        best = (placed_area, image)
            finally:
                pdf_page.close()
            if best is None:
                return None
            image = best[1].convert("RGB")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.thumbnail((1400, 1200))
            image.save(output_path, quality=92)
            return str(output_path)
    except Exception:
        return None
