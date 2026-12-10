"""
L1 READ -- turn each page into a word list with boxes.

Everything downstream matches against THIS, not against the PDF's text layer.
That choice comes straight from the archive: of 26 real RFQs, roughly a third
have a text layer that is scrambled (Hotel Renew: every character shifted by 31),
missing letter pairs (#13 binder: "Ligh ng", "kuzcoligh ng.com"), CID-encoded,
column-shuffled, or absent entirely (Syracuse). A name search over the text layer
would have missed the Vanguard Theory email on every page of Hotel Renew.

Four OCR passes, each earning its place from a specific failure:
  normal      the bulk of the text
  rotated     vertical CAD title blocks (Pierre & Co, AMERISTAR)
  faint       pale grey headers -- ABSOLUTE PROCUREMENT was the largest thing on
              the Elene title page and invisible to every other pass
  inverted    text knocked out of a dark bar, which layout analysis discards
              before recognition

The text layer is still read, but only as a supplement, and only when it scores
as trustworthy.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps

MIN_CONF = 45          # tesseract confidence floor
FAINT_PASS_MIN_INK = 0.002


@dataclass
class Word:
    text: str
    x0: int
    y0: int
    x1: int
    y1: int
    page: int
    source: str          # ocr | ocr_rot90 | ocr_rot270 | ocr_faint | ocr_invert | text_layer
    conf: float = 0.0
    line: int = -1

    def box(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class PageRead:
    page: int
    width: int
    height: int
    dpi: int
    words: list[Word] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    text_layer_quality: float = 0.0
    text_layer_used: bool = False
    notes: list[str] = field(default_factory=list)


def render_pages(pdf_path: Path, out_dir: Path, dpi: int = 300) -> list[Path]:
    """Render to PNG files on disk.

    On disk, not in memory: logo_sweep held every page as a PIL image at once,
    roughly 11 MB of raw pixels per page, which is ~450 MB on a 40-page file on
    a box that also runs n8n.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(len(doc)):
            p = out_dir / f"page_{i + 1:04d}.png"
            if not p.exists():
                img = doc[i].render(scale=dpi / 72).to_pil().convert("RGB")
                img.save(p, format="PNG", optimize=False)
                img.close()
            paths.append(p)
    finally:
        doc.close()
    return paths


def _ocr(img: Image.Image, source: str, page: int,
         transform=None) -> list[Word]:
    import pytesseract
    try:
        d = pytesseract.image_to_data(img, config="--psm 3", timeout=120,
                                      output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    words: list[Word] = []
    n = len(d["text"])
    for i in range(n):
        t = str(d["text"][i]).strip()
        if not t:
            continue
        try:
            conf = float(d["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < MIN_CONF:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        box = (x, y, x + w, y + h)
        if transform:
            box = transform(box)
        line = d["block_num"][i] * 1000 + d["line_num"][i]
        words.append(Word(t, box[0], box[1], box[2], box[3], page, source,
                          conf, line))
    return words


def _faint_variant(img: Image.Image) -> Image.Image | None:
    """Stretch contrast so pale grey text becomes readable."""
    g = ImageOps.grayscale(img)
    a = np.asarray(g)
    faint = ((a > 170) & (a < 245)).mean()
    if faint < FAINT_PASS_MIN_INK:
        return None
    return ImageOps.autocontrast(g, cutoff=(0, 40)).point(
        lambda v: 0 if v < 210 else 255)


def _dark_panels(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Find dark rectangles big enough to hold reversed-out text."""
    g = np.asarray(ImageOps.grayscale(img))
    H, W = g.shape
    dark = g < 90
    if dark.mean() < 0.005:
        return []
    rows = np.where(dark.mean(axis=1) > 0.30)[0]
    if rows.size == 0:
        return []
    panels, start, prev = [], rows[0], rows[0]
    for r in rows[1:]:
        if r - prev > 5:
            if prev - start > 8:
                panels.append((0, int(start), W, int(prev)))
            start = r
        prev = r
    if prev - start > 8:
        panels.append((0, int(start), W, int(prev)))
    return panels[:8]


def _has_vertical_text(img: Image.Image) -> bool:
    """Cheap check for a vertical title block before paying for a rotated pass.

    Looks for tall narrow ink columns in the outer margins -- where CAD title
    blocks live. A full rotated OCR costs ~5s a page and finds nothing on a
    normal page, so it has to earn its place.
    """
    g = np.asarray(ImageOps.grayscale(img))
    H, W = g.shape
    ink = g < 200
    for x0, x1 in ((0, int(W * 0.14)), (int(W * 0.86), W)):
        strip = ink[:, x0:x1]
        if strip.size and strip.mean() > 0.02:
            col = strip.mean(axis=0)
            if col.size and float(col.max()) > 0.25:
                return True
    return False


def read_page(png: Path, page_no: int, want_rotated: bool = True) -> PageRead:
    img = Image.open(png).convert("RGB")
    W, H = img.size
    pr = PageRead(page=page_no, width=W, height=H, dpi=0)

    pr.words += _ocr(img, "ocr", page_no)

    if want_rotated and _has_vertical_text(img):
        # Map boxes found in the rotated image back onto the ORIGINAL page.
        # Getting W and H the wrong way round here is silent and dangerous: on a
        # landscape drawing sheet the box lands off-page, so the name stays
        # readable while the report claims it was painted.
        #
        # rotate(-90) (clockwise): original (x, y) -> rotated (H - y, x)
        #   so back:  x = ny,  y = H - nx
        r90 = img.rotate(-90, expand=True)
        pr.words += _ocr(r90, "ocr_rot90", page_no,
                         transform=lambda b: (b[1], H - b[2], b[3], H - b[0]))
        # rotate(90) (anticlockwise): original (x, y) -> rotated (y, W - x)
        #   so back:  x = W - ny,  y = nx
        r270 = img.rotate(90, expand=True)
        pr.words += _ocr(r270, "ocr_rot270", page_no,
                         transform=lambda b: (W - b[3], b[0], W - b[1], b[2]))
        pr.notes.append("rotated OCR pass ran (vertical text suspected)")

    # Clamp: a transform slip or an OCR artefact must never produce a box
    # outside the page, which would paint nothing and report success.
    for w in pr.words:
        w.x0, w.x1 = max(0, min(W, w.x0)), max(0, min(W, w.x1))
        w.y0, w.y1 = max(0, min(H, w.y0)), max(0, min(H, w.y1))
    pr.words = [w for w in pr.words if w.x1 > w.x0 and w.y1 > w.y0]

    faint = _faint_variant(img)
    if faint is not None:
        pr.words += _ocr(faint.convert("RGB"), "ocr_faint", page_no)
        pr.notes.append("faint-text OCR pass ran")

    for (px0, py0, px1, py1) in _dark_panels(img):
        crop = ImageOps.invert(ImageOps.grayscale(
            img.crop((px0, py0, px1, py1)))).convert("RGB")
        pr.words += _ocr(crop, "ocr_invert", page_no,
                         transform=lambda b, ox=px0, oy=py0:
                         (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy))

    pr.words = _dedupe(pr.words)
    img.close()
    return pr


def _dedupe(words: list[Word]) -> list[Word]:
    """Drop near-identical words found by more than one pass."""
    kept: list[Word] = []
    seen: dict[tuple, Word] = {}
    for w in words:
        key = (w.text.lower(), w.x0 // 12, w.y0 // 12)
        prev = seen.get(key)
        if prev is None or w.conf > prev.conf:
            seen[key] = w
    for w in seen.values():
        kept.append(w)
    kept.sort(key=lambda w: (w.y0, w.x0))
    return kept


# ---------------------------------------------------------------- text layer

_WORDY = re.compile(r"^[A-Za-z]{2,}$")
COMMON = {"the", "and", "for", "with", "all", "must", "shall", "per", "item",
          "from", "not", "this", "page", "manufacturer", "designer", "finish",
          "lighting", "fixture", "project", "approval", "quantity", "provide"}


def text_layer(pdf_path: Path, page_no: int, dpi: int) -> tuple[list[Word], float]:
    """Read the PDF's own text layer and score how much to trust it.

    Score is the share of alphabetic tokens that look like real words. Hotel
    Renew scores near zero (every character shifted), the #13 binder scores low
    (missing letter pairs), a clean file scores high.
    """
    try:
        import pdfplumber
    except Exception:
        return [], 0.0
    scale = dpi / 72.0
    words: list[Word] = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_no - 1 >= len(pdf.pages):
                return [], 0.0
            page = pdf.pages[page_no - 1]
            for w in page.extract_words(use_text_flow=True):
                t = (w.get("text") or "").strip()
                if not t:
                    continue
                words.append(Word(t, int(w["x0"] * scale), int(w["top"] * scale),
                                  int(w["x1"] * scale), int(w["bottom"] * scale),
                                  page_no, "text_layer", 100.0,
                                  int(w.get("top", 0) // 3)))
    except Exception:
        return [], 0.0

    alpha = [w.text for w in words if _WORDY.match(w.text)]
    if len(alpha) < 8:
        return words, 0.0
    hits = sum(1 for t in alpha if t.lower() in COMMON)
    vowel = sum(1 for t in alpha if re.search(r"[aeiouAEIOU]", t))
    score = 0.5 * min(1.0, hits / max(1, len(alpha)) * 8) + 0.5 * (vowel / len(alpha))
    if any("(cid:" in w.text for w in words):
        score = 0.0
    return words, round(score, 3)


# ------------------------------------------------------------------- images

def inventory_images(pdf_path: Path, dpi: int) -> dict[int, list[dict]]:
    """Embedded images per page, with a content hash.

    The hash is what fixes the page-18 miss: the same Vertie Estudio logo appears
    on three pages as the same embedded image. Classify it once, remove every
    copy.
    """
    out: dict[int, list[dict]] = {}
    try:
        import pdfplumber
    except Exception:
        return out
    scale = dpi / 72.0
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                items = []
                for im in page.images:
                    try:
                        w = float(im["x1"]) - float(im["x0"])
                        h = float(im["bottom"]) - float(im["top"])
                        raw = im.get("stream")
                        digest = ""
                        if raw is not None:
                            try:
                                data = raw.get_data()
                                digest = hashlib.sha256(data).hexdigest()[:16]
                            except Exception:
                                digest = ""
                        items.append({
                            "page": i,
                            "x0": int(float(im["x0"]) * scale),
                            "y0": int(float(im["top"]) * scale),
                            "x1": int(float(im["x1"]) * scale),
                            "y1": int(float(im["bottom"]) * scale),
                            "w_pt": round(w, 1), "h_pt": round(h, 1),
                            "area_frac": round(
                                (w * h) / max(1.0, page.width * page.height), 4),
                            "hash": digest,
                        })
                    except Exception:
                        continue
                out[i] = items
    except Exception:
        return out
    return out


def page_to_dict(pr: PageRead) -> dict:
    d = asdict(pr)
    d["words"] = [asdict(w) for w in pr.words]
    return d
