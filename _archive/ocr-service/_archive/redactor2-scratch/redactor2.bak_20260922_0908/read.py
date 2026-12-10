"""
L1 READ -- turn each page into a word list with exact boxes, plus the page's
structure (cell rulings) and its unexplained ink.

Everything downstream matches against THIS, not against the PDF's text layer.
Of 26 real archive RFQs roughly a third have a text layer that cannot be
trusted: characters shifted by a fixed offset (Hotel Renew hides a design-firm
email on every page), missing letter pairs (#13 binder: "Ligh ng",
"kuzcoligh ng.com"), CID-encoded, column-shuffled, or absent entirely
(Syracuse, 62 MB). A name search over the text layer would have missed the
Vanguard Theory email on every page of Hotel Renew.

Four OCR passes, each earning its place from a specific failure:
  normal    the bulk of the text
  rotated   vertical CAD title blocks (Pierre & Co, AMERISTAR)
  faint     pale grey headers -- ABSOLUTE PROCUREMENT was the largest thing on
            the Elene title page and invisible to every other pass
  inverted  text knocked out of a dark bar, which layout analysis discards
            before recognition

New in this version:

  CID decode      A broken ToUnicode CMap makes pdfplumber emit "(cid:80)"
                  instead of "P". The old code scored such a page 0.0 and threw
                  the whole text layer away. The CID numbers ARE the ASCII
                  codepoints, so one substitution recovers the lot -- six pages
                  of AMERISTAR, carrying three of its six fixture codes.

  deskew          A 2 degree skew on a scan wrecks row reconstruction, which
                  then wrecks every multi-word match. Tesseract's own OSD gives
                  us the angle for free.

  cell rulings    The table grid, from the PDF's vector lines where they exist
                  and from ink projection where they do not. This is what lets
                  every box be clipped to its own cell so none can span columns.

  unread ink      Ink no OCR word accounts for. See geom.unread_ink -- this is
                  the detector for content the system cannot read and therefore
                  cannot currently know it has missed.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from . import geom

MIN_CONF = 45                 # tesseract confidence floor
FAINT_PASS_MIN_INK = 0.002
MAX_SKEW_DEG = 8.0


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
    idx: int = -1        # stable index within the page, used by the vision pass

    def box(self) -> geom.Box:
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
    cid_decoded: bool = False
    skew_deg: float = 0.0
    grid: "geom.CellGrid | None" = None
    unread: list[dict] = field(default_factory=list)
    fingerprint: str = ""
    notes: list[str] = field(default_factory=list)

    def by_index(self) -> dict[int, Word]:
        return {w.idx: w for w in self.words}


# ------------------------------------------------------------------- render

def render_pages(pdf_path: Path, out_dir: Path, dpi: int = 300) -> list[Path]:
    """Render to PNG files on disk, never all in memory at once.

    The old logo_sweep held every page as a PIL image simultaneously, roughly
    11 MB of raw pixels per page, which is ~450 MB on a 40-page file on a box
    that also runs n8n.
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


# ---------------------------------------------------------------------- OCR

def _ocr(img: Image.Image, source: str, page: int, transform=None,
         psm: int = 3) -> list[Word]:
    import pytesseract
    try:
        d = pytesseract.image_to_data(img, config=f"--psm {psm}", timeout=180,
                                      output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    words: list[Word] = []
    for i in range(len(d["text"])):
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
        words.append(Word(t, box[0], box[1], box[2], box[3], page, source, conf,
                          d["block_num"][i] * 1000 + d["line_num"][i]))
    return words


def _skew_angle(img: Image.Image) -> float:
    """Page rotation/skew from Tesseract OSD. Zero on failure, never an error."""
    import pytesseract
    try:
        osd = pytesseract.image_to_osd(img, timeout=30)
    except Exception:
        return 0.0
    m = re.search(r"Rotate:\s*(\d+)", osd)
    if not m:
        return 0.0
    rot = int(m.group(1)) % 360
    return float(rot if rot <= 180 else rot - 360)


def _faint_variant(img: Image.Image) -> Image.Image | None:
    """Stretch contrast so pale grey text becomes readable."""
    g = ImageOps.grayscale(img)
    a = np.asarray(g)
    if ((a > 170) & (a < 245)).mean() < FAINT_PASS_MIN_INK:
        return None
    return ImageOps.autocontrast(g, cutoff=(0, 40)).point(
        lambda v: 0 if v < 210 else 255)


def _color_variant(img: Image.Image) -> Image.Image | None:
    """Coloured text rendered black, for a dedicated OCR pass.

    Hyperlinks are blue. Converted to grey for OCR, blue on white becomes a
    mid-tone that Tesseract reads with low confidence, so on Orleans the
    detection pass read only the bare "@" of "tyson@tsandassociated.com" and
    the rest fell below the confidence floor -- while the verify pass, with
    different settings, could read it. An email is exactly the thing that must
    not slip through, so saturated ink gets its own pass.
    """
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    sat = np.max(a, axis=2) - np.min(a, axis=2)
    colored = (sat > 60) & (np.max(a, axis=2) < 235)
    if colored.mean() < 0.0004 or colored.mean() > 0.25:   # none, or a photo
        return None
    out = np.full(colored.shape, 255, dtype=np.uint8)
    out[colored] = 0
    return Image.fromarray(out).convert("RGB")


def _dark_panels(img: Image.Image) -> list[geom.Box]:
    """Dark rectangles big enough to hold reversed-out text."""
    g = np.asarray(ImageOps.grayscale(img))
    H, W = g.shape
    dark = g < 90
    if dark.mean() < 0.005:
        return []
    rows = np.where(dark.mean(axis=1) > 0.30)[0]
    if rows.size == 0:
        return []
    panels, start, prev = [], int(rows[0]), int(rows[0])
    for r in rows[1:]:
        r = int(r)
        if r - prev > 5:
            if prev - start > 8:
                panels.append((0, start, W, prev))
            start = r
        prev = r
    if prev - start > 8:
        panels.append((0, start, W, prev))
    return panels[:8]


def _has_vertical_text(img: Image.Image) -> bool:
    """Cheap check for a vertical title block before paying for a rotated pass.

    A full rotated OCR costs ~5s a page and finds nothing on a normal page, so
    it has to earn its place. CAD title blocks live in the outer margins.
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


def read_page(png: Path, page_no: int, want_rotated: bool = True,
              deskew: bool = True, psm: int = 3) -> PageRead:
    img = Image.open(png).convert("RGB")

    skew = _skew_angle(img) if deskew else 0.0
    applied = bool(skew) and abs(skew) <= MAX_SKEW_DEG
    if applied:
        img = img.rotate(-skew, expand=False, fillcolor=(255, 255, 255))

    W, H = img.size
    pr = PageRead(page=page_no, width=W, height=H, dpi=0, skew_deg=skew if applied else 0.0)
    if applied:
        pr.notes.append(f"deskewed {skew:.1f} degrees")

    pr.words += _ocr(img, "ocr", page_no, psm=psm)

    if want_rotated and _has_vertical_text(img):
        # Map boxes found in the rotated image back onto the ORIGINAL page.
        # Getting W and H the wrong way round here is silent and dangerous: on
        # a landscape drawing sheet the box lands off-page, so the name stays
        # readable while the report claims it was painted.
        r90 = img.rotate(-90, expand=True)
        pr.words += _ocr(r90, "ocr_rot90", page_no,
                         transform=lambda b: (b[1], H - b[2], b[3], H - b[0]))
        r270 = img.rotate(90, expand=True)
        pr.words += _ocr(r270, "ocr_rot270", page_no,
                         transform=lambda b: (W - b[3], b[0], W - b[1], b[2]))
        pr.notes.append("rotated OCR pass ran (vertical text suspected)")

    colour = _color_variant(img)
    if colour is not None:
        pr.words += _ocr(colour, "ocr_color", page_no, psm=6)
        pr.notes.append("coloured-text OCR pass ran")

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

    # Clamp: a transform slip or an OCR artefact must never produce a box
    # outside the page, which would paint nothing and report success.
    for w in pr.words:
        w.x0, w.x1 = max(0, min(W, w.x0)), max(0, min(W, w.x1))
        w.y0, w.y1 = max(0, min(H, w.y0)), max(0, min(H, w.y1))
    pr.words = [w for w in pr.words if w.x1 > w.x0 and w.y1 > w.y0]
    pr.words = _drop_rotation_artefacts(pr.words)
    pr.words = dedupe(pr.words)

    gray = np.asarray(ImageOps.grayscale(img))
    pr.grid = geom.grid_from_ink(gray)
    pr.unread = geom.unread_ink(gray, pr.words)
    pr.fingerprint = geom.fingerprint(pr.grid, pr.words, W, H)
    img.close()
    reindex(pr)
    return pr


def reindex(pr: PageRead) -> None:
    """Stable reading-order indices. The vision pass answers in these."""
    ordered: list[Word] = []
    for row in geom.rows(pr.words):
        ordered.extend(row)
    for i, w in enumerate(ordered):
        w.idx = i
    pr.words = ordered


def _drop_rotation_artefacts(words: list[Word]) -> list[Word]:
    """Discard rotated-pass words sitting on ink the normal pass already read.

    Re-reading a page at 90 degrees turns ordinary horizontal text into
    plausible-looking nonsense -- "LIGHT" came back as "LHOM", "PROJECT" as
    "LOSrOdd", "ISSUE" as "ANSSI" on the first page of the smoke test. Those
    tokens are not identities and they are not specification; they are the same
    ink read sideways.

    Left in, they do three kinds of damage: they pad the word list sent to the
    vision pass with garbage, they give the register matcher spurious strings to
    fuzzy-match against, and they dominate the word diff. The rotated pass still
    earns its place on CAD title blocks -- but only for ink the normal pass
    could NOT read, which is exactly the test applied here.
    """
    normal = [w for w in words if w.source in ("ocr", "text_layer")]
    rotated = [w for w in words if w.source in ("ocr_rot90", "ocr_rot270")]
    if not rotated or not normal:
        return words
    keep_rot = []
    for r in rotated:
        rb = (r.x0, r.y0, r.x1, r.y1)
        if any(_overlaps(rb, (n.x0, n.y0, n.x1, n.y1)) for n in normal):
            continue
        keep_rot.append(r)
    other = [w for w in words
             if w.source not in ("ocr_rot90", "ocr_rot270")]
    return other + keep_rot


def _overlaps(a, b, frac: float = 0.4) -> bool:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return False
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1])) > frac


def dedupe(words: list[Word]) -> list[Word]:
    """Drop the same word found by more than one pass.

    This used to key on (text, x0 // 12, y0 // 12). The text layer and OCR
    agree to within ~3 px on a clean file, but 3 px that straddles a 12 px
    bucket edge makes one word look like two: on Telluride page 1 only 113 of
    192 text-layer words merged, 79 survived as duplicates, and the page-
    structure pass saw "VENDOR VENDOR CONTACT CONTACT". Same word now means
    same normalised text AND overlapping boxes. The higher-confidence copy
    wins.
    """
    import re as _re
    def key(t: str) -> str:
        return _re.sub(r"[^a-z0-9]", "", t.lower())

    ordered = sorted(words, key=lambda w: -w.conf)
    kept: list[Word] = []
    by_text: dict[str, list[Word]] = {}
    for w in ordered:
        k = key(w.text) or w.text.strip()      # punctuation keys on itself
        if k and any(_overlaps((w.x0, w.y0, w.x1, w.y1),
                               (o.x0, o.y0, o.x1, o.y1), 0.3)
                     for o in by_text.get(k, [])):
            continue
        kept.append(w)
        by_text.setdefault(k, []).append(w)
    kept.sort(key=lambda w: (w.y0, w.x0))
    return kept


# Kept under the old private name: pipeline.py and verify.py import it.
_dedupe = dedupe


# ---------------------------------------------------------------- text layer

_CID = re.compile(r"\(cid:(\d+)\)")
_WORDY = re.compile(r"^[A-Za-z]{2,}$")
COMMON = {"the", "and", "for", "with", "all", "must", "shall", "per", "item",
          "from", "not", "this", "page", "manufacturer", "designer", "finish",
          "lighting", "fixture", "project", "approval", "quantity", "provide"}


def decode_cid(text: str) -> tuple[str, bool]:
    """(cid:80)(cid:82)(cid:79) -> PRO.

    A broken or missing ToUnicode CMap makes pdfplumber emit glyph ids. The ids
    are plain ASCII codepoints, so one substitution recovers the text. These
    pages are NOT scans -- the characters are present and undecoded, and the old
    behaviour of scoring them 0.0 threw away perfectly good text.
    """
    if "(cid:" not in text:
        return text, False
    return _CID.sub(
        lambda m: chr(int(m.group(1))) if 32 <= int(m.group(1)) < 127 else " ",
        text), True


def text_layer(pdf_path: Path, page_no: int, dpi: int) -> tuple[list[Word], float, bool]:
    """Read the PDF's own text layer and score how much to trust it.

    Score is the share of alphabetic tokens that look like real words. Hotel
    Renew scores near zero (every character shifted), the #13 binder scores low
    (missing letter pairs), a clean file scores high. Returns
    (words, score, cid_decoded).
    """
    try:
        import pdfplumber
    except Exception:
        return [], 0.0, False
    scale = dpi / 72.0
    words: list[Word] = []
    cid_seen = False
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_no - 1 >= len(pdf.pages):
                return [], 0.0, False
            page = pdf.pages[page_no - 1]
            for w in page.extract_words(use_text_flow=True):
                t = (w.get("text") or "").strip()
                if not t:
                    continue
                t, did = decode_cid(t)
                cid_seen = cid_seen or did
                t = t.strip()
                if not t:
                    continue
                words.append(Word(t, int(w["x0"] * scale), int(w["top"] * scale),
                                  int(w["x1"] * scale), int(w["bottom"] * scale),
                                  page_no, "text_layer", 100.0,
                                  int(w.get("top", 0) // 3)))
    except Exception:
        return [], 0.0, False

    alpha = [w.text for w in words if _WORDY.match(w.text)]
    if len(alpha) < 8:
        return words, 0.0, cid_seen
    hits = sum(1 for t in alpha if t.lower() in COMMON)
    vowel = sum(1 for t in alpha if re.search(r"[aeiouAEIOU]", t))
    score = 0.5 * min(1.0, hits / max(1, len(alpha)) * 8) + 0.5 * (vowel / len(alpha))
    return words, round(score, 3), cid_seen


def rulings(pdf_path: Path, page_no: int, dpi: int,
            w: int, h: int) -> "geom.CellGrid | None":
    """Table rulings from the PDF's own vector lines.

    pdfplumber already exposes page.lines / page.rects / page.edges, so the cell
    grid on a native page costs nothing and adds no dependency -- which matters,
    since every new library has to be cleared with Jordan.
    """
    try:
        import pdfplumber
    except Exception:
        return None
    scale = dpi / 72.0
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_no - 1 >= len(pdf.pages):
                return None
            page = pdf.pages[page_no - 1]
            # A table rule is LONG. The first build took every edge over 12pt
            # and both sides of every rectangle, so on the Four Seasons
            # Telluride sheets three 11pt checkboxes (FINISH SAMPLE /
            # PROTOTYPE / SHOP DWGS) became nine column lines running the full
            # height of the page. Every box was then clipped to the "cell" its
            # centre fell in, and a full-width instruction line kept only its
            # middle -- "SH████ CRATING". A rule must span at least a tenth of
            # the page in its own direction, and a rectangle contributes only
            # the sides that are that long.
            pw, ph = float(page.width), float(page.height)
            min_v, min_h = ph * 0.10, pw * 0.10
            xs, ys = [], []
            for e in list(page.edges) + list(page.lines):
                x0, x1 = float(e["x0"]), float(e["x1"])
                y0, y1 = float(e["top"]), float(e["bottom"])
                if abs(x1 - x0) < 2 and abs(y1 - y0) >= min_v:
                    xs.append((x0 + x1) / 2)
                elif abs(y1 - y0) < 2 and abs(x1 - x0) >= min_h:
                    ys.append((y0 + y1) / 2)
            for rc in page.rects:
                rx0, rx1 = float(rc["x0"]), float(rc["x1"])
                ry0, ry1 = float(rc["top"]), float(rc["bottom"])
                if ry1 - ry0 >= min_v:
                    xs += [rx0, rx1]
                if rx1 - rx0 >= min_h:
                    ys += [ry0, ry1]
            if len(xs) < 2 and len(ys) < 2:
                return None
            return geom.grid_from_rulings(xs, ys, w, h, scale)
    except Exception:
        return None


# ------------------------------------------------------------------- images

def inventory_images(pdf_path: Path, dpi: int) -> dict[int, list[dict]]:
    """Embedded images per page, with a content hash.

    The hash is what fixes the page-18 miss: the same Vertie Estudio logo
    appears on three pages as the same embedded image. The old logo_sweep asked
    per page at default temperature and got two yes and one no, so page 18
    shipped with the logo on it. Classify once, remove every copy.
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
                                digest = hashlib.sha256(
                                    raw.get_data()).hexdigest()[:16]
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


# ----------------------------------------------------------- buried identity

def mine_metadata(pdf_path: Path) -> list[str]:
    """Identity seeds from surfaces rasterisation throws away.

    Metadata titles carry firm names and initials across the archive
    ("240508 HPB FF&E specs", "Livelle Lighting Package",
    "2301- DELANO MIAMI FFE INDEX"), and mailto: annotations carry addresses
    that may appear nowhere in the visible text. Free, high-precision seeds for
    the register: knowing a firm's initials tells the register what to hunt for.
    """
    seeds: list[str] = []
    try:
        import pikepdf
        with pikepdf.open(str(pdf_path)) as pdf:
            for k, v in (pdf.docinfo or {}).items():
                s = str(v).strip()
                if s and k not in ("/Producer", "/CreationDate", "/ModDate"):
                    seeds.append(s[:160])
            for page in pdf.pages:
                for a in page.get("/Annots", []) or []:
                    try:
                        uri = str(a.get("/A", {}).get("/URI", "")).strip()
                        if uri:
                            seeds.append(uri[:160])
                    except Exception:
                        continue
    except Exception:
        pass
    seen, out = set(), []
    for s in seeds:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:40]


def page_to_dict(pr: PageRead) -> dict:
    d = asdict(pr)
    d["words"] = [asdict(w) for w in pr.words]
    d.pop("grid", None)
    return d
