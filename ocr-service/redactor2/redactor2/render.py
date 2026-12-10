"""
L5 RENDER -- paint and write the deliverable.

Black, not white: Jordan's Sept 2026 change. White boxes are indistinguishable
from the page, which means over-redaction is invisible to the person checking.
Black makes every removal obvious to Chris, Jenny and the factory.

The output is image-only. No text layer, no metadata, no annotations. That last
part matters more than it sounds: across the archive, identities hide in PDF
metadata titles ("240508 HPB FF&E specs", "Livelle Lighting Package",
"2301- DELANO MIAMI FFE INDEX") and in mailto: link annotations. Rasterising
removes all of it.

One change from the previous build: a candidate carries a LIST of boxes, one
per contiguous run of matched words, and each is painted separately. The old
code merged a whole match into one rectangle, so a phrase whose words sat
either side of a column gap painted a bar across everything between them.
"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

REVIEW_COLOURS = {
    "register": (200, 30, 30),
    "region": (170, 0, 110),
    "pattern": (30, 90, 200),
    "label_value": (200, 130, 0),
    "repetition": (120, 90, 30),
    "image_logo": (140, 40, 160),
    "artwork_logo": (0, 140, 90),
    "unread": (0, 120, 160),
    "correction": (0, 0, 0),
}


def paint(page_png: Path, boxes, out_png: Path, fill = (200, 200, 200)) -> Path:
    with Image.open(page_png) as img:
        rgb = img.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        W, H = rgb.size
        for b in boxes:
            # Normalise first. A box can arrive inverted or off the page (a
            # rotated title block, a crop transform, a page whose dpi differs
            # from the one the box was measured at). Pillow raises
            # "x1 must be greater than or equal to x0" on such a rectangle,
            # which killed a whole job at the render step.
            x0, x1 = sorted((float(b[0]), float(b[2])))
            y0, y1 = sorted((float(b[1]), float(b[3])))
            x0, x1 = max(0.0, min(x0, W)), max(0.0, min(x1, W))
            y0, y1 = max(0.0, min(y0, H)), max(0.0, min(y1, H))
            if x1 > x0 and y1 > y0:
                # A margin. Boxes drawn exactly to a word's outline left the
                # tops of capitals and descenders like "g" readable above and
                # below the bar on Orleans. Vertical margin scales with the
                # text height; horizontal stays tight so neighbours survive.
                my = max(3, int((y1 - y0) * 0.22))
                rx0, ry0 = max(0.0, x0 - 3), max(0.0, y0 - my)
                rx1, ry1 = min(float(W), x1 + 3), min(float(H), y1 + my)
                if rx1 > rx0 and ry1 > ry0:
                    draw.rectangle([rx0, ry0, rx1, ry1], fill=fill)
        rgb.save(out_png, format="PNG", optimize=False)
    return out_png


def review_page(page_png: Path, cands, out_png: Path,
                keeps=None) -> Path:
    """Outline every removal on the ORIGINAL page, colour-coded by source.

    Text under a box is still legible here BY DESIGN -- that is the point of a
    review copy. It must never go in the Factory folder, and must never be
    OCR'd to judge redaction quality, because it will report every identity as
    surviving.

    Protected regions are outlined in green so a reviewer can see what the hard
    gate was defending.
    """
    def _rect(b, pad):
        # Same normalising as paint(). The review copy is drawn after the
        # factory copy, so an inverted box here used to fail the job when the
        # deliverable was already sound.
        x0, x1 = sorted((float(b[0]), float(b[2])))
        y0, y1 = sorted((float(b[1]), float(b[3])))
        x0, y0 = max(0.0, x0 - pad), max(0.0, y0 - pad)
        x1, y1 = min(float(W), x1 + pad), min(float(H), y1 + pad)
        return [x0, y0, x1, y1] if (x1 > x0 and y1 > y0) else None

    with Image.open(page_png) as img:
        rgb = img.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        W, H = rgb.size
        for z in (keeps or []):
            r = _rect(z, 1)
            if r:
                draw.rectangle(r, outline=(0, 160, 60), width=2)
        n = 0
        for c in cands:
            colour = REVIEW_COLOURS.get(c.source, (120, 120, 120))
            for b in c.boxes:
                r = _rect(b, 2)
                if r is None:
                    continue
                n += 1
                draw.rectangle(r, outline=colour, width=3)
                draw.text((r[0], max(0, r[1] - 14)), f"{n}", fill=colour)
        rgb.save(out_png, format="PNG", optimize=True)
    return out_png


def _is_line_art(img, sample: int = 600) -> bool:
    """Black-on-white line work: a CAD sheet, not a photograph.

    Two tests, both cheap: almost every pixel is near-white or near-black, and
    there is almost no colour. A spec page with product photos fails the first;
    a finish board fails the second.
    """
    try:
        import numpy as _np
        a = _np.asarray(img.convert("RGB"), dtype=_np.int16)
        if a.size == 0:
            return False
        # Sample by striding, never by resizing: resampling blends a black
        # line into its white surround and turns pure line work into grey.
        step = max(1, min(a.shape[0], a.shape[1]) // sample)
        a = a[::step, ::step]
        spread = _np.abs(a.max(axis=2) - a.min(axis=2))
        if float((spread > 28).mean()) > 0.02:
            return False                      # coloured content
        g = a.mean(axis=2)
        extreme = float(((g > 225) | (g < 60)).mean())
        # A page that is mostly white with one small photograph still scores
        # well over 0.97, and converting it to 1-bit destroys the photograph:
        # a brass sconce came out as a smear of black hatching. Real line work
        # has almost NO middle tones at all, so the bar is 0.998 -- and a run
        # of grey pixels anywhere disqualifies the page outright.
        if extreme <= 0.998:
            return False
        mid = (g >= 60) & (g <= 225)
        if float(mid.mean()) > 0.002:
            return False
        # a photograph is a CLUSTER of grey, not scattered anti-aliasing
        rows = mid.mean(axis=1)
        return float(rows.max()) < 0.05
    except Exception:
        return False


def build_pdf(page_pngs: list[Path], out_pdf: Path, cap_mb: float,
              start_dpi: int = 300, dpis: list[int] | None = None,
              line_art: bool = False) -> dict:
    """Write an image-only PDF one page at a time, compressing until it fits.

    The first version loaded EVERY page into memory and saved them in one call.
    On a large drawing set that is gigabytes at the final step, after all the
    expensive work is done. Each page is now encoded on its own and the
    single-page PDFs are stitched with pikepdf, so memory holds one page.

    Each page also keeps its own dpi, so a large-format sheet rendered at
    150 dpi comes out at its true physical size rather than shrunk as though
    it were 300.

    Quality first, then resolution. Never fails the run over size: Sept 4 says
    emit and flag. A PM can split an oversized file; they cannot recover a job
    that produced nothing.
    """
    import pikepdf

    ladder = [(88, 1.0), (80, 1.0), (72, 0.85), (65, 0.72), (58, 0.6), (50, 0.5)]
    dpis = dpis or [start_dpi] * len(page_pngs)
    last: dict = {}
    data = b""
    for quality, scale in ladder:
        merged = pikepdf.Pdf.new()
        opened = []
        try:
            for png, d in zip(page_pngs, dpis):
                with Image.open(png) as im:
                    rgb = im.convert("RGB")
                    if scale < 1.0:
                        rgb = rgb.resize((max(1, int(rgb.width * scale)),
                                          max(1, int(rgb.height * scale))), Image.LANCZOS)
                    one = io.BytesIO()
                    # A drawing sheet is black lines on white. JPEG blurs
                    # exactly the thin strokes and small dimension text the
                    # factory has to read, and a large sheet is already down
                    # at 150 dpi. Group 4 keeps such a page SHARPER and
                    # smaller at once, which also keeps more pages under the
                    # size cap instead of dropping resolution for all of them.
                    if line_art and _is_line_art(rgb):
                        bw = rgb.convert("L").point(lambda v: 255 if v > 160 else 0,
                                                    mode="1")
                        bw.save(one, format="PDF", resolution=d * scale)
                        bw.close()
                    else:
                        rgb.save(one, format="PDF", resolution=d * scale,
                                 quality=quality, optimize=True)
                    rgb.close()
                src = pikepdf.open(io.BytesIO(one.getvalue()))
                opened.append(src)
                merged.pages.extend(src.pages)
            buf = io.BytesIO()
            merged.save(buf)
            data = buf.getvalue()
        finally:
            for o in opened:
                o.close()
            merged.close()
        size_mb = len(data) / 1e6
        last = {"quality": quality, "scale": scale, "size_mb": round(size_mb, 2)}
        if size_mb <= cap_mb:
            out_pdf.write_bytes(data)
            return {**last, "over_cap": False}
    out_pdf.write_bytes(data)
    return {**last, "over_cap": True}
