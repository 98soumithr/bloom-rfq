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
"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

REVIEW_COLOURS = {
    "register": (200, 30, 30),
    "pattern": (30, 90, 200),
    "label_value": (200, 130, 0),
    "image_logo": (140, 40, 160),
    "vision_logo": (0, 140, 90),
}


def paint(page_png: Path, boxes: list[tuple[int, int, int, int]],
          out_png: Path, fill: str = "black") -> Path:
    with Image.open(page_png) as img:
        rgb = img.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        for b in boxes:
            x0, y0, x1, y1 = b
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], fill=fill)
        rgb.save(out_png, format="PNG", optimize=False)
    return out_png


def review_page(page_png: Path, cands, out_png: Path) -> Path:
    """Outline every removal on the ORIGINAL page, colour-coded by source.

    Text under a box is still legible here BY DESIGN -- that is the point of a
    review copy. It must never go in the Factory folder, and must never be OCR'd
    to judge redaction quality, because it will report every identity as
    surviving.
    """
    with Image.open(page_png) as img:
        rgb = img.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        for i, c in enumerate(cands, start=1):
            colour = REVIEW_COLOURS.get(c.source, (120, 120, 120))
            x0, y0, x1, y1 = c.box
            draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=colour, width=3)
            draw.text((x0, max(0, y0 - 14)), f"{i}", fill=colour)
        rgb.save(out_png, format="PNG", optimize=True)
    return out_png


def build_pdf(page_pngs: list[Path], out_pdf: Path, cap_mb: float,
              start_dpi: int = 300) -> dict:
    """Write an image-only PDF, compressing in steps until it fits.

    Quality first, then resolution. Never fails the run over size: Sept 4 says
    emit and flag. A PM can split an oversized file; they cannot recover a job
    that produced nothing.
    """
    ladder = [(88, 1.0), (80, 1.0), (72, 0.85), (65, 0.72), (58, 0.6), (50, 0.5)]
    last = {}
    for quality, scale in ladder:
        frames: list[Image.Image] = []
        try:
            for p in page_pngs:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    if scale < 1.0:
                        rgb = rgb.resize(
                            (max(1, int(rgb.width * scale)),
                             max(1, int(rgb.height * scale))), Image.LANCZOS)
                    frames.append(rgb.copy())
            buf = io.BytesIO()
            frames[0].save(buf, format="PDF", save_all=True,
                           append_images=frames[1:],
                           resolution=start_dpi * scale,
                           quality=quality, optimize=True)
        finally:
            for f in frames:
                f.close()
        size_mb = len(buf.getvalue()) / 1e6
        last = {"quality": quality, "scale": scale, "size_mb": round(size_mb, 2)}
        if size_mb <= cap_mb:
            out_pdf.write_bytes(buf.getvalue())
            return {**last, "over_cap": False}
    out_pdf.write_bytes(buf.getvalue())
    return {**last, "over_cap": True}
