#!/usr/bin/env python3
"""Diagnostic: check text_rot words from text_layer on page 5."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "/app")

from redactor2.read import render_pages, read_page, text_layer, dedupe
from redactor2 import geom, units

pdf_path = Path("/app/elene_test.pdf")
with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    pngs, dpis = render_pages(pdf_path, out)

    # Run text_layer for page 5 to get text_rot words
    tl_words, quality, cid = text_layer(pdf_path, 5, dpis[5])
    rot_tl = [w for w in tl_words if getattr(w, 'source', '') == 'text_rot']
    print(f"=== TEXT_LAYER page 5: quality={quality:.2f}, {len(tl_words)} words, {len(rot_tl)} text_rot ===")

    for w in sorted(rot_tl, key=lambda w: (w.x0, w.y0)):
        print(f"  idx={w.idx:>8}  text={w.text:<20}  x0={w.x0:.0f} y0={w.y0:.0f} x1={w.x1:.0f} y1={w.y1:.0f}")

    # Now simulate what the pipeline does: read_page + text_layer merge
    png5 = pngs[4]
    pr = read_page(png5, 5)
    ocr_words = list(pr.words)

    # Check what OCR found in rotated passes
    ocr_rot = [w for w in ocr_words if 'rot' in getattr(w, 'source', '')]
    print(f"\n=== OCR rotated words: {len(ocr_rot)} ===")
    for w in sorted(ocr_rot, key=lambda w: (w.x0, w.y0))[:30]:
        print(f"  src={w.source:<12} text={w.text:<20} x0={w.x0:.0f} y0={w.y0:.0f} x1={w.x1:.0f} y1={w.y1:.0f}")

    # Merge like pipeline does
    if quality >= 0.45:
        ocr_boxes = [w.box() for w in pr.words]
        extra = [t for t in tl_words
                 if not any(geom.overlap_frac(t.box(), b) > 0.2
                            or geom.overlap_frac(b, t.box()) > 0.2 for b in ocr_boxes)]
        all_words = dedupe(pr.words + extra)
    else:
        all_words = pr.words + tl_words
        all_words = dedupe(all_words)

    rot_final = [w for w in all_words if getattr(w, 'source', '') == 'text_rot']
    print(f"\n=== FINAL MERGED: {len(all_words)} words, {len(rot_final)} text_rot ===")
    for w in sorted(rot_final, key=lambda w: (w.x0, w.y0)):
        print(f"  idx={w.idx:>8}  text={w.text:<20}  x0={w.x0:.0f} y0={w.y0:.0f} x1={w.x1:.0f} y1={w.y1:.0f}")

    # Now check vertical_lines on the merged words
    vlines = geom.vertical_lines(all_words)
    print(f"\n=== VERTICAL_LINES: {len(vlines)} lines ===")
    for i, line in enumerate(vlines):
        texts = [w.text for w in line]
        print(f"  Line {i}: {' '.join(texts)}")

    # Run find_localities on vertical lines
    print(f"\n=== FIND_LOCALITIES ===")
    for i, line in enumerate(vlines):
        locs = units.find_localities(line)
        if locs:
            texts = [w.text for w in line]
            print(f"  Line {i}: {' | '.join(texts)} -> {locs}")

    # Also directly check for NAPA words
    napa = [w for w in all_words if w.text.upper() in ("NAPA", "VALLEY", "VALLEY,", "CA")]
    print(f"\n=== NAPA-related words: {len(napa)} ===")
    for w in napa:
        print(f"  src={w.source:<12} text={w.text:<20} idx={w.idx} x0={w.x0:.0f} y0={w.y0:.0f}")

print("\nDone.")
