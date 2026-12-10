#!/usr/bin/env python3
"""Diagnostic: check vertical_lines and detection after pipeline fix."""
import sys, tempfile, json
from pathlib import Path
sys.path.insert(0, "/app")

from redactor2.read import render_pages, read_page, text_layer, dedupe
from redactor2 import geom, units, detect
from redactor2.locate import blocks, Index

pdf_path = Path("/app/elene_test.pdf")
with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    pngs, dpis = render_pages(pdf_path, out)

    # Simulate pipeline merge for page 5
    png5 = pngs[4]
    pr = read_page(png5, 5)
    tl_words, quality, cid = text_layer(pdf_path, 5, dpis[5])

    # Merge like pipeline does (with our fix)
    ocr_boxes = [w.box() for w in pr.words]
    extra = [t for t in tl_words
             if t.source == "text_rot"
             or not any(geom.overlap_frac(t.box(), b) > 0.2
                        or geom.overlap_frac(b, t.box()) > 0.2 for b in ocr_boxes)]
    all_words = dedupe(pr.words + extra)

    rot = [w for w in all_words if getattr(w, 'source', '') == 'text_rot']
    print(f"=== TEXT_ROT WORDS AFTER MERGE: {len(rot)} ===")
    for w in sorted(rot, key=lambda w: (w.x0, w.y0)):
        print(f"  idx={w.idx:>8}  text={w.text:<20}  x0={w.x0:.0f} y0={w.y0:.0f} x1={w.x1:.0f} y1={w.y1:.0f}")

    # Check vertical_lines
    vlines = geom.vertical_lines(all_words)
    print(f"\n=== VERTICAL_LINES: {len(vlines)} lines ===")
    for i, line in enumerate(vlines):
        texts = [w.text for w in line]
        print(f"  Line {i} ({len(line)}w): {' '.join(texts)}")
        for w in line:
            print(f"    idx={w.idx:>8} text={w.text:<15} x=({w.x0:.0f},{w.x1:.0f}) y=({w.y0:.0f},{w.y1:.0f})")

    # Check find_localities
    print(f"\n=== FIND_LOCALITIES ON EACH VERTICAL LINE ===")
    for i, line in enumerate(vlines):
        locs = units.find_localities(line)
        texts = [w.text for w in line]
        print(f"  Line {i}: {' | '.join(texts)} -> locs={locs}")

    # Check what Index.find sees
    print(f"\n=== INDEX.FIND for 'NAPA VALLEY' ===")
    idx = Index(all_words)
    for query in ["NAPA VALLEY", "Napa Valley", "NAPA", "VALLEY"]:
        hits = idx.find(query)
        print(f"  '{query}': {len(hits)} hits")
        for h in hits[:3]:
            print(f"    words: {[w.text for w in h]}")

print("\nDone.")
