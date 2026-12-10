#!/usr/bin/env python3
"""Trace match_units to see if pattern locality candidates are produced."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "/app")

from redactor2.read import render_pages, read_page, text_layer, dedupe
from redactor2 import geom, units, detect

pdf_path = Path("/app/elene_test.pdf")
with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    pngs, dpis = render_pages(pdf_path, out)

    png5 = pngs[4]
    pr = read_page(png5, 5)
    tl_words, quality, cid = text_layer(pdf_path, 5, dpis[5])

    ocr_boxes = [w.box() for w in pr.words]
    extra = [t for t in tl_words
             if t.source == "text_rot"
             or not any(geom.overlap_frac(t.box(), b) > 0.2
                        or geom.overlap_frac(b, t.box()) > 0.2 for b in ocr_boxes)]
    pr.words = dedupe(pr.words + extra)
    w = pr.words
    grid = pr.grid

    # Call match_units directly
    print(f"=== CALLING match_units on page 5 ({len(w)} words) ===")
    cands = detect.match_units(w, 5, grid)
    print(f"=== match_units returned {len(cands)} candidates ===")

    # Look for locality candidates
    locs = [c for c in cands if c.kind == "locality"]
    print(f"\n=== LOCALITY CANDIDATES: {len(locs)} ===")
    for c in locs:
        print(f"  text={c.text!r:<40} source={c.source:<12} boxes={c.boxes}")
        print(f"    reason={getattr(c, 'reason', '')}")
        print(f"    context={getattr(c, 'context', '')[:100]}")
        print(f"    words={c.words}")

    # Also check what runs() does with the find_localities match
    print(f"\n=== TRACING geom.runs() on locality match ===")
    vlines = geom.vertical_lines(w)
    for line in vlines:
        texts_upper = [w.text.upper() for w in line]
        if "NAPA" in texts_upper:
            print(f"  NAPA line: {[w.text for w in line]}")
            loc_matches = units.find_localities([line])
            for match in loc_matches:
                print(f"  find_localities match: {[w.text for w in match]}")
                runs = geom.runs(match)
                print(f"  runs() produced {len(runs)} runs:")
                for i, run in enumerate(runs):
                    print(f"    Run {i}: {[w.text for w in run]}")
                    for rw in run:
                        print(f"      text={rw.text!r:<15} x0={rw.x0} y0={rw.y0} x1={rw.x1} y1={rw.y1}")

    # Check ALL candidates that touch NAPA/VALLEY/ELENE words
    napa_idxs = set()
    for ww in w:
        if ww.text.upper() in ("NAPA", "VALLEY,", "CA", "THE", "ELENE"):
            napa_idxs.add(ww.idx)

    print(f"\n=== ALL CANDIDATES touching NAPA words (idxs={napa_idxs}) ===")
    for c in cands:
        if any(idx in napa_idxs for idx in c.words):
            print(f"  text={c.text!r:<40} source={c.source:<12} kind={c.kind}")
            print(f"    boxes={c.boxes}")
            print(f"    reason={getattr(c, 'reason', '')}")

print("\nDone.")
