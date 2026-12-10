#!/usr/bin/env python3
"""Check if grid._clip_all kills the NAPA locality candidate."""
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

    print("Grid info:")
    if grid:
        print("  has_columns: %s" % grid.has_columns)
        if grid.has_columns:
            print("  xs: %s" % grid.xs)
            print("  ys count: %d" % len(grid.ys))
    else:
        print("  No grid")
    print()

    # Test clipping on the NAPA box
    napa_box = (4770, 731, 4870, 1083)
    if grid and grid.has_columns:
        clipped = grid.clip(napa_box)
        print("NAPA box %s -> clipped %s" % (napa_box, clipped))
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            print("  DEGENERATE! Candidate would be dropped!")
        else:
            area_orig = (napa_box[2]-napa_box[0]) * (napa_box[3]-napa_box[1])
            area_clip = (clipped[2]-clipped[0]) * (clipped[3]-clipped[1])
            print("  Area ratio: %.2f" % (area_clip/area_orig))
    else:
        print("No grid columns, box passes through unchanged")

    # Run match_units and check candidates BEFORE _clip_all
    lines = geom.lines(w, grid)
    lines_with_vert = lines + geom.vertical_lines(w)
    raw_locs = []
    for run_ in units.find_localities(lines_with_vert):
        for part in geom.runs(run_):
            c = detect.make(5, part, "pattern", "locality",
                            context=" ".join(ww.text for ww in run_)[:200],
                            reason="city and state line")
            raw_locs.append(c)
            print("\nRaw locality candidate: text=%r boxes=%s" % (c.text, c.boxes))
            if grid and grid.has_columns:
                for b in c.boxes:
                    clipped = grid.clip(b)
                    print("  box %s -> clipped %s" % (b, clipped))
                    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                        print("  *** DEGENERATE - DROPPED ***")

    # Now run the full match_units and see what comes out
    cands = detect.match_units(w, 5, grid)
    loc_cands = [c for c in cands if c.kind == "locality"]
    print("\nmatch_units output: %d locality candidates" % len(loc_cands))
    for c in loc_cands:
        print("  text=%r boxes=%s" % (c.text, c.boxes))

print("\nDone.")
