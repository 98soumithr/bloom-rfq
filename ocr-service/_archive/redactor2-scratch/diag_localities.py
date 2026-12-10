#!/usr/bin/env python3
"""Trace find_localities on page 5 vertical lines to find why NAPA VALLEY, CA isn't matching."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "/app")

from redactor2.read import render_pages, read_page, text_layer, dedupe
from redactor2 import geom, units

pdf_path = Path("/app/elene_test.pdf")
with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    pngs, dpis = render_pages(pdf_path, out)

    # Run same merge as pipeline
    png5 = pngs[4]
    pr = read_page(png5, 5)
    tl_words, quality, cid = text_layer(pdf_path, 5, dpis[5])

    ocr_boxes = [w.box() for w in pr.words]
    extra = [t for t in tl_words
             if t.source == "text_rot"
             or not any(geom.overlap_frac(t.box(), b) > 0.2
                        or geom.overlap_frac(b, t.box()) > 0.2 for b in ocr_boxes)]
    all_words = dedupe(pr.words + extra)

    print(f"=== TOTAL WORDS: {len(all_words)}, text_rot: {len([w for w in all_words if w.source == 'text_rot'])} ===")

    # Get vertical lines
    vlines = geom.vertical_lines(all_words)
    print(f"\n=== VERTICAL LINES: {len(vlines)} ===")
    for i, line in enumerate(vlines):
        texts = [w.text for w in line]
        print(f"  Line {i} ({len(line)}w): {texts}")
        for w in line:
            print(f"    text={w.text!r:<20} idx={w.idx} src={w.source} x0={w.x0:.0f} y0={w.y0:.0f}")

    # Call find_localities with vertical lines wrapped in list-of-lists
    print(f"\n=== FIND_LOCALITIES on vertical lines ===")
    locs = units.find_localities(vlines)
    print(f"  Results: {len(locs)}")
    for j, run in enumerate(locs):
        print(f"  Match {j}: {[w.text for w in run]}")

    # Also get horizontal lines and check
    grid = pr.grid
    hlines = geom.lines(all_words, grid)
    print(f"\n=== HORIZONTAL LINES: {len(hlines)} ===")

    # Combine as match_units does
    lines_with_vert = hlines + vlines
    print(f"\n=== FIND_LOCALITIES on lines_with_vert ({len(lines_with_vert)} lines) ===")
    locs2 = units.find_localities(lines_with_vert)
    print(f"  Results: {len(locs2)}")
    for j, run in enumerate(locs2):
        print(f"  Match {j}: {[w.text for w in run]}")

    # Manual trace on the NAPA vertical line
    print(f"\n=== MANUAL TRACE on NAPA line ===")
    napa_line = None
    for line in vlines:
        texts = [w.text.upper() for w in line]
        if "NAPA" in texts or "VALLEY," in texts:
            napa_line = line
            break

    if napa_line:
        print(f"  Found line: {[w.text for w in napa_line]}")
        for i, w in enumerate(napa_line):
            t = w.text.strip()
            ends_comma = t.endswith(",") or t.endswith(".") or t.endswith(":")
            print(f"  [{i}] text={t!r:<20} ends_punct={ends_comma}")
            if ends_comma:
                nxt = napa_line[i+1] if i+1 < len(napa_line) else None
                if nxt:
                    nt = nxt.text.strip()
                    core = nt.rstrip(",.")
                    state_match = units.STATE.match(nt)
                    state_name_match = units.STATE_NAME.match(nt)
                    print(f"    next={nt!r}, core={core!r}, STATE={bool(state_match)}, STATE_NAME={bool(state_name_match)}")
                    if state_match:
                        print(f"    core.isupper()={core.isupper()}")
                    if state_name_match:
                        print(f"    core.isupper()={core.isupper()}, core[:1].isupper()={core[:1].isupper()}")
                    # Check prev word
                    if i > 0:
                        prev_end = napa_line[i-1].text.strip()[-1:] if napa_line[i-1].text.strip() else ""
                        print(f"    prev_end={prev_end!r}, is_list_sep={prev_end in (',', '.', ':')}")
                    print(f"    len(line)={len(napa_line)}, >8={len(napa_line) > 8}")
    else:
        print("  NO NAPA line found!")

print("\nDone.")
