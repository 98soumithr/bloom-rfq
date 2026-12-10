#!/usr/bin/env python3
"""Trace the NAPA locality candidate through the REAL Elene pipeline."""
import sys, tempfile, json, glob, os
from pathlib import Path
sys.path.insert(0, "/app")

from redactor2.read import render_pages, read_page, text_layer, dedupe
from redactor2 import geom, units, detect, decide, inventory
from redactor2.policy import DEFAULT as DEFAULT_POLICY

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

    # Step 0: Show text_rot words in NAPA area
    print("=== text_rot words (x>4700) ===")
    rot = [ww for ww in w if ww.source == "text_rot" and ww.x0 > 4700]
    for rw in rot:
        print("  %r idx=%d box=%s" % (rw.text, rw.idx, rw.box()))

    # Step 1: match_units
    unit_cands = detect.match_units(w, 5, grid)
    loc_cands = [c for c in unit_cands if c.kind == "locality"]
    print("\n=== match_units: %d locality ===" % len(loc_cands))
    for c in loc_cands:
        print("  text=%r boxes=%s words=%s" % (c.text, c.boxes, c.words))

    # Step 2: Build register (mock with canonical field)
    elene_reg = {
        "entities": [
            {"id": "e1", "type": "client_hotel_owner", "canonical": "The Elene",
             "variants": ["The Elene", "Elene", "THE ELENE"]},
            {"id": "e2", "type": "design_firm", "canonical": "Parts and Labor Design",
             "variants": ["Parts and Labor Design", "Parts and Labor",
                          "Parts & Labor", "PARTS AND LABOR DESIGN"]},
        ],
        "spec_references": [],
        "material_domains": []
    }

    # Step 3: match_register
    reg_cands = detect.match_register(w, elene_reg, 5, grid)
    napa_reg = [c for c in reg_cands if any(b[0] > 4700 for b in c.boxes)]
    print("\n=== match_register: %d total, %d NAPA ===" % (len(reg_cands), len(napa_reg)))
    for c in napa_reg:
        print("  kind=%s src=%s text=%r boxes=%s words=%s" % (c.kind, c.source, c.text, c.boxes, c.words))

    # Step 4: merge_overlaps
    all_cands = reg_cands + unit_cands
    napa_before = [c for c in all_cands if any(b[0] > 4700 for b in c.boxes)]
    loc_before = [c for c in all_cands if c.kind == "locality"]
    print("\n=== Before merge: %d total, %d NAPA, %d locality ===" % (len(all_cands), len(napa_before), len(loc_before)))

    # Check overlap between register and locality candidates
    for rc in napa_reg:
        for lc in loc_cands:
            for rb in rc.boxes:
                for lb in lc.boxes:
                    of1 = geom.overlap_frac(lb, rb)
                    of2 = geom.overlap_frac(rb, lb)
                    print("  overlap: loc_box=%s vs reg_box=%s -> frac(loc,reg)=%.3f frac(reg,loc)=%.3f" % (lb, rb, of1, of2))

    merged = detect.merge_overlaps(all_cands)
    napa_after = [c for c in merged if any(b[0] > 4700 for b in c.boxes)]
    loc_after = [c for c in merged if c.kind == "locality"]
    print("\n=== After merge: %d total, %d NAPA, %d locality ===" % (len(merged), len(napa_after), len(loc_after)))
    for c in napa_after:
        print("  kind=%s src=%s text=%r boxes=%s" % (c.kind, c.source, c.text, c.boxes))
    for c in loc_after:
        if not any(b[0] > 4700 for b in c.boxes):
            print("  LOC non-NAPA: %r" % c.text)

    # Step 5: apply_rules
    policy = dict(DEFAULT_POLICY)
    verdicts = decide.entity_verdicts(elene_reg, policy)
    settled, unclear, audit = decide.apply_rules(merged, policy, elene_reg, verdicts)
    s_napa = [c for c in settled if any(b[0] > 4700 for b in c.boxes)]
    s_loc = [c for c in settled if c.kind == "locality"]
    u_napa = [c for c in unclear if any(b[0] > 4700 for b in c.boxes)]
    print("\n=== apply_rules: settled=%d (NAPA=%d, loc=%d), unclear=%d (NAPA=%d) ===" % (
        len(settled), len(s_napa), len(s_loc), len(unclear), len(u_napa)))
    for c in s_napa:
        print("  SETTLED: kind=%s src=%s text=%r" % (c.kind, c.source, c.text))
    for c in s_loc:
        print("  SETTLED LOC: text=%r boxes=%s" % (c.text, c.boxes))

    # Step 6: Gates
    test = list(settled)
    def cn(lst): return len([c for c in lst if any(b[0] > 4700 for b in c.boxes)])
    def cl(lst): return len([c for c in lst if c.kind == "locality"])

    print("\n=== Gates ===")
    keeps = detect.keep_boxes(pr, {}, set())
    out1, n1 = decide.enforce_keeps(test, {5: keeps})
    print("  enforce_keeps: NAPA %d->%d loc %d->%d" % (cn(test), cn(out1), cl(test), cl(out1)))
    test = out1

    out2, n2 = decide.drop_form_text(test)
    print("  drop_form_text: NAPA %d->%d loc %d->%d" % (cn(test), cn(out2), cl(test), cl(out2)))
    test = out2

    out3, n3 = decide.trim_labels(test, {5: pr})
    print("  trim_labels: NAPA %d->%d loc %d->%d" % (cn(test), cn(out3), cl(test), cl(out3)))
    if cn(out3) < cn(test) or cl(out3) < cl(test):
        for n in n3:
            ns = str(n).lower()
            if any(x in ns for x in ("napa", "valley", "elene", "locality")):
                print("    note: %s" % n)
    test = out3

    out5, n5 = decide.drop_stray_fragments(test)
    print("  drop_stray_fragments: NAPA %d->%d loc %d->%d" % (cn(test), cn(out5), cl(test), cl(out5)))
    test = out5

    out6, n6 = decide.drop_prose_guesses(test, {5: pr}, elene_reg)
    print("  drop_prose_guesses: NAPA %d->%d loc %d->%d" % (cn(test), cn(out6), cl(test), cl(out6)))
    test = out6

    page_types = {5: {"type": "drawing"}}
    out7, n7 = decide.require_second_source(test, page_types, {5: pr})
    print("  require_second_source: NAPA %d->%d loc %d->%d" % (cn(test), cn(out7), cl(test), cl(out7)))
    for n in n7:
        ns = str(n).lower()
        if any(x in ns for x in ("napa", "valley", "elene", "locality")):
            print("    note: %s" % n)
    test = out7

    refs = elene_reg.get("spec_references", [])
    inv = inventory.build(pr, grid, spec_refs=refs)
    out9, n9 = decide.enforce_inventory(test, {5: inv}, {5: pr})
    print("  enforce_inventory: NAPA %d->%d loc %d->%d" % (cn(test), cn(out9), cl(test), cl(out9)))
    test = out9

    final = detect.merge_overlaps(test)
    print("\n=== FINAL: NAPA=%d locality=%d ===" % (cn(final), cl(final)))
    for c in final:
        if any(b[0] > 4700 for b in c.boxes) or c.kind == "locality":
            print("  kind=%s src=%s text=%r boxes=%s" % (c.kind, c.source, c.text, c.boxes))

print("\nDone.")
