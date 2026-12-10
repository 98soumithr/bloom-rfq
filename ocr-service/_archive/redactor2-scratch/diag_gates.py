#!/usr/bin/env python3
"""Trace which gate drops the NAPA locality candidates."""
import sys, tempfile, json
from pathlib import Path
sys.path.insert(0, "/app")

from redactor2.read import render_pages, read_page, text_layer, dedupe
from redactor2 import geom, units, detect, decide, inventory
from redactor2.schema import Candidate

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

    # Get all candidates from match_units
    cands = detect.match_units(w, 5, grid)
    loc_cands = [c for c in cands if c.kind == "locality"]
    print(f"=== match_units locality candidates: {len(loc_cands)} ===")
    for c in loc_cands:
        print(f"  text={c.text!r:<30} source={c.source} kind={c.kind} boxes={c.boxes} words={c.words}")

    # Simulate merge_overlaps
    merged = detect.merge_overlaps(cands)
    loc_merged = [c for c in merged if c.kind == "locality"]
    print(f"\n=== After merge_overlaps: {len(loc_merged)} locality candidates ===")
    for c in loc_merged:
        print(f"  text={c.text!r:<30} source={c.source} kind={c.kind} boxes={c.boxes}")

    # Now simulate apply_rules with default policy
    from redactor2.policy import DEFAULT_POLICY
    policy = dict(DEFAULT_POLICY)
    print(f"\n=== remove_patterns: {policy['remove_patterns']} ===")
    print(f"  'locality' in remove_patterns: {'locality' in policy['remove_patterns']}")

    # Minimal register for testing
    register = {"entities": [], "spec_references": [], "material_domains": []}
    verdicts = decide.entity_verdicts(register, policy)
    settled, unclear, audit = decide.apply_rules(merged, policy, register, verdicts)

    loc_settled = [c for c in settled if c.kind == "locality"]
    loc_unclear = [c for c in unclear if c.kind == "locality"]
    print(f"\n=== apply_rules: {len(loc_settled)} settled, {len(loc_unclear)} unclear locality ===")
    for c in loc_settled:
        print(f"  SETTLED: text={c.text!r:<30} source={c.source}")
    for c in loc_unclear:
        print(f"  UNCLEAR: text={c.text!r:<30} source={c.source}")
    for a in audit:
        if "locality" in str(a).lower() or "napa" in str(a).lower() or "valley" in str(a).lower() or "elene" in str(a).lower():
            print(f"  AUDIT: {a}")

    # Now test each gate individually on the settled locality candidates
    if loc_settled:
        print(f"\n=== Testing gates on locality candidates ===")
        test_cands = list(loc_settled)

        # enforce_keeps
        keeps_by_page = detect.keep_boxes(pr, {}, set())
        from redactor2.decide import enforce_keeps, drop_form_text, trim_labels
        from redactor2.decide import enforce_spec_columns, drop_stray_fragments
        from redactor2.decide import drop_prose_guesses, require_second_source
        from redactor2.decide import drop_tiny_artwork, enforce_inventory

        out1, n1 = enforce_keeps(test_cands, {5: keeps_by_page})
        loc1 = [c for c in out1 if c.kind == "locality"]
        if len(loc1) < len(test_cands):
            print(f"  enforce_keeps: DROPPED {len(test_cands) - len(loc1)} locality cands")
            for n in n1:
                if "locality" in str(n).lower() or "napa" in str(n).lower():
                    print(f"    note: {n}")
        else:
            print(f"  enforce_keeps: OK ({len(loc1)} survive)")
        test_cands = out1

        out2, n2 = drop_form_text(test_cands)
        loc2 = [c for c in out2 if c.kind == "locality"]
        if len(loc2) < len(loc1):
            print(f"  drop_form_text: DROPPED {len(loc1) - len(loc2)} locality cands")
        else:
            print(f"  drop_form_text: OK ({len(loc2)} survive)")
        test_cands = out2

        out3, n3 = trim_labels(test_cands, {5: pr})
        loc3 = [c for c in out3 if c.kind == "locality"]
        if len(loc3) < len(loc2):
            print(f"  trim_labels: DROPPED {len(loc2) - len(loc3)} locality cands")
        else:
            print(f"  trim_labels: OK ({len(loc3)} survive)")
        test_cands = out3

        # enforce_spec_columns needs columns_by_template - skip for now

        out5, n5 = drop_stray_fragments(test_cands)
        loc5 = [c for c in out5 if c.kind == "locality"]
        if len(loc5) < len(loc3):
            print(f"  drop_stray_fragments: DROPPED {len(loc3) - len(loc5)} locality cands")
            for n in n5:
                print(f"    note: {n}")
        else:
            print(f"  drop_stray_fragments: OK ({len(loc5)} survive)")
        test_cands = out5

        out6, n6 = drop_prose_guesses(test_cands, {5: pr}, register)
        loc6 = [c for c in out6 if c.kind == "locality"]
        if len(loc6) < len(loc5):
            print(f"  drop_prose_guesses: DROPPED {len(loc5) - len(loc6)} locality cands")
            for n in n6:
                print(f"    note: {n}")
        else:
            print(f"  drop_prose_guesses: OK ({len(loc6)} survive)")
        test_cands = out6

        page_types = {5: {"type": "drawing"}}
        out7, n7 = require_second_source(test_cands, page_types, {5: pr})
        loc7 = [c for c in out7 if c.kind == "locality"]
        if len(loc7) < len(loc6):
            print(f"  require_second_source: DROPPED {len(loc6) - len(loc7)} locality cands")
            for n in n7:
                if "locality" in str(n).lower() or "napa" in str(n).lower() or "ca" in str(n).lower():
                    print(f"    note: {n}")
        else:
            print(f"  require_second_source: OK ({len(loc7)} survive)")
        test_cands = out7

        # enforce_inventory
        refs = []
        inv = inventory.build(pr, grid, spec_refs=refs)
        out9, n9 = enforce_inventory(test_cands, {5: inv}, {5: pr})
        loc9 = [c for c in out9 if c.kind == "locality"]
        if len(loc9) < len(loc7):
            print(f"  enforce_inventory: DROPPED {len(loc7) - len(loc9)} locality cands")
            for n in n9:
                print(f"    note: {n}")
        else:
            print(f"  enforce_inventory: OK ({len(loc9)} survive)")

        print(f"\n=== FINAL surviving locality candidates: {len(loc9)} ===")
        for c in loc9:
            print(f"  text={c.text!r:<30} boxes={c.boxes}")

print("\nDone.")
