"""
The redaction criteria.

Deliberately data, not code. Jordan's open decisions (catalogue model numbers,
brand finish references, cut sheets, preambles) are settings here; changing one
does not touch the pipeline. Every report records the version that produced it,
so a run can always be traced back to the rules it ran under.

Override at runtime with REDACTOR_POLICY=/app/redactor2/policy.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT = {
    "version": "5.1",

    # Sept 2026: black, not white. White is indistinguishable from the page,
    # which hides over-redaction from the person reviewing.
    # 30 Nov 2026: light-medium gray #C8C8C8 (Sunny/Jordan) - visible as a
    # redaction but softer than solid black on the factory copy.
    "fill": (200, 200, 200),

    # Entity types removed wherever they appear. Bloom is on this list --
    # Jordan confirmed Bloom's own name and address may be redacted too.
    "remove_entity_types": [
        "design_firm", "procurement_agent", "manufacturer", "vendor_rep",
        "person", "client_hotel_owner", "bloom", "lighting_consultant",
        "competitor_factory",
        # 17 Oct 2026. material_supplier used to be kept, so the factory could
        # read "Hubbardton Forge" on the SYNDICATE spec page -- the one thing
        # this redaction exists to prevent. The register HAD identified it; the
        # policy let it through. The split did not survive inspection: across
        # 49 runs the register recorded 22 distinct material_suppliers, every
        # one a lighting or furnishing brand, and Visual Comfort & Co., BDL
        # Lighting and Possini Euro each appeared BOTH as material_supplier
        # (kept) and as manufacturer (removed) -- the same brand redacted on
        # one job and readable on the next, on the toss of a label. Bloom
        # confirmed the factory never needs a supplier name to source a part.
        "material_supplier",
    ],

    # Structural patterns. Always removed regardless of the register.
    # 21 Sep: dates removed completely (the value; labels stay) and job
    # numbers removed -- the latter ONLY when anchored to a job label.
    "remove_patterns": ["email", "url", "phone", "postal_address", "price",
                        "date", "job_number", "locality"],

    # v5. Protection worked out by rule rather than by a model call, and
    # over-redaction findings that act instead of only being reported.
    "protect_inventory": True,
    # An identity label owns the lines beneath it: name, street, city, state,
    # country, phone, fax, web. Removing the block rather than matching each
    # line's format is what stops a new punctuation habit becoming a leak.
    "remove_contact_blocks": True,
    # Evidence paints; an inference advises. A span named by the page-structure
    # call, a region role, a repeated mark or unread ink needs a second,
    # independent source covering the same words before it is painted. It is
    # always reported either way.
    "guesses_need_a_second_source": True,
    # Ink on a drawing sheet is the drawing. Artwork and unread-ink boxes are
    # flagged there rather than painted, unless a second source agrees.
    "protect_drawing_ink": True,
    # 1-bit encoding for pure line-art pages: smaller and sharper for CAD
    # sheets, ruinous for anything with a photograph. Off until it has been
    # seen to behave on a full package.
    "line_art_1bit": False,
    "agreement_overrides_gates": True,
    "withdraw_over_redaction": True,
    # RapidOCR ships dormant: a second reading pass needs Jordan's clearance
    # under the new-library rule, and the model files are not installed.
    "second_ocr_engine": "",

    # What to do with a whole page, by type.
    #   redact = normal processing
    #   drop   = the page does not reach the factory at all
    "page_actions": {
        "spec_sheet": "redact",
        "drawing": "redact",
        "schedule": "redact",
        "procurement_form": "redact",
        "cover": "redact",
        "blank": "redact",
        "non_lighting": "redact",
        "manufacturer_cutsheet": "redact",   # PENDING Jordan: drop?
        "preamble_terms": "redact",          # PENDING Jordan: drop?
        "bloom_commercial": "drop",          # Bloom's own prices/terms/warranty
    },

    # Spec-adjacent references that identify a brand but also carry information
    # the factory needs. keep | remove.
    "spec_references": {
        "finish_reference": "keep",              # Chemetal 936, Kravet
        "catalog_model_number": "keep",          # CW1241, RL 5086NB
        "technical_standard": "keep",            # UL, ETL, Lutron-compatible
        "job_code_with_firm_initials": "remove",  # DEZLV-24002B, SANMD
        # 21 Sep: a material or component supplier named as what to use or
        # match (Banker Wire SJD-21, Kravet LZ-30335, EmeryAllen lamps) stays
        # whole -- brand, model and product URL. The factory has to source or
        # match it, and supplying a factory with wire mesh cuts Bloom out of
        # nothing. Individual people's contact details still go.
        "material_reference": "keep",
    },
    "keep_material_urls": True,

    # When the decider and the checker cannot agree.
    # remove_and_flag | keep_and_flag
    "uncertain_action": "remove_and_flag",

    # Regions the hard gate protects. Nothing paints inside these -- not
    # adjudication, not a correction round, not another policy setting.
    # Page 14 of the Sunset Station run lost its ITEM code cell, which makes
    # that line unquotable; this is what makes that structurally impossible.
    "keep_roles": ["item_code_cell", "dimension_callout"],
    "enforce_keep_zones": True,

    # Roles whose contents are identity by construction: a factory's data does
    # not live in a letterhead.
    "identity_roles": ["title_block", "letterhead", "footer", "vendor_block",
                       "contact_block", "logo"],

    # Detection breadth.
    "use_page_structure": True,      # the vision call that returns word indices
    "use_repetition": True,          # repeated margin marks
    "inspect_unread_ink": True,      # look at ink no OCR pass could read
    "max_unread_per_page": 3,
    "mine_metadata": True,

    # Verification breadth.
    "verify_word_diff": True,
    "verify_reregistration": True,
    "verify_vision": True,
    "verify_overredaction": True,
    "verify_consistency": True,

    "size_cap_mb": 7.0,
    # POLICY.md fails the run over the cap; Sept 4 said emit and flag. Sept 4
    # wins: a PM can split an oversized file but cannot recover a job that
    # produced nothing.
    "oversize_action": "emit_and_flag",

    "render_dpi": 300,
    "vision_dpi": 150,
    "max_correction_rounds": 2,
    "page_workers": 3,               # pages in flight; OCR and HTTP both release
    # Memory. Pages are capped at max_page_pixels (a 36x48 drawing sheet drops
    # from 144 MP at 300 dpi to ~40 MP), and page reads share a pixel budget so
    # several big pages are never held at once. 22 Sep: Syracuse killed the
    # service with exit 137 before either existed.
    "max_page_pixels": 40_000_000,
    "page_pixel_budget": 48_000_000,
    "retain_job_hours": 120,         # 5 days, per the NDA
}


def load() -> dict:
    p = os.environ.get("REDACTOR_POLICY")
    if p and Path(p).exists():
        cfg = dict(DEFAULT)
        cfg.update(json.loads(Path(p).read_text()))
        return cfg
    return dict(DEFAULT)


def page_action(cfg: dict, page_type: str) -> str:
    return cfg["page_actions"].get(page_type, "redact")
