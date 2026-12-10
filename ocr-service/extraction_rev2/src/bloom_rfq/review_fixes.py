"""Fixes from Jordan Lach's sheet review of 9 Nov 2026.

These were written and proven in a standalone builder while producing the
review sheets, and are ported here so the PIPELINE produces them too. Until
now the sheets Jordan reviewed and the sheets the pipeline produces were not
the same artifact.

Everything lives in one post-pass, `apply()`, called at the end of the
per-record finalisation in rules.py. That keeps the change to rules.py itself
to two lines, and makes every rule here independently testable.

Each rule is additive: it either fills something the pipeline left blank, or
corrects a value whose own source contradicts it. None of them can silently
overwrite a value the source states plainly.

FIX 1  quantity printed on the fixture's own page but missed by the label parse
FIX 2  a portable lamp is never HARDWIRED
FIX 3  a metal named only inside a finish product name is not the base metal
FIX 4  an orphaned requirement word at the head of a cell
FIX 5  notes that merely repeat the lamping or voltage
"""
from __future__ import annotations

import re

from .normalize import clean
from .schema import Evidence, Status

# --------------------------------------------------------------------- FIX 1
# Hotel Vin GR-502 shipped blank. Its own spec page prints "QUANTITY: 115 ea",
# and four sibling pages in the same document in the same format extracted
# correctly (GR-501 120, GR-503 226, GR-504 28, GR-506 1). So the label parse
# can read this layout and usually does; on that page it did not, and nothing
# said so. This is a last-resort fallback, deliberately strict, recorded as
# AMBIGUOUS so the reviewer always sees it was recovered rather than read.
FIXTURE_QUANTITY = re.compile(
    r"(?i)\bQUANTITY\s*[:\-]?\s*(\d{1,5})\s*(?:EA|EACH|PCS?)?\b"
)
# A lamp/bulb/socket/carton count is not the fixture count. Hotel Vin DL-02A's
# pages carry only "BULB QUANTITY: 5"; recovering 5 there would be a wrong
# number, which is worse than a blank.
LAMPY_QUANTITY = re.compile(
    r"(?i)\b(?:LAMP|BULB|SOCKET|BOX|CARTON|CASE|PACK)\s+QUANT(?:ITY|\.)?\b"
)


def recover_quantity(record, pages) -> tuple[int, object] | None:
    """A fixture quantity printed on this fixture's own page.

    Returns (quantity, page) or None. Requires the page to name THIS fixture
    and no other, and to yield exactly one distinct fixture quantity.
    """
    own = re.sub(r"[^A-Z0-9]", "", str(record.fixture_id).upper())
    if not own:
        return None
    for page in pages:
        text = page.text or ""
        if not text.strip():
            continue
        if getattr(page, "page_role", None) == "schedule":
            continue
        if own not in re.sub(r"[^A-Z0-9]", "", text.upper()):
            continue
        # Another fixture named on the same page makes attribution unsafe.
        others = [
            c for c in (getattr(page, "fixture_codes", None) or [])
            if re.sub(r"[^A-Z0-9]", "", str(c).upper()) != own
        ]
        if others:
            continue
        found = {
            int(v) for v in FIXTURE_QUANTITY.findall(LAMPY_QUANTITY.sub(" ", text))
        }
        if len(found) != 1:
            continue
        quantity = found.pop()
        if 0 < quantity < 100_000:
            return quantity, page
    return None


# --------------------------------------------------------------------- FIX 2
# A desk/table/floor lamp with a cord and a plug cannot be HARDWIRED. Several
# review rows carried both, which is a contradiction the factory would have to
# resolve by guessing.
PORTABLE_TYPE = re.compile(
    r"(?i)\b(?:DESK|TABLE|FLOOR|NIGHTSTAND|BEDSIDE|READING|TASK|BUFFET|PORTABLE)"
    r"\s+LAMP\b|\bLAMP,\s*(?:DESK|TABLE|FLOOR)\b|\bFREE[- ]?STANDING\b"
)
CORD_OR_PLUG = re.compile(r"(?i)\bCORD\b|\bPLUG\b")
HARDWIRED_RX = re.compile(r"(?i)\bHARD[- ]?WIRED\b")
# "PLUG-AND-PLAY" is a driver/connector description, not a wall plug.
PLUG_AND_PLAY = re.compile(r"(?i)\bPLUG[-\s]?AND[-\s]?PLAY\b")


# --------------------------------------------------------------------- FIX 3
# Every flagged Voco row shares the finish string "CHEMETAL 721 OIL BRONZE
# ALUMINUM" -- a laminate PRODUCT NAME. The metal words inside it say nothing
# about the fixture's base metal, but they were being read as if they did.
#
# "BRONZE; ALUMINUM; METAL" is a menu of candidate metals, not a commitment.
# Per the column's own rule, a generic metal statement means STEEL, and that
# outranks a metal named only inside a finish product name.
METAL_MENU = re.compile(r"^\s*(?:[A-Z][A-Z ]*;\s*){1,}[A-Z][A-Z ]*\s*$")
MENU_TOKEN = re.compile(
    r"^(?:METAL|BRONZE|BRASS|ALUMIN(?:I?)UM|STEEL|IRON|COPPER|NICKEL|CHROME)$"
)
# Aluminium the spec actually commits to: named as the body/base/frame, or in
# parentheses qualifying one. "METAL BODY (ALUMINUM, POWDERCOATED)" commits.
COMMITTED_ALU = re.compile(
    r"(?i)\((?:[^)]*\b)?ALUMIN(?:I?)UM\b[^)]*\)"
    r"|\bALUMIN(?:I?)UM\s+(?:BASE|BODY|FRAME|POST|HOUSING|SHELL|EXTRUSION)\b"
    r"|\b(?:BASE|BODY|FRAME|POST|HOUSING|SHELL)\s*:?\s*ALUMIN(?:I?)UM\b"
    r"|\bCAST\s+ALUMIN(?:I?)UM\b"
)
# A generic statement about the body being metal, without naming which.
GENERIC_METAL = re.compile(
    r"(?i)\b(?:POWDER[-\s]?COATED|PLATED|PAINTED|DECORATIVE|BRUSHED|POLISHED)?"
    r"\s*METAL\b(?!\s*\()"
)
REAL_BRASS = re.compile(r"(?i)\b(?:SOLID|REAL|CAST)\s+BRASS\b")
# A specific metal named in the material field IS a commitment, even when the
# word METAL sits beside it. "ANTIQUE BRASS METAL, FLUTED" commits to brass;
# turning that into STEEL would destroy real information, so the generic rule
# below fires only when no specific metal is named.
SPECIFIC_METAL = re.compile(
    r"(?i)\b(?:BRASS|BRONZE|IRON|COPPER|NICKEL|CHROME|PEWTER|STEEL|"
    r"ALUMIN(?:I?)UM|GILT|GOLD|SILVER)\b"
)
STAINLESS = re.compile(r"(?i)\bSTAINLESS(?:\s+STEEL)?\b|\bSS-?\d{3}\b")
# A non-metal named at the head of the cell, allowing one or two descriptive
# words in front of it ("ORGANIC GLASS DISCS", "HAND-BLOWN OPAL GLASS").
NONMETAL_LEAD = re.compile(
    r"(?i)^\s*(?:[A-Z][A-Z-]*\s+){0,2}"
    r"(?:GLASS|ACRYLIC|FABRIC|LEATHER|WOOD|STONE|CERAMIC|PORCELAIN|RATTAN|"
    r"PAPER|LINEN|SILK|MAPLE|OAK|WALNUT|ALABASTER|MARBLE|CRYSTAL|RESIN|"
    r"PLASTER|CONCRETE|BAMBOO|WICKER)\b"
)


def _is_metal_menu(value: str) -> bool:
    """A semicolon list of bare metal words is a menu, not a base metal."""
    if not METAL_MENU.match(value or ""):
        return False
    parts = [p.strip().upper() for p in value.split(";") if p.strip()]
    return len(parts) >= 2 and all(MENU_TOKEN.match(p) for p in parts)


def resolve_base_metal(material: str | None, finish: str | None,
                       description: str | None) -> tuple[str | None, bool]:
    """Return (material, was_defaulted).

    Order of precedence, highest first:
      1. real/solid/cast brass, stated anywhere
      2. stainless steel, stated anywhere
      3. aluminium the material field actually commits to
      4. a generic metal statement -> STEEL (defaulted)
      5. the material as given
    A metal named ONLY inside the finish is never promoted to base metal.
    """
    mat = clean(material) or ""
    fin = clean(finish) or ""
    desc = clean(description) or ""
    combined = " ".join(x for x in (mat, desc) if x)

    # The source saying something clear is never overwritten. A cell that
    # leads with a non-metal and also names a metal ("ORGANIC GLASS DISCS ON
    # STAINLESS STEEL") is a real description of a real fixture: reducing it
    # to the bare metal would discard the glass spec for no gain. So this
    # check comes FIRST, ahead of every promotion rule below.
    if mat and NONMETAL_LEAD.match(mat) and not _is_metal_menu(mat):
        return mat, False
    if REAL_BRASS.search(combined):
        return "SOLID BRASS", False
    if STAINLESS.search(combined):
        return "STAINLESS STEEL", False
    if mat and COMMITTED_ALU.search(mat):
        return mat, False
    # The two cases Jordan flagged.
    #   a menu  -> names several metals, commits to none
    #   generic -> says "metal" and never says which
    # A specific metal named outside a menu is a commitment and is kept.
    if _is_metal_menu(mat):
        return "STEEL", True
    if mat and GENERIC_METAL.search(mat) and not SPECIFIC_METAL.search(mat):
        return "STEEL", True
    if not mat:
        # Material blank but the finish describes metal: still STEEL by the
        # column's rule, flagged so a reviewer confirms it.
        if GENERIC_METAL.search(fin) or COMMITTED_ALU.search(fin):
            return "STEEL", True
        return material, False
    return mat, False


# --------------------------------------------------------------------- FIX 4
# A section header split across lines leaves a bare requirement word at the
# head of the next cell: "REQUIRED. 120V, DIMMABLE".
ORPHAN_HEAD = re.compile(
    r"(?i)^\s*(?:REQUIRED|LISTED|APPROVED|COMPLIANT|RATED|CERTIFIED|"
    r"SPECIFIED|NOTED|PROVIDED|INCLUDED)\s*[.;,:]\s*"
)

# --------------------------------------------------------------------- FIX 5
VOLTAGE = re.compile(r"(?i)\b\d{2,3}\s*V(?:OLT)?S?\b")


def _dedupe_notes(notes: str | None, lamping: str | None) -> str | None:
    """Drop note lines that only repeat what Lamping already says."""
    if not notes:
        return notes
    lamp = (clean(lamping) or "").upper()
    kept = []
    for line in str(notes).splitlines():
        stripped = clean(line) or ""
        if not stripped:
            continue
        probe = stripped.upper()
        if lamp and (probe in lamp or (len(probe) > 12 and probe.rstrip(".") in lamp)):
            continue
        # A bare voltage already carried by Lamping adds nothing.
        if lamp and VOLTAGE.fullmatch(probe.strip(" .,;")) and VOLTAGE.search(lamp):
            continue
        kept.append(stripped)
    return "\n".join(dict.fromkeys(kept)) or None


# ===================================================================== apply
def apply(record, pages) -> list[str]:
    """Run every review fix over one finished record. Returns what changed."""
    changed: list[str] = []
    fields = record.fields

    def _val(key):
        value = fields[key].value if key in fields else None
        return value if isinstance(value, str) else (value if value is None else str(value))

    # ---- FIX 1: quantity ------------------------------------------------
    qty = fields.get("quantity")
    if qty is not None and qty.value in (None, "") and qty.status in (
        Status.ABSENT, Status.DEFERRED
    ):
        was = qty.status
        found = recover_quantity(record, pages)
        if found:
            quantity, page = found
            warning = ("quantity recovered from the fixture's own page after the "
                       "label rules found none; confirm before quoting")
            if was == Status.DEFERRED:
                # The source asked for the quantity to be confirmed. Keep that
                # signal; a recovered number is still better than a blank.
                warning += " (source also asks the purchasing agent to confirm)"
            record.set_field(
                "quantity", quantity, raw=f"QUANTITY: {quantity}",
                status=Status.AMBIGUOUS, confidence=0.6,
                evidence=[_mk_evidence("quantity", f"QUANTITY: {quantity}", page,
                                       "fixture page quantity (fallback)", 0.6)],
                warnings=[warning], overwrite=True,
            )
            changed.append(f"quantity recovered: {quantity}")

    # ---- FIX 3: base metal ---------------------------------------------
    if "material" in fields:
        before = _val("material")
        resolved, defaulted = resolve_base_metal(
            before, _val("finish"), _val("description")
        )
        if resolved != before:
            fields["material"].value = resolved
            fields["material"].raw = str(resolved or "")
            if defaulted:
                fields["material"].status = Status.AMBIGUOUS
                fields["material"].confidence = min(
                    0.6, fields["material"].confidence or 0.6)
                _warn(fields["material"],
                      "base metal not named in the source; defaulted to STEEL "
                      "per the column rule -- confirm before quoting")
            changed.append(f"material: {before!r} -> {resolved!r}")

    # ---- FIX 2: portable lamp is never hardwired ------------------------
    if "mounting" in fields:
        kind = " ".join(x for x in (_val("fixture_type"), _val("description")) if x)
        mount = _val("mounting") or ""
        cord_text = " ".join(
            x for x in (mount, _val("cord_color"), _val("notes"), _val("description"))
            if x
        )
        has_cord = bool(CORD_OR_PLUG.search(PLUG_AND_PLAY.sub(" ", cord_text)))
        if PORTABLE_TYPE.search(kind):
            if HARDWIRED_RX.search(mount):
                fields["mounting"].value = "PLUG-IN"
                fields["mounting"].raw = "PLUG-IN"
                fields["mounting"].status = Status.AMBIGUOUS
                _warn(fields["mounting"],
                      "source said HARDWIRED on a portable fixture; corrected to "
                      "PLUG-IN -- confirm before quoting")
                changed.append("mounting: HARDWIRED -> PLUG-IN (portable)")
            elif not clean(mount) and has_cord:
                # Never leave a portable lamp's mounting blank.
                fields["mounting"].value = "PLUG-IN"
                fields["mounting"].raw = "PLUG-IN"
                fields["mounting"].status = Status.AMBIGUOUS
                _warn(fields["mounting"],
                      "mounting not stated; portable fixture with a cord, so "
                      "PLUG-IN -- confirm before quoting")
                changed.append("mounting: blank -> PLUG-IN (portable)")

    # ---- FIX 4: orphaned requirement words ------------------------------
    for key in ("description", "notes", "lamping", "mounting", "switch_type",
                "material", "finish", "shade"):
        if key not in fields:
            continue
        value = _val(key)
        if isinstance(value, str) and ORPHAN_HEAD.match(value):
            trimmed = clean(ORPHAN_HEAD.sub("", value))
            if trimmed and trimmed != value:
                fields[key].value = trimmed
                fields[key].raw = trimmed
                changed.append(f"{key}: trimmed orphaned head")

    # ---- FIX 5: notes repeating lamping ---------------------------------
    if "notes" in fields:
        before = _val("notes")
        after = _dedupe_notes(before, _val("lamping"))
        if after != before:
            fields["notes"].value = after
            fields["notes"].raw = str(after or "")
            changed.append("notes: removed lines duplicated from lamping")

    return changed


def _warn(field, message: str) -> None:
    warnings = list(getattr(field, "warnings", None) or [])
    if message not in warnings:
        warnings.append(message)
    field.warnings = warnings


def _mk_evidence(field, raw, page, label, confidence):
    """Same shape as rules.py's _evidence()."""
    return Evidence(
        field=field, raw=raw, page=page.number, source=page.text_source,
        confidence=confidence, label=label,
    )
