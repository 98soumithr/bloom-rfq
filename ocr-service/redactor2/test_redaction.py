#!/usr/bin/env python3
"""
test_redaction.py — regression harness for the redaction module.

Why this exists: three separate over-redaction bugs shipped because a rule that
looked right in isolation destroyed legitimate content elsewhere. Each fix was
found by eye, on real documents, after the fact. This encodes the cases so a
change to one rule cannot silently break another.

Two assertion types, and both matter equally:
    must_redact  a leak. Sensitive content reached the factory.
    must_keep    over-redaction. The factory package lost content it needs,
                 which is not a "safe" failure - it causes the back-and-forth
                 the project exists to remove.

Run:
    python3 test_redaction.py                    # synthetic cases
    python3 test_redaction.py --pdf REAL.pdf     # add a real document
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pdf2image import convert_from_path

import redact_spec as R

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _f(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT_R, size)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Cases. Each builds a page, then asserts on what must and must not survive.
# ---------------------------------------------------------------------------


def case_source_block(path: Path) -> dict:
    """The SOURCE block: labelled fields whose values must all go."""
    img = Image.new("RGB", (1700, 1100), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([60, 60, 1640, 110], fill=(215, 215, 215), outline="black")
    d.text((70, 70), "SOURCE", font=_f(28, True), fill="black")
    rows = [
        ("MANUFACTURER:", "SONNEMAN LIGHTING AND TO BID"),
        ("REPRESENTATIVE:", "SONNEMAN LIGHTING"),
        ("CONTACT:", "RYAN HUBERT"),
        ("EMAIL:", "RGH333@RCN.COM"),
        ("ADDRESS:", "1030 EDGEBROOK LANE GLENCOE, IL 60022"),
        ("PHONE:", "(847) 835-1212"),
    ]
    y = 140
    for label, value in rows:
        d.text((430 - d.textlength(label, font=_f(26, True)), y), label, font=_f(26, True), fill="black")
        d.text((450, y), value, font=_f(26), fill="black")
        y += 55
    img.save(path, "PDF", resolution=200)
    return {
        "name": "source_block",
        "must_redact": ["SONNEMAN", "HUBERT", "RGH333", "EDGEBROOK", "835-1212"],
        "must_keep": [],
    }


def case_notes_prose(path: Path) -> dict:
    """
    The bug that shipped twice. 'Manufacturer to provide...' and 'to designer
    for review' are instructions the factory needs. A field label carries a
    colon; prose does not.
    """
    img = Image.new("RGB", (1700, 900), "white")
    d = ImageDraw.Draw(img)
    d.text((70, 60), "NOTES:", font=_f(26, True), fill="black")
    lines = [
        "1. Refer to RCP for locations.",
        "3. All metal to be corrosion resistant or receive powder coat finish.",
        "4. Manufacturer to provide installation instructions and re-lamping instructions.",
        "5. Manufacturer to submit finish samples to designer for review and approval.",
        "6. Manufacturer to submit scaled shop drawing to designer for review and approval.",
        "7. Must be UL Listed.",
        "8. Manufacturer to verify weight and wattages. Max wattage cannot be exceeded.",
        "10. Manufacturer quoted lead time: approx. 8-10 weeks production after shop drawings.",
    ]
    y = 120
    for ln in lines:
        d.text((90, y), ln, font=_f(24), fill="black")
        y += 42
    img.save(path, "PDF", resolution=200)
    return {
        "name": "notes_prose",
        "must_redact": [],
        "must_keep": ["installation instructions", "finish samples", "UL Listed",
                      "wattage", "lead time", "corrosion resistant"],
    }


def case_project_info(path: Path) -> dict:
    """
    Two-column cell, address wrapping across rows, adjacent field that must
    survive. Client instruction: any address is removed; project NAME stays.
    """
    img = Image.new("RGB", (1700, 600), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([60, 40, 1640, 90], fill=(215, 215, 215), outline="black")
    d.text((700, 52), "PROJECT INFO", font=_f(30, True), fill="black")
    d.rectangle([60, 90, 1640, 250], outline="black")
    d.line([440, 90, 440, 250], fill="black")
    d.text((150, 100), "PROJECT NAME:", font=_f(28, True), fill="black")
    d.text((470, 100), "CasaBlanca Resort, Casino, Golf, & Spa", font=_f(28), fill="black")
    d.text((235, 190), "ADDRESS:", font=_f(28, True), fill="black")
    d.text((470, 150), "950 W Mesquite Blvd,", font=_f(28), fill="black")
    d.text((470, 195), "Mesquite, NV 89027", font=_f(28), fill="black")
    img.save(path, "PDF", resolution=200)
    return {
        "name": "project_info",
        "must_redact": ["Mesquite Blvd", "89027"],
        "must_keep": ["CasaBlanca"],
    }


def case_state_code_words(path: Path) -> dict:
    """
    Two-letter state codes are ordinary words. Matching a bare code shredded
    real text. A comma AND a postal code are both required.
    """
    img = Image.new("RGB", (1700, 700), "white")
    d = ImageDraw.Draw(img)
    lines = [
        "HARDWIRED OR PLUG-IN: HARDWIRED",
        "SWITCH TYPE: BY GC - ON WALL. INTEGRATE WITH EXISTING DIMMING SYSTEM.",
        "PLUG IN SWITCHED OUTLET: NO",
        "CHANDELIER WITH CAST GLASS ORBS ON INDIVIDUAL STEMS.",
        "Ensure pieces will fit on/in necessary elevators and corridors.",
    ]
    y = 80
    for ln in lines:
        d.text((80, y), ln, font=_f(26), fill="black")
        y += 60
    img.save(path, "PDF", resolution=200)
    return {
        "name": "state_code_words",
        "must_redact": [],
        "must_keep": ["HARDWIRED", "ON WALL", "PLUG IN", "ORBS ON", "elevators"],
    }


def case_job_number(path: Path) -> dict:
    """A 5-digit job number is not a ZIP code."""
    img = Image.new("RGB", (1700, 500), "white")
    d = ImageDraw.Draw(img)
    d.text((80, 80), "PROPERTY", font=_f(28, True), fill="black")
    d.text((80, 150), "JOB NO: 21903", font=_f(28), fill="black")
    d.text((80, 220), "QUANTITY: 14", font=_f(28), fill="black")
    d.text((80, 290), "WATTAGE: 350 LUMENS PER ORB", font=_f(28), fill="black")
    img.save(path, "PDF", resolution=200)
    return {
        "name": "job_number",
        "must_redact": [],
        "must_keep": ["21903", "350 LUMENS"],
    }


CASES = [case_source_block, case_notes_prose, case_project_info,
         case_state_code_words, case_job_number]


# ---------------------------------------------------------------------------


def _covered(img: Image.Image, box) -> bool:
    """A region is covered if its pixels are effectively all black."""
    l, t, r, b = box
    if r <= l or b <= t:
        return False
    crop = img.convert("L").crop((l, t, r, b))
    px = list(crop.getdata())
    return sum(1 for p in px if p < 40) / max(1, len(px)) > 0.9


def _word_boxes(img: Image.Image):
    import pytesseract
    from pytesseract import Output
    d = pytesseract.image_to_data(img, output_type=Output.DICT)
    out = []
    for i, t in enumerate(d["text"]):
        if t.strip():
            out.append((t, (d["left"][i], d["top"][i],
                            d["left"][i] + d["width"][i],
                            d["top"][i] + d["height"][i])))
    return out


def check_case(pdf: Path, spec: dict, cfg: dict, out_dir: Path) -> dict:
    """
    Verify by reading the OUTPUT image, not the hit list. A hit list says what
    the code intended; the pixels say what actually happened.
    """
    summary = R.run(pdf, out_dir / spec["name"], cfg)
    pages = convert_from_path(summary["output_pdf"], dpi=int(cfg.get("output_dpi", 150)))
    originals = convert_from_path(str(pdf), dpi=int(cfg.get("output_dpi", 150)))

    failures = []

    for phrase in spec["must_redact"]:
        found_anywhere, covered_anywhere = False, False
        for orig, red in zip(originals, pages):
            for word, box in _word_boxes(orig):
                if phrase.split()[0].upper().strip(",.") in word.upper():
                    found_anywhere = True
                    if _covered(red, box):
                        covered_anywhere = True
        if not found_anywhere:
            failures.append(f"SETUP: {phrase!r} not readable in the source page")
        elif not covered_anywhere:
            failures.append(f"LEAK: {phrase!r} was NOT redacted")

    for phrase in spec["must_keep"]:
        for orig, red in zip(originals, pages):
            for word, box in _word_boxes(orig):
                if phrase.split()[0].upper().strip(",.") in word.upper():
                    if _covered(red, box):
                        failures.append(
                            f"OVER-REDACTED: {phrase!r} was covered but must be kept"
                        )
                        break

    return {
        "case": spec["name"],
        "pass": not failures,
        "failures": failures,
        "regions": summary["regions_removed"],
        "permanence": summary["permanence_check"].get("verdict", "?"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("redact_config.json"))
    ap.add_argument("--pdf", type=Path, help="also run a real document")
    ap.add_argument("--work", type=Path, default=Path("./_test_work"))
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    cfg["use_claude"] = False          # deterministic rules only, for repeatability
    args.work.mkdir(parents=True, exist_ok=True)

    results = []
    for builder in CASES:
        pdf = args.work / f"{builder.__name__}.pdf"
        spec = builder(pdf)
        try:
            results.append(check_case(pdf, spec, cfg, args.work))
        except Exception as exc:  # noqa: BLE001
            results.append({"case": spec["name"], "pass": False,
                            "failures": [f"ERROR: {type(exc).__name__}: {exc}"],
                            "regions": 0, "permanence": "?"})

    if args.pdf and args.pdf.exists():
        s = R.run(args.pdf, args.work / "real", cfg)
        results.append({
            "case": f"real:{args.pdf.name}",
            "pass": s["permanence_check"].get("verdict", "").startswith("PASS"),
            "failures": ([] if s["permanence_check"].get("verdict", "").startswith("PASS")
                         else ["permanence check failed"]),
            "regions": s["regions_removed"],
            "permanence": s["permanence_check"].get("verdict", "?"),
            "note": f"size x{s['size_ratio']} - inspect manually, not asserted",
        })

    width = max(len(r["case"]) for r in results) + 2
    print("\n" + "=" * 72)
    for r in results:
        mark = "PASS" if r["pass"] else "FAIL"
        print(f"  [{mark}] {r['case']:<{width}} regions={r['regions']:<4} {r['permanence'][:28]}")
        for f in r["failures"]:
            print(f"         -> {f}")
        if r.get("note"):
            print(f"         .. {r['note']}")
    failed = [r for r in results if not r["pass"]]
    print("=" * 72)
    print(f"  {len(results) - len(failed)}/{len(results)} passed")
    print("=" * 72 + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
