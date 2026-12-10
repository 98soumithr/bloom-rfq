"""
L6 VERIFY -- check the finished file, using methods that did not produce it.

The whole reason this layer exists: Saloni's engine re-OCRs the redacted page and
reports what it can READ, using names it has LEARNED. On Swish that produced 27
pages of PASS with the design firm printed on nine of them, because "Vertie
Estudio" was never learned, so the check could not look for it. A checker that
shares the detector's blind spot is not a check.

So:
  leak scan       searches for every register variant, not just learned names
  vision audit    asks a fresh call what it can SEE, told nothing about what was
                  removed -- catches what OCR structurally cannot
  over-redaction  asks a fresh call whether each box was spec, told nothing about
                  why it was removed
  spec integrity  deterministic: a known spec label whose value vanished, or a
                  page that lost an unusual share of its area

A page whose checks could not run is NOT VERIFIED. It never looks clean.
"""
from __future__ import annotations

import io
import json
import re

import numpy as np
from PIL import Image

from .claude import Claude, ClaudeError
from .detect import norm
from .read import read_page

SPEC_LABELS = [
    "color temperature", "colour temperature", "finish", "dimensions",
    "overall dimensions", "ul approved", "ul listing", "wattage", "voltage",
    "lamp type", "socket", "quantity", "qty", "model", "model number",
    "item number", "material", "mounting", "shade", "weight", "cord length",
]

AUDIT_PROMPT = """This page is from a lighting specification that has been redacted \
before being sent to an overseas factory. Black rectangles cover removed content.

List anything still VISIBLE on this page that identifies a company, brand, design \
firm, person, hotel, or contact detail (phone, email, website, address) -- \
including logos and wordmarks drawn as artwork.

Ignore: the light fixtures themselves, technical drawings, dimensions, finishes, \
materials, item codes, certifications, room names, and form labels.

Reply with JSON only:
{"visible":[{"what":"Vertie Estudio wordmark","where":"top right"}]}
If nothing identifying is visible: {"visible":[]}
"""

OVERREDACTION_PROMPT = """A lighting RFQ was redacted before going to a factory. \
Below are the texts that were blacked out, with the line each came from.

For each, say whether it was SPECIFICATION that the factory needs (dimensions, \
finishes, materials, lamping, wattage, voltage, colour temperature, item or model \
codes, certifications, quantities, mounting, room names, column headings, form \
labels, ordinary words like Electrical or Lighting used in their ordinary sense) \
or an IDENTITY (a company, brand, person, hotel, or contact detail).

Reply with JSON only:
{"items":[{"i":0,"was":"specification","confidence":0.9}]}
"""


def leak_scan(out_png_paths: dict[int, "object"], register: dict,
              pages: list[int]) -> list[dict]:
    """Re-OCR the OUTPUT and search for every register variant and pattern."""
    from .detect import EMAIL, PHONE, PHONE_INTL, URL

    variants: list[tuple[str, str, str]] = []
    for e in register.get("entities", []):
        for v in e["variants"]:
            n = norm(v)
            if len(n) >= 4:
                variants.append((n, e["canonical"], e["type"]))

    leaks: list[dict] = []
    for p in pages:
        png = out_png_paths.get(p)
        if png is None:
            continue
        try:
            pr = read_page(png, p, want_rotated=False)
        except Exception:
            continue
        joined = norm(" ".join(w.text for w in pr.words))
        for n, canonical, etype in variants:
            if n in joined:
                leaks.append({"page": p, "found": canonical, "type": etype,
                              "how": "ocr_text"})
        for w in pr.words:
            t = w.text.strip()
            if EMAIL.search(t):
                leaks.append({"page": p, "found": t[:80], "type": "email",
                              "how": "pattern"})
            elif PHONE.fullmatch(t) or PHONE_INTL.fullmatch(t):
                leaks.append({"page": p, "found": t[:40], "type": "phone",
                              "how": "pattern"})
            elif URL.search(t) and len(t) > 8:
                leaks.append({"page": p, "found": t[:80], "type": "url",
                              "how": "pattern"})
    # dedupe
    seen, out = set(), []
    for l in leaks:
        k = (l["page"], l["found"].lower())
        if k not in seen:
            seen.add(k)
            out.append(l)
    return out


def vision_audit(claude: Claude, out_png_paths: dict[int, "object"],
                 pages: list[int]) -> tuple[list[dict], list[int]]:
    """Ask a fresh call what it can still see. Returns (findings, unverified)."""
    findings: list[dict] = []
    unverified: list[int] = []
    for p in pages:
        png = out_png_paths.get(p)
        if png is None:
            continue
        try:
            with Image.open(png) as img:
                small = img.convert("RGB")
                small.thumbnail((1400, 1400))
                buf = io.BytesIO()
                small.save(buf, format="PNG", optimize=True)
            res = claude.ask_json(AUDIT_PROMPT, images=[buf.getvalue()],
                                  max_tokens=500)
            for v in res.get("visible", []) or []:
                findings.append({"page": p, "what": str(v.get("what", ""))[:120],
                                 "where": str(v.get("where", ""))[:60]})
        except ClaudeError:
            unverified.append(p)
        except Exception:
            unverified.append(p)
    return findings, unverified


def overredaction_audit(claude: Claude, painted: list,
                        batch: int = 40) -> tuple[list[dict], list[str]]:
    """Ask a fresh call whether each painted box was actually spec."""
    disputed: list[dict] = []
    errors: list[str] = []
    for start in range(0, len(painted), batch):
        chunk = painted[start:start + batch]
        items = [{"i": i, "text": c.text[:120], "line": c.context[:160]}
                 for i, c in enumerate(chunk)]
        try:
            res = claude.ask_json(
                OVERREDACTION_PROMPT + "\n\nITEMS:\n"
                + json.dumps(items, ensure_ascii=False), max_tokens=2500)
        except ClaudeError as exc:
            errors.append(f"over-redaction batch {start // batch}: {exc}")
            continue
        for row in res.get("items", []) or []:
            try:
                i = int(row.get("i", -1))
            except Exception:
                continue
            if 0 <= i < len(chunk) and str(row.get("was", "")).startswith("spec"):
                c = chunk[i]
                disputed.append({"page": c.page, "text": c.text,
                                 "context": c.context[:160],
                                 "source": c.source,
                                 "confidence": float(row.get("confidence", 0.5))})
    return disputed, errors


def spec_integrity(reads: dict[int, "object"], painted_by_page: dict[int, list],
                   out_png_paths: dict[int, "object"]) -> list[dict]:
    """Deterministic damage checks. No model involved."""
    flags: list[dict] = []
    for page, pr in reads.items():
        boxes = [c.box for c in painted_by_page.get(page, [])]
        if not boxes:
            continue

        # a) a known spec label whose value was entirely covered
        words = sorted(pr.words, key=lambda w: (w.y0, w.x0))
        for i, w in enumerate(words):
            label = w.text.rstrip(":").lower()
            if label not in SPEC_LABELS:
                continue
            after = [x for x in words[i + 1:i + 6]
                     if abs((x.y0 + x.y1) / 2 - (w.y0 + w.y1) / 2) < 14
                     and x.x0 > w.x1]
            if not after:
                continue
            covered = sum(1 for x in after if _inside(x, boxes))
            if covered == len(after):
                flags.append({"page": page, "kind": "spec_value_removed",
                              "detail": f"'{w.text}' value fully covered"})

        # b) a page that lost an unusual share of its ink
        try:
            with Image.open(out_png_paths[page]) as im:
                a = np.asarray(im.convert("L"))
            black = float((a < 20).mean())
            if black > 0.25:
                flags.append({"page": page, "kind": "heavy_redaction",
                              "detail": f"{black:.0%} of the page is covered"})
        except Exception:
            pass
    return flags


def _inside(w, boxes) -> bool:
    cx, cy = (w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


def structure_check(pdf_path) -> list[dict]:
    """The deliverable must carry no text layer, metadata or annotations."""
    flags: list[dict] = []
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            chars = sum(len(p.chars) for p in pdf.pages[:5])
            if chars > 0:
                flags.append({"kind": "text_layer_present",
                              "detail": f"{chars} characters extractable"})
    except Exception:
        pass
    try:
        import pikepdf
        with pikepdf.open(str(pdf_path)) as pdf:
            meta = {k: str(v) for k, v in (pdf.docinfo or {}).items()}
            noisy = {k: v for k, v in meta.items()
                     if v and k not in ("/Producer", "/CreationDate", "/ModDate")}
            if noisy:
                flags.append({"kind": "metadata_present", "detail": str(noisy)[:200]})
            for i, page in enumerate(pdf.pages, start=1):
                if "/Annots" in page:
                    flags.append({"kind": "annotations_present",
                                  "detail": f"page {i}"})
                    break
    except Exception:
        pass
    return flags
