"""Body-only RFQs: fixture detail written in the email (plus photos), no spec document.

For each body fixture we build a field dict in factory-sheet terms, then a simple one-page
spec PDF with reportlab (code or name, description, dimensions, finish, quantity, the photo
that belongs to it). The PDFs go through the same redaction job as spec documents (they may
carry names from the email), and Items/<CODE>/ gets the generated PDF plus the photo.
"""
from __future__ import annotations

import io
import re
from pathlib import Path, PurePosixPath

from .body import DIM_RE, FINISH_RE, NOUN_RE
from .items import normalize_code, printed_code

# "Key: value" labels in body blocks -> factory sheet field keys.
KEY_MAP = {
    "item": "name", "fixture": "name", "type": "fixture_type", "description": "description",
    "base": "material", "body": "material", "material": "material", "glass": "material",
    "shade": "shade",
    "height": "dimensions", "width": "dimensions", "depth": "dimensions", "length": "dimensions",
    "diameter": "dimensions", "dia": "dimensions", "dimension": "dimensions", "dimensions": "dimensions",
    "size": "dimensions", "canopy": "mounting", "mounting": "mounting",
    "finish": "finish", "lamp": "lamping", "lamping": "lamping", "bulb": "lamping", "voltage": "lamping",
    "cct": "lamping", "switch": "switch_type", "cord": "cord_color", "notes": "notes", "note": "notes",
    "qty": "quantity", "quantity": "quantity", "code": "code", "option": "options", "options": "options",
}
KV_RE = re.compile(r"^\s*([A-Za-z][A-Za-z ]{0,20}?)\s*[:\-–]\s*(.+?)\s*$")
OPTION_RE = re.compile(r"\boption\s*(?:[A-Z0-9]{1,2})?\s*[:\-–]\s*(.+?)(?=\boption\s*(?:[A-Z0-9]{1,2})?\s*[:\-–]|$)", re.I)
CODE_IN_TEXT = re.compile(r"\b([A-Z]{1,6}-\d{1,5}(?:-[A-Z0-9]{1,4})*)\b")


def parse_block(text: str) -> dict:
    """'Item: table lamp / Base: ceramic / Height: 28" OAH / Quantity: 1000' -> fields."""
    fields: dict = {}
    for seg in re.split(r"\s+/\s+|\n", text or ""):
        m = KV_RE.match(seg)
        if not m:
            continue
        label, value = m.group(1).strip().lower(), m.group(2).strip()
        key = KEY_MAP.get(label) or KEY_MAP.get(label.split()[0])
        if not key:
            continue
        if key == "dimensions" and label not in ("dimensions", "dimension", "size"):
            value = f"{label.upper()} {value}"
        if key == "options":
            fields.setdefault("options", []).append(value)
            continue
        if key in fields and key in ("dimensions", "material", "lamping", "notes"):
            fields[key] = f"{fields[key]}; {value}"
        else:
            fields.setdefault(key, value)
    return fields


def item_fields(f: dict, index: int) -> dict:
    """Normalise one body fixture (heuristic line/block or Claude) into sheet fields."""
    text = f.get("text") or ""
    fields = dict(f.get("fields") or {})
    if not fields and f.get("kind") == "block":
        fields = parse_block(text)
    if not fields.get("description") and not fields.get("name"):
        fields["description"] = text[:300]
    # The Laureate (4 Dec 2026): a coded body fixture (coded_schedule_fixtures) carries
    # dimensions/finish/material/shade/notes at the TOP LEVEL of f, not in f["fields"].
    # Seed them here so the real captured values are used instead of being re-derived
    # (badly) from the description text below -- that is what truncated "28\" H x 16\" W
    # ..." down to just "28\"" on The Laureate sheet.
    for _k in ("dimensions", "finish", "material", "shade", "lamping", "mounting", "notes"):
        if not fields.get(_k) and f.get(_k):
            fields[_k] = f.get(_k)
    if not fields.get("dimensions") and f.get("dimensions") is not False:
        dims = [m.group(0) for m in re.finditer(r"\d+(?:\.\d+)?\s*(?:\"|”|''|'|’|in\b|inch(?:es)?\b|mm\b|cm\b|ft\b)?"
                                                 r"\s*(?:dia\.?|diameter|oah|x|×|w|h|d)\b[^,;()]*", text, re.I)]
        if dims:
            fields["dimensions"] = " ".join(d.strip() for d in dims)[:120]
        elif DIM_RE.search(text):
            fields["dimensions"] = DIM_RE.search(text).group(0)
    if not fields.get("finish"):
        words = FINISH_RE.findall(text)
        if words:
            fields["finish"] = " ".join(dict.fromkeys(w.lower() for w in words))
    code = f.get("code") or fields.get("code")
    if not code:
        m = CODE_IN_TEXT.search(text.upper())
        code = m.group(1) if m else None
    fields["code"] = printed_code(code) if code else None
    noun = (f.get("noun") or "").strip()
    if not fields.get("fixture_type"):
        n = NOUN_RE.search(fields.get("name") or fields.get("description") or text)
        fields["fixture_type"] = (n.group(0) if n else noun or "fixture").lower()
    if is_shade_only(fields.get("name") or fields.get("description") or "", text) \
            and "shade" not in fields["fixture_type"]:
        # Decision 3 Oct 2026: a shade-only request must read as a lampshade, so the factory does not
        # quote the whole lamp. The lamp it fits stays in brackets: "lampshade (for floor lamp)".
        base = fields["fixture_type"]
        fields["fixture_type"] = f"lampshade (for {base})" if base and base != "fixture" else "lampshade"
    qty = f.get("qty")
    if qty is None:
        qty = f.get("quantity")   # The Laureate (3 Dec 2026): coded body fixtures use the "quantity" key
    if qty is None and fields.get("quantity"):
        m = re.search(r"\d{1,6}", str(fields["quantity"]))
        qty = int(m.group(0)) if m else None
    fields["quantity"] = int(qty) if isinstance(qty, (int, float)) and qty > 0 else None
    if not fields.get("options"):
        opts = [o.strip(" ;,.") for o in OPTION_RE.findall(text)]
        if len(opts) >= 2:
            fields["options"] = opts
    name = fields.get("name") or fields.get("description") or f"Item {index}"
    fields["name"] = re.sub(r"\s+", " ", name).strip()[:80]
    fields["source"] = f.get("source")
    fields["text"] = text
    return fields


SHADE_ONLY_RE = re.compile(r"\b(?:lamp\s*)?shades?\s+only\b|\bonly\s+(?:the\s+)?(?:lamp\s*)?shades?\b", re.I)


def is_shade_only(name: str, text: str = "") -> bool:
    """'Floor lamp shade (shade only; …)' or 'lampshades only' -> True; 'Table lamp with linen shade' -> False."""
    if SHADE_ONLY_RE.search(f"{name} {text}"):
        return True
    head = re.split(r"[(,;:]", name or "")[0].strip().lower()
    return head.endswith(("shade", "shades")) and " with " not in f" {head} "


def folder_name_for(fields: dict, index: int, used=None) -> str:
    """<CODE>/ folder for a body item: its printed code, else UNSPEC-NNN.

    Decision 13 Oct 2026, replacing the 3 Oct one: a subfolder is the item code, and
    only when no code was printed do we name it ourselves -- as a plain serial series,
    never from the description.

    The old fallback took the first four words of the item name. That name is prose the
    reader rewrites on every run, so the folder moved with it (BL686: the same pendant
    was SMALL on one run and MEDIUM on the next, and a factory quotes off that folder
    name), and two items whose first four words agreed collided into one.

    `used` is the set of folder names already taken in this run, so the series stays
    clear of them -- including UNSPEC rows the extraction engine assigned.

    The 4 Oct lampshade rule, which forced SHADE into the folder name so nobody read
    FLOOR-LAMP as the whole lamp, is gone with the prose. That fact now lives only where
    a specification belongs: fixture_type and description on the factory sheet.
    """
    code = str(fields.get("code") or "").strip()
    if code:
        return code
    taken = {str(u).upper() for u in (used or ())}
    n = index if isinstance(index, int) and index > 0 else 1
    while True:
        name = f"UNSPEC-{n:03d}"
        if name not in taken:
            return name
        n += 1


def photo_belongs(photo_name: str, fields: dict, n_items: int) -> bool:
    if n_items == 1:
        return True
    code = fields.get("code")
    if not code:
        return False
    stem = normalize_code(PurePosixPath(photo_name).stem) or ""
    return code in stem


def _rgb(im):
    """RGB copy with any transparency flattened onto white (a plain convert turns it black)."""
    from PIL import Image

    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def jpeg_bytes(src: Path, max_side: int = 800, min_side: int = 320) -> bytes:
    """JPEG for the vision check. Email thumbnails can be under 100 px, so small ones are scaled up."""
    from PIL import Image

    with Image.open(src) as im:
        im = _rgb(im)
        if max(im.size) < min_side:
            k = min_side / max(im.size)
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()


PHOTO_MATCH_SYSTEM = ("You match photos from a lighting RFQ email to the items being requested. "
                      "Reply with one JSON object and nothing else.")


def match_photos_by_vision(settings, photos: list[tuple[int, bytes]],
                           items: list[dict]) -> dict[int, dict] | None:
    """Decision 3 Oct 2026: email photos are named image001.png etc., so the file name says nothing.
    Ask the vision model which item each image shows (or is the reference for), or that it shows none
    of them (logo, signature, social icon, banner).

    Returns {photo_id: {"item": item_index or -1 for none, "confidence": float, "what": short text}},
    or None when the check could not run (no key, network, bad reply) so the caller can tell
    "vision said no" apart from "vision was unavailable"."""
    from .llm import LLMError, ask_json

    if not photos or not items:
        return {}
    lines = [f"{i}. {it.get('name') or it.get('description')} (type: {it.get('fixture_type')})"
             for i, it in enumerate(items, 1)]
    text = ("Items requested in the email:\n" + "\n".join(lines) + "\n\n"
            f"There are {len(photos)} images above, in order (image 1 is the first). They are every inline "
            "image in the email, so most may be logos, signature graphics, social icons or banners. For each "
            "image give the number of the item it shows or is the reference picture for (for a lampshade, a "
            "photo of the lamp it sits on counts), or 0 if it shows none of the items. Add a few words on what "
            "the image is. Reply as "
            '{"matches": [{"image": 1, "item": 0, "confidence": 0.95, "what": "company logo"}]} '
            "with one entry per image.")
    try:
        data = ask_json(settings, PHOTO_MATCH_SYSTEM, text, images=[b for _, b in photos], max_tokens=900)
    except LLMError:
        return None
    out: dict[int, dict] = {}
    for m in data.get("matches") or []:
        try:
            ph = int(m.get("image", m.get("photo")))
            it = int(m.get("item"))
            conf = float(m.get("confidence", 1))
        except (TypeError, ValueError):
            continue
        if not 1 <= ph <= len(photos):
            continue
        out[photos[ph - 1][0]] = {"item": it - 1 if 1 <= it <= len(items) else -1, "confidence": conf,
                                  "what": str(m.get("what") or "")[:60]}
    return out


def to_jpeg(src: Path, dest: Path, max_side: int = 2400) -> Path:
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = _rgb(im)
        im.thumbnail((max_side, max_side))
        im.save(dest, "JPEG", quality=88)
    return dest


def render_spec_pdf(fields: dict, title: str, dest: Path, photo: Path | None) -> Path:
    """One letter page: title, labelled fields, the photo if any."""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import ImageReader, simpleSplit
    from reportlab.pdfgen import canvas

    dest.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle(title)
    w, h = letter
    # A long item name wraps onto a second line instead of being cut off mid-word.
    title_lines = simpleSplit(title, "Helvetica-Bold", 16, w - 108) or [""]
    if len(title_lines) > 2:
        title_lines = [title_lines[0], title_lines[1].rstrip() + " …"]
    c.setFont("Helvetica-Bold", 16)
    for k, line in enumerate(title_lines):
        c.drawString(54, h - 72 - 20 * k, line)
    shift = 20 * (len(title_lines) - 1)
    h_top = h - shift  # everything below the title moves down with it
    c.setFont("Helvetica", 9)
    c.drawString(54, h_top - 90, "Specification from the RFQ email (no spec document was attached)")
    rows = [("ITEM", fields.get("code") or fields.get("name")), ("TYPE", fields.get("fixture_type")),
            ("DESCRIPTION", fields.get("description") or fields.get("name")),
            ("DIMENSIONS", fields.get("dimensions")), ("FINISH", fields.get("finish")),
            ("MATERIAL", fields.get("material")), ("SHADE", fields.get("shade")),
            ("LAMPING", fields.get("lamping")), ("SWITCH", fields.get("switch_type")),
            ("MOUNTING", fields.get("mounting")), ("QUANTITY", fields.get("quantity")),
            ("NOTES", fields.get("notes"))]
    for i, opt in enumerate(fields.get("options") or [], 1):
        rows.append((f"OPTION {i}", opt))
    y = h_top - 124
    text_w = 300 if photo else 500
    for label, value in rows:
        if value in (None, ""):
            continue
        c.setFont("Helvetica-Bold", 10)
        c.drawString(54, y, f"{label}:")
        c.setFont("Helvetica", 10)
        for line in simpleSplit(str(value), "Helvetica", 10, text_w - 90)[:6]:
            c.drawString(144, y, line)
            y -= 14
        y -= 6
        if y < 72:
            break
    if photo and photo.exists():
        img = ImageReader(str(photo))
        iw, ih = img.getSize()
        scale = min(220 / iw, 260 / ih)
        c.drawImage(img, w - 54 - iw * scale, h_top - 124 - ih * scale, width=iw * scale, height=ih * scale)
    c.showPage()
    c.save()
    dest.write_bytes(buf.getvalue())
    return dest
