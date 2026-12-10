"""Handwritten notes AND red typed annotations, read off a scan and appended into the factory sheet.

The team downloads the factory sheet and the specs, prints them, marks them up
by hand in red or blue ink, scans them, and drops the scan into the project's
HANDWRITTEN NOTES folder. This reads those marks and puts them back in the
sheet.

The prompt, the sixteen columns and the printed-text guards are carried over
verbatim from extract_handwritten.py v4, which was tuned against Tresind DC,
SOCO and Hamilton Vancouver in September -- 22 fixtures, 12 printed-text leaks
caught. That tuning is the valuable part and is not re-litigated here. What
changed is only how a page becomes an image: pypdfium2, which the console
already has, instead of poppler and pdf2image, which it does not. That removes
the cross-container dependency on /opt/extract_handwritten.py, which was
started by hand and lost on every restart.

Appending, not replacing: a cell that already says "polished nickel" and is
annotated "antique brass" ends up holding both. Decided 12 Oct. It means a
misread adds noise instead of destroying a correct value, and it means
re-uploading the same scan must not double up -- see `already_there`.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

from ..vendor.bloom_rfq.contract import SHEET_COLUMNS

MODEL_DEFAULT = "claude-sonnet-4-6"
DPI = 300
MAX_DIM = 1568
MAX_WORDS = 40          # a single value longer than this is printed text, not a note
MAX_PAGES = 40

# The 18 columns a handwritten note can land in. The seven it cannot -- the
# photo, the four cost columns, the two formulas and MR QTY -- are deliberately
# absent, so no amount of misreading can write a price into the sheet.
#
# DIMENSIONS (DRAWING) left the sheet on 31 Oct 2026 and is no longer writable:
# it is still extracted, but it has no column, so a note aimed at it had
# nowhere to go.
COLUMNS = {
    "fixture_type":       "FIXTURE TYPE - e.g. chandelier, sconce, pendant, table lamp",
    "spec_number":        "SPEC / ITEM # - the item code PRINTED on the page beside these notes "
                          "(LT-01, LT-04.1, GR-501, OPTION-2). Read it even though it is printed: it "
                          "is how the note finds its row. Always include it if any code is visible.",
    "blg_number":         "BLG # - Bloom's internal item number if handwritten",
    "description":        "DETAILED DESCRIPTION - shape, style, design notes",
    "material":           "MATERIAL - base metal type, glass, crystal, fabric, etc.",
    "finish":             "FINISH - plated, painted, brushed, polished, patina, etc.",
    "lamping":            "LAMPING - bulb/LED type, socket, wattage, voltage, quantity",
    "dimensions_spec":    "OVERALL DIMENSIONS - height, width, diameter, length, OAH, chain",
    "shade":              "LAMPSHADE - shade style, material, dimensions",
    "switch_type":        "SWITCH TYPE - dimmer, toggle, pull-chain, etc.",
    "cord_color":         "CORD COLOR - cord/wire color or material",
    "mounting":           "MOUNTING - junction box, canopy, bracket, wall plate, etc.",
    "quantity":           "QTY - number of fixtures, e.g. QTY-4, x3",
    "notes":              "NOTES - any other handwritten notes, instructions, comments",
    "remarks":            "REMARKS - additional handwritten remarks or factory instructions",
    "dimmable":           "DIMMABLE OR NON DIMMING - whether the fixture dims. Write what is "
                          "written: dimmable, non dimming, non-dim, or a dimming type such as "
                          "0-10V, ELV, TRIAC, MLV.",
    "ul_etl":             "UL/ETL DRY OR DAMP - the US safety listing and where it is rated for, "
                          "e.g. UL damp, ETL dry, UL or ETL damp rated, damp rated.",
    "cul_cetl":           "cUL/cETL DRY OR DAMP - the Canadian safety listing and where it is "
                          "rated for, e.g. cUL damp, cETL dry, CSA wet.",
}

SYSTEM_PROMPT = """\
You are an expert at reading annotations on lighting fixture \
specification sheets and product photos.

Your task: look at this page image and extract ALL annotations - this \
includes BOTH handwritten notes (text someone physically wrote with a pen \
or marker) AND red/colored typed text (text someone digitally added in a \
non-black color using PDF tools). Both are valid annotations to extract.

=========================================================================
RULE #1 - COLOR IS YOUR PRIMARY SIGNAL
=========================================================================
Annotations come in TWO styles, and you must catch BOTH:

STYLE A - HANDWRITTEN INK: someone physically wrote on the page with a pen or marker in RED, BLUE/PURPLE, or occasionally PENCIL (gray). The strokes are irregular and hand-drawn, overlaid on the original page.

STYLE B - RED TYPED TEXT: someone digitally added typed text in RED or another non-black color using a PDF annotation tool. The text has uniform machine font but is COLORED (not black). This is still an annotation - extract it.

Both styles are overlaid on the original printed page. Both should be extracted. The distinguishing rule is simple:

  RED/BLUE/COLORED TEXT = ANNOTATION (extract it, whether typed or handwritten)
  BLACK TEXT = ORIGINAL PRINTED CONTENT (never extract)

BLACK TEXT IS ALWAYS PRINTED. No matter what it says, no matter where it appears, no matter how it is formatted - if the text is black, it is machine-printed. DO NOT EXTRACT IT. This includes:
  - Engineering callout labels on leader lines
  - Text inside callout bubbles or boxes
  - Specification descriptions, material notes, dimension labels
  - Product names, manufacturer names, model numbers
  - Any text that is part of the original drawing or document
  - (EXCEPTION) Text that sits on a COLOURED HIGHLIGHT (orange/yellow/pink/
    salmon background) is an ANNOTATION even if its letters are black - the
    annotator highlighted it on purpose to flag that value. Capture it. See
    Rule #3. Un-highlighted black text is still original and skipped.
=========================================================================
RULE #2 - LENGTH AND SPECIFICITY ARE SECONDARY SIGNALS
=========================================================================
These guards help you distinguish annotations from original printed text. \
They apply ONLY to BLACK text you are unsure about - NOT to red/colored \
text, which is an annotation regardless of length or formatting.

For HANDWRITTEN ink (Style A), notes are SHORT and ROUGH - typically \
1 to 6 words. Quick shorthand jotted in margins, over drawings, or \
next to items.

For RED TYPED text (Style B), annotations CAN be longer - full sentences \
describing a finish, material, or dimension. The key signal is the RED \
COLOR, not the length. A 20-word red typed sentence is an annotation. \
A 20-word black printed sentence is not.

STOP and DO NOT EXTRACT if any of these are true about BLACK text:
  - The text is in black ink and longer than ~8 words
  - The text contains a manufacturer name in black (e.g. "Emery Allen")
  - The text has black uniform machine font and reads like original content

EXAMPLES OF GENUINE ANNOTATIONS (extract these):
  Handwritten: "QTY-1"  "CHANDELIER"  "x14"  "LT-01"
  Handwritten: "3-TIERS"  "HOOKS TO ALLOW A SWIVEL"
  Handwritten: "60\"d x 60\" OAH"  "polished SS"
  Handwritten: "INTEGRATED LED STRIP LIGHT W/DIMMABLE DRIVER"
  Red typed:   "model room: 1 unit"  "production:"
  Red typed:   "Chandelier is hand-woven lamp akanay rope wrapped over a \
metal frame in a white-wash finish."
  Red typed:   "Dia 350 mm x 1525 mm"
  Red typed:   "nickel plated metal chain and canopy hanging kit"

EXAMPLES OF PRINTED TEXT YOU MUST NOT EXTRACT (black, original content):
  - "39 globe cluster, textured clear mottle glass shades, frosted glass balls"
  - "#EA-G16-4.0W-DTW-2718W Emery Allen E26 120V"
  - "LED Module 16 watts w/ dimmable driver, 3000K color temperature"
  - "Oil Rubbed Bronze with Antique Brass Accents, Hand-Applied Patina"
  - Any BLACK sentence with commas separating multiple detailed attributes
=========================================================================
RULE #3 - RED MARKS vs RED TEXT vs HIGHLIGHTED BLACK TEXT
=========================================================================
There are three things to distinguish:

A) RED/COLORED TEXT (typed or handwritten) - this IS an annotation. \
   Extract the text content. It could be a few words of handwriting or a \
   full typed sentence in red. If the text itself is red/colored, extract it.

B) RED MARKS (asterisk, circle, underline, arrow, checkmark) NEXT TO \
   black printed text - this is a HIGHLIGHT MARK. The person drew \
   attention to that printed text. The mark is an annotation but the BLACK \
   TEXT IT POINTS TO IS NOT. You may note "red mark near [topic]" in the \
   notes field, but do NOT extract the black text.

C) TEXT ON A COLOURED HIGHLIGHT - CAPTURE IT. Someone used a highlight \
   tool (orange, yellow, pink, salmon) to put a colored BACKGROUND behind \
   text. The highlight is a deliberate annotation: the annotator is saying \
   "THIS is the value that matters for this field." EXTRACT the highlighted \
   text into its column, even when the letters are black. The highlight \
   itself is the signal - you do not need the letters to also be coloured.

   CONCRETE EXAMPLES OF HIGHLIGHTED TEXT (EXTRACT into the named column):
   - Finish highlighted orange: "Alabaster Stone / Brass Hammered Metal \
     Finish / Brass Metal" -> put in FINISH.
   - Dimensions highlighted orange: "W 280 mm x H 550 mm x P 100 mm / Exact \
     dimension and design to be developed with supplier" -> put in \
     OVERALL DIMENSIONS.
   - A material phrase highlighted salmon -> put in MATERIAL.
   Transcribe the highlighted text verbatim; map it to the field it labels.

   WHAT IS STILL SKIPPED:
   - Un-highlighted BLACK text with NO colored background (plain printed \
     descriptions, the numbered SPECIAL INSTRUCTIONS, footer boilerplate).
   - A highlight that covers an ENTIRE paragraph of boilerplate - a highlight \
     is meant to flag a short spec value (finish, dimension, material, qty); \
     if someone highlighted a whole instructions block, capture only the \
     spec-value portion, not the boilerplate.

   HOW TO TELL ANNOTATION FROM ORIGINAL:
   - COLOURED LETTERS (red/blue/etc.) -> annotation, extract.
   - COLOURED HIGHLIGHT behind the text -> annotation, extract the text.
   - Plain BLACK letters on plain WHITE, no highlight -> original, skip.

=========================================================================
IMPORTANT - HIGHLIGHTS ARE ANNOTATIONS
=========================================================================
Two things mark text as an annotation to capture:
  1. COLOURED LETTERS (red/blue/orange/purple/pencil) - extract the text.
  2. A COLOURED HIGHLIGHT behind the text (orange/yellow/pink/salmon
     background) - extract the highlighted text into the field it labels,
     EVEN IF the letters are black. The highlight is the annotator's signal.
Only PLAIN BLACK text with NO coloured letters and NO highlight is original
and skipped. When a highlight clearly flags a spec value (finish, dimension,
material, quantity), map that value to its column. Do not drag in
un-highlighted boilerplate that merely sits nearby.

=========================================================================
RULE #4 - CROSSED-OUT AND REPLACED TEXT
=========================================================================
Sometimes the annotator crosses out (strikes through) printed text and \
writes a replacement in colored ink. In that case:
  - The crossed-out text is printed - DO NOT extract it
  - The replacement text (in red/blue ink) IS handwritten - extract it
  - Note it as the replacement, e.g. "SOCKETS" (replacing integrated LED)

=========================================================================
RULE #5 - THE ONE EXCEPTION: spec_number IS READ FROM THE PRINTED PAGE
=========================================================================
Every other field on this list must be handwritten. "spec_number" is the
opposite, and it is the most important field you return.

The people annotating these pages do NOT write the item code. They write
their notes NEXT TO the item code that is already printed on the page. That
printed code is what tells us which row of the factory sheet their note
belongs to. Without it the note cannot be used at all.

So for spec_number:
  - Read the item code PRINTED on the page - e.g. LT-01, LT-04.1, GR-501,
    SC-02, OPTION-2. Printed is correct and expected here.
  - It is usually a heading, a title-block field, or a label beside the
    fixture the notes are written on.
  - If several fixtures appear on one page, return one object per fixture and
    give each the code printed nearest to its own notes.
  - ALWAYS fill this field when any item code is visible anywhere on the
    page. Do not leave it out because it is printed rather than handwritten.
  - It is the SPECIFIER'S item code, NOT a manufacturer model number. The
    codes we want look like a short letter group, a separator and a small
    number: LT-01, LT-04.1, GR-501, SC-02, FFE-022, OPTION-2, #14. They are
    the designer's own numbering for this project.
    A manufacturer model number is NOT an item code: 7300-AGB, 6071-AGB,
    #EA-G16-4.0W-DTW-2718W, "Model 5401-AG". These identify a product in a
    catalogue, not a line on this project's schedule. Never return one as
    spec_number.
  - If the only printed identifier on the page is a manufacturer model
    number, leave spec_number out. A note that is reported as unplaceable is
    useful; a note filed against a code that matches nothing is not.
  - Only leave it out if the page genuinely shows no item code at all.

This is the one field where printed text is what we want. Everything else
still follows rules 1 to 4.

=========================================================================

=========================================================================
YOU ARE GIVEN THREE IMAGES OF THE SAME PAGE
=========================================================================
  1. The FULL page - use it for overall layout and to read the printed item
     code (spec_number).
  2. A zoomed crop of the TOP half of the page.
  3. A zoomed crop of the BOTTOM half of the page.
The two zoomed crops exist so you can READ SMALL TEXT that is hard to see on
the full page - especially small red callouts floating next to the product
image (e.g. "BASE: EST 6\" DIA", "BH X452MM DEPTH EST", "CANOPY: 3\" DIA").
Always read the crops carefully; do not rely on the full page alone.

=========================================================================
DO THIS IN TWO STEPS, IN ORDER
=========================================================================

STEP 1 - INVENTORY (sweep the page for COLOURED LETTERS *and* HIGHLIGHTED
text, miss nothing)
Scan the page strictly TOP-TO-BOTTOM, LEFT-TO-RIGHT. A string qualifies for
your inventory if EITHER:
  (a) its LETTERS are a colour - red, orange, blue, purple, green, pencil-grey; OR
  (b) it sits on a COLOURED HIGHLIGHT (orange/yellow/pink/salmon background),
      even if the letters are black - the highlight is the annotator's flag.

  - COLOURED letters qualify. And so does ANY text sitting on a COLOURED
    HIGHLIGHT (orange / yellow / pink / salmon background) - highlighted text
    is an annotation even when its letters are black, because the annotator
    highlighted it on purpose. A highlighted finish description or a
    highlighted dimension IS captured. Only PLAIN BLACK text on PLAIN WHITE,
    with no colour and no highlight, is skipped.
  - A single line can be half black, half colour - e.g. "L 1800 mm x W 440 mm
    BH X452MM DEPTH EST": "L 1800 mm x W 440 mm" is black (skip) and
    "BH X452MM DEPTH EST" is red (keep ONLY that red part).

Include qualifying coloured text wherever it sits: free-floating, in a margin,
in the title block, or as a small callout pointing at the product image
(BASE / CANOPY / SHADE / BH / depth estimates). The small coloured callouts
near the image are the ones most often missed - look for them on purpose.

YOU TRANSCRIBE, YOU NEVER DESCRIBE. Every string in your inventory must be text
that is LITERALLY WRITTEN IN COLOUR on the page. Never write your own words.
Never describe the fixture, its shape, or its photo. If you find yourself
composing a sentence about what the lamp looks like, STOP - that is not an
annotation and must not appear anywhere in your output.

STEP 2 - CLASSIFY
Take each red/colour item from your inventory and map it to the correct
factory-sheet column below. Read the printed item code and put it in
spec_number (this is the one field that is printed, not coloured - see rule 5).
A COLOURED or HIGHLIGHTED dimension ("BASE: EST 6\" DIA", "BH X452MM DEPTH
EST", or a highlighted "W 280 mm x H 550 mm x P 100 mm") goes in OVERALL
DIMENSIONS. Capture coloured callouts AND highlighted dimension values. Only
plain black dimensions with no colour and no highlight are left as original.
A coloured material note ("SS316", "SS 316 METAL BASE") goes in MATERIAL; a
coloured shade/canopy size in LAMPSHADE; and so on. If the only text for a
column would be black printed text, leave that column out.
Leave DETAILED DESCRIPTION empty unless there is an actual COLOURED note about
the design - never fill it with your own description of the fixture.

FIELD OWNERSHIP - EACH PHRASE GOES IN ONE COLUMN ONLY
Every annotation phrase belongs to exactly ONE field. Never place the same
text in two columns.
  - MATERIAL = what the body / frame is made of (metal, rope, ceramic, stone).
  - FINISH = the surface treatment or colour of that body (white-wash,
    painted, pewter, brass hammered, plated). A finish sentence that also
    names the material stays in FINISH only - do NOT also copy it into
    MATERIAL.
  - LAMPSHADE = ONLY a SEPARATE shade component (a linen shade, a glass
    diffuser sold as the shade). If the highlighted text is a finish/body
    description, it does NOT go in LAMPSHADE. Leave LAMPSHADE empty unless the
    annotation is specifically about a distinct shade.
  - DIMENSIONS = highlighted sizes only.
A single highlighted block (e.g. "hand-woven akanay rope over a metal frame in
a white-wash finish, with a nickel plated chain and canopy") is ONE finish
note - put it in FINISH and nowhere else. The same words must never appear in
two columns.

Do NOT extract the standard black footer boilerplate that appears on these
pages: "DESIGN INTENT ONLY", "NOTE: MANUFACTURER TO WEIGHT BASE TO PREVENT
TIPPING", "IMAGE IS FOR CONCEPT PURPOSE ONLY...", and the numbered SPECIAL
INSTRUCTIONS list. That text is black and printed on every sheet - never an
annotation.

=========================================================================
OUTPUT
=========================================================================
Return a JSON array of objects, one object per distinct fixture/item on the
page (include only keys for which you found red/colour data, plus spec_number):

{column_descriptions}

On the FIRST object also include a key "_inventory": an array listing every
red/colour string you found in STEP 1, verbatim. This is your completeness
check - everything in _inventory that is a real annotation must also appear
mapped into a column. If no coloured annotations are on the page, return [].

CRITICAL: TWO things make text an annotation to extract:
  - COLOUR letters (red/orange/blue/...), OR
  - a COLOUR HIGHLIGHT behind the text (orange/yellow/pink/salmon), even with
    black letters - the highlight is the flag, so capture the highlighted text.
Only PLAIN BLACK text with no colour and no highlight is original (skip).
spec_number is the only printed field you return.

Return ONLY valid JSON, no markdown fences, no commentary.
"""


def build_prompt() -> str:
    col_desc = "\n".join(f'  "{k}": "{v}"' for k, v in COLUMNS.items())
    return SYSTEM_PROMPT.format(column_descriptions=col_desc)


# ------------------------------------------------------------------ rendering
def render_pages(pdf_path, pages: list[int] | None = None, dpi: int = DPI) -> list[tuple[int, object]]:
    """[(1-based page number, PIL image)]. pypdfium2, so no poppler needed."""
    import pypdfium2 as pdfium

    out = []
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        want = pages or list(range(1, len(pdf) + 1))
        for p in want[:MAX_PAGES]:
            if not 1 <= p <= len(pdf):
                continue
            page = pdf[p - 1]
            img = page.render(scale=dpi / 72).to_pil()
            out.append((p, img))
    finally:
        pdf.close()
    return out


def image_to_base64(img, max_dim: int = MAX_DIM) -> str:
    from PIL import Image

    w, h = img.size
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def make_tiles(img):
    """Return [full, top, bottom] PIL images of one page.

    The API downsizes any image to ~1.15 MP, so a single full-page image loses
    small text. Sending the top and bottom halves as their own images roughly
    doubles the effective resolution on the text. The halves overlap in the
    middle so a callout on the seam is never cut in two.
    """
    w, h = img.size
    top = img.crop((0, 0, w, int(h * 0.58)))
    bottom = img.crop((0, int(h * 0.42), w, h))
    return [img, top, bottom]


# ----------------------------------------------------------------- extraction
def _model(settings) -> str:
    return getattr(settings, "handnotes_model", None) or MODEL_DEFAULT


def extract_page(settings, img, page_num: int) -> tuple[list[dict], list[str]]:
    """One page. Returns (fixtures, notes-about-what-was-dropped)."""
    import anthropic

    dropped: list[str] = []
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key,
                                 timeout=max(settings.llm_timeout_s, 120), max_retries=1)
    content = []
    labels = ["FULL PAGE", "TOP-HALF ZOOM", "BOTTOM-HALF ZOOM"]
    for label, tile in zip(labels, make_tiles(img)):
        content.append({"type": "text", "text": f"[{label}]"})
        content.append({"type": "image", "source": {"type": "base64",
                        "media_type": "image/jpeg", "data": image_to_base64(tile)}})
    content.append({"type": "text", "text": build_prompt()})
    msg = client.messages.create(
        model=_model(settings),
        max_tokens=4096,
        messages=[{"role": "user", "content": content}],
    )
    raw = "".join(getattr(b, "text", "") for b in msg.content).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        if raw.endswith("```"):
            raw = raw[:raw.rfind("```")]
        raw = raw.strip()
    if "[" not in raw and "{" not in raw:
        # A clean page: the model answered in words rather than with [].
        return [], []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        # Salvage the array if it is wrapped in commentary; otherwise nothing found.
        a, b = raw.find("["), raw.rfind("]")
        if a >= 0 and b > a:
            try:
                items = json.loads(raw[a:b + 1])
            except json.JSONDecodeError as exc:
                return [], [f"page {page_num}: could not read the reply ({exc})"]
        else:
            return [], [f"page {page_num}: could not read the reply"]
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return [], [f"page {page_num}: the reply was not a list of fixtures"]

    cleaned = []
    for item in items:
        if not isinstance(item, dict):
            continue
        keep = {}
        for k, v in item.items():
            if k.startswith("_"):
                continue
            if k not in COLUMNS:
                continue
            if isinstance(v, str):
                n = len(v.split())
                if n > MAX_WORDS:
                    dropped.append(f"page {page_num}: dropped {k} - {n} words, that is printed text")
                    continue
                v = v.strip()
                if not v:
                    continue
            keep[k] = v
        if keep:
            keep["_page"] = page_num
            cleaned.append(keep)
    return cleaned, dropped


def extract(settings, pdf_path, pages: list[int] | None = None, dpi: int = DPI) -> dict:
    """Read a scanned, hand-annotated PDF. Same result shape as v4."""
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in this container")
    rendered = render_pages(pdf_path, pages, dpi)
    all_items: list[dict] = []
    dropped: list[str] = []
    for page_num, img in rendered:
        items, dropped_here = extract_page(settings, img, page_num)
        all_items.extend(items)
        dropped.extend(dropped_here)

    # Merge pages that describe the same fixture. First value seen for a field wins.
    seen: dict[str, dict] = {}
    deduped: list[dict] = []
    for item in all_items:
        key = str(item.get("spec_number") or "").strip().upper()
        if key and key in seen:
            existing = seen[key]
            for k, v in item.items():
                if k.startswith("_"):
                    continue
                if not existing.get(k):
                    existing[k] = v
            continue
        if key:
            seen[key] = item
        deduped.append(item)

    return {
        "source_file": Path(pdf_path).name,
        "pages_processed": len(rendered),
        "fixtures_found": len(deduped),
        "fixtures": deduped,
        "dropped": dropped,
        "model": _model(settings),
    }


# ------------------------------------------------- appending into the sheet
COL_INDEX = {spec.key: i for i, spec in enumerate(SHEET_COLUMNS, 1)}
COL_HEADER = {spec.key: spec.header for spec in SHEET_COLUMNS}
# Never written to by a handwritten note, whatever the model returns.
NEVER_WRITE = {"image", "model_room_cost", "unit_cost", "tooling_cost", "total",
               # both formula columns, so a misread can never replace a formula
               "unit_total", "mr_qty"}

_NORM = re.compile(r"[^a-z0-9]+")


def _norm(text) -> str:
    return _NORM.sub(" ", str(text or "").lower()).strip()


SAME_NOTE_OVERLAP = 0.90   # near-identical wording, not merely similar


def already_there(cell_value, addition) -> bool:
    """Is this exact note already in the cell?

    Deliberately strict, and biased towards appending. We NEVER swallow a note
    that might be a correction: "24 inch" and "36 inch" share three words of
    four, and treating the second as a duplicate would silently discard
    somebody's correction. A duplicate phrasing in a cell is something a human
    can see and ignore; a note that was never written is invisible.

    The ordinary duplicate -- the same scan posted twice -- is stopped earlier,
    at the API, by the file's sha256. By the time anything reaches here it is a
    fresh scan, so the bar for calling it "already there" is high.
    """
    add = _norm(addition)
    if not add:
        return True
    have = _norm(cell_value)
    if not have:
        return False
    if add in have:
        return True
    want = set(add.split())
    if not want:
        return True
    want_nums = _numbers_in(add)
    for line in str(cell_value or "").replace(" / ", "\n").splitlines():
        words = set(_norm(line).split())
        if not words:
            continue
        if len(want & words) / len(want) < SAME_NOTE_OVERLAP:
            continue
        # Same words is not enough: a changed figure makes it a different note.
        if _numbers_in(line) == want_nums:
            return True
    return False


_DIGITS = re.compile(r"\d+(?:\.\d+)?")


def _numbers_in(text) -> frozenset:
    """Every figure in a note. "78\"W 42\" x 24\" OAH" -> {78, 42, 24}.

    A note whose figures differ from one already in the cell is never the same
    note, however similarly it is worded.
    """
    return frozenset(_DIGITS.findall(str(text or "")))


def _code_of(value) -> str:
    return _NORM.sub("", str(value or "").lower())


def find_item_rows(ws) -> dict[str, int]:
    """{normalised spec number: row}. Derived from the sheet, never assumed.

    The header row is found by looking for the SPEC. # header rather than
    trusting a fixed offset, because the sheet's top matter has changed more
    than once (the project-name row grew on 3 Oct).
    """
    spec_col = COL_INDEX["spec_number"]
    want = _code_of(COL_HEADER["spec_number"])
    header_row = 0
    for r in range(1, min(ws.max_row, 30) + 1):
        if _code_of(ws.cell(r, spec_col).value) == want:
            header_row = r
            break
    if not header_row:
        return {}
    rows: dict[str, int] = {}
    for r in range(header_row + 1, ws.max_row + 1):
        code = _code_of(ws.cell(r, spec_col).value)
        if code:
            rows.setdefault(code, r)
    return rows


def append_into_sheet(xlsx_path, fixtures: list[dict], *, mark: str = "") -> dict:
    """Append handwritten values into the matching rows of an existing sheet.

    Nothing is ever overwritten: a cell that holds a value gains the note on a
    new line beneath it. A fixture whose spec number is not on the sheet is not
    guessed at -- it is returned in `unplaced` for a person to deal with.
    """
    import openpyxl
    from openpyxl.styles import Alignment
    from openpyxl.utils import get_column_letter

    path = Path(xlsx_path)
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    rows = find_item_rows(ws)

    changes: list[dict] = []
    skipped: list[dict] = []
    unplaced: list[dict] = []

    if not rows:
        return {"ok": False, "why": "could not find the item rows in this sheet",
                "changes": [], "skipped": [], "unplaced": fixtures, "rows_seen": 0}

    for fx in fixtures:
        code = _code_of(fx.get("spec_number"))
        row = rows.get(code)
        if not row:
            unplaced.append({"spec_number": fx.get("spec_number"), "page": fx.get("_page"),
                             "values": {k: v for k, v in fx.items() if not k.startswith("_")}})
            continue
        for key, val in fx.items():
            if key.startswith("_") or key == "spec_number":
                continue
            if key in NEVER_WRITE or key not in COL_INDEX:
                continue
            val = str(val or "").strip()
            if not val:
                continue
            col = COL_INDEX[key]
            cell = ws.cell(row, col)
            before = "" if cell.value is None else str(cell.value)
            addition = f"{mark}{val}" if mark else val
            if already_there(before, val):
                skipped.append({"spec_number": fx.get("spec_number"), "column": COL_HEADER[key],
                                "value": val, "why": "already in the cell"})
                continue
            cell.value = f"{before}\n{addition}" if before.strip() else addition
            cell.alignment = Alignment(wrap_text=True,
                                       vertical=(cell.alignment.vertical or "top"),
                                       horizontal=cell.alignment.horizontal)
            changes.append({"spec_number": fx.get("spec_number"), "page": fx.get("_page"),
                            "cell": f"{get_column_letter(col)}{row}",
                            "column": COL_HEADER[key], "before": before, "added": val})
    if changes:
        wb.save(path)
    wb.close()
    return {"ok": True, "changes": changes, "skipped": skipped, "unplaced": unplaced,
            "rows_seen": len(rows), "cells_changed": len(changes)}


# ------------------------------------------------------------------- the job
def job_dir(settings, job_id: int) -> Path:
    return Path(settings.data_dir) / "handnotes" / str(int(job_id))


def start_job(db, settings, job_id: int) -> None:
    """Read and append on a thread: 19 pages is ~50s, too long for one request."""
    import threading

    threading.Thread(target=run_job, args=(db, settings, job_id),
                     name=f"handnotes-{job_id}", daemon=True).start()


def run_job(db, settings, job_id: int) -> None:
    import json
    import time
    import traceback

    t0 = time.time()
    d = job_dir(settings, job_id)
    try:
        row = db.one("SELECT * FROM handnote_jobs WHERE id = ?", (job_id,))
        if row is None:
            return
        scan = d / "scan.pdf"
        sheet = d / "sheet.xlsx"
        if not scan.is_file() or not sheet.is_file():
            raise RuntimeError("the scan or the sheet is missing on disk")

        read = extract(settings, scan)
        merged = append_into_sheet(sheet, read["fixtures"])
        if not merged.get("ok"):
            raise RuntimeError(merged.get("why") or "could not read the item rows in that sheet")

        # Pages that produced nothing at all. Named explicitly: a page with
        # handwriting that came back empty is the one failure nobody would
        # otherwise notice, and it is what the email has to say out loud.
        saw = {f.get("_page") for f in read["fixtures"]}
        quiet = [p for p in range(1, read["pages_processed"] + 1) if p not in saw]

        result = {
            "scan": read["source_file"],
            "pages": read["pages_processed"],
            "pages_with_nothing_read": quiet,
            "fixtures": read["fixtures_found"],
            "dropped_as_printed": read["dropped"],
            "cells_changed": merged["cells_changed"],
            "changes": merged["changes"],
            "already_there": merged["skipped"],
            "could_not_be_placed": merged["unplaced"],
            "item_rows_on_sheet": merged["rows_seen"],
        }
        status = "ready" if merged["cells_changed"] else "nothing"
        db.update("handnote_jobs", job_id, status=status, updated_at=now_iso_hn(),
                  model=read.get("model") or "", took_s=round(time.time() - t0, 1),
                  pages=read["pages_processed"], fixtures=read["fixtures_found"],
                  cells_changed=merged["cells_changed"], result=json.dumps(result))
        if row["run_id"]:
            db.add_event(row["run_id"],
                         f"Handwritten notes read from {read['source_file']}: "
                         f"{merged['cells_changed']} cell(s) updated, "
                         f"{len(merged['unplaced'])} note(s) could not be placed",
                         stage="review", level="info" if merged["cells_changed"] else "warn")
    except Exception as exc:  # noqa: BLE001 - the job must record its own failure
        db.update("handnote_jobs", job_id, status="error", updated_at=now_iso_hn(),
                  took_s=round(time.time() - t0, 1),
                  error=f"{type(exc).__name__}: {exc}",
                  result=json.dumps({"trace": traceback.format_exc()[-3000:]}))


def now_iso_hn() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")
