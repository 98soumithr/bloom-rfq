#!/usr/bin/env python3
"""
Patch routes_assets.py: classify every extracted image, delete nothing.

Supersedes patch_logos.py, which DROPPED logos and full-page crops. Nothing is
dropped now -- each image carries its verdict in its role, which n8n puts in the
filename, so a PM opens the folder and decides.

    RE-502_product_photo_01.png     the fixture
    RE-502_LOGO_02.png              OCR found a wordmark
    RE-502_PAGE_04.png              crop is the whole page
    RE-502_unclear_06.png           vision could not classify

Two steps.

STEP 1 -- OCR, free, runs on everything.
    Wordmark in an embedded raster        -> LOGO
    Drawing crop covering the page, dense -> PAGE
  Scored 9/9 on RE-502. Tuned against real output: psm 3 (psm 11 missed one of
  two identical Swish logos); confidence >= 45 with at least three alphabetic
  characters and 60% of the token alphabetic -- that ratio test is what keeps
  the Cotswold pendant, whose only OCR hits are '"nt,' (55) and 'er' (45).

STEP 2 -- Claude vision, only on what step 1 had no opinion about.
  Roughly a third of crops. Catches what OCR structurally cannot: a logo with
  no text in it, and a product photo that happens to carry a label.
  Returns product_photo | technical_drawing | logo | page_fragment | unclear.

Guardrail throughout: any failure keeps the image, unlabelled. Never lose a
product shot to an API hiccup or a missing dependency.

Run INSIDE the container. Revert patch_logos first if it was applied:
    python3 /app/patch_logos.py --revert      # if you ran it
    python3 /app/patch_classify.py
    python3 /app/patch_classify.py --revert
"""
import os
import shutil
import sys

TARGET = "/app/routes_assets.py"
BACKUP = "/app/routes_assets.py.preclassify"

HELPER = '''
# --- image classification ----------------------------------------------------
# Nothing here deletes. Each image gets a role; the role becomes part of the
# filename; a human decides what to remove.

# A drawing crop covering this share of the rendered page, AND carrying this
# many words, is a prose page rather than a drawing. Both conditions required:
# a genuine drawing that fills the page carries callouts, not sixty words.
FULL_PAGE_COVERAGE = 0.75
FULL_PAGE_WORDS = 60

# Tuned against real output. Logo wordmarks read at 72-96 confidence; the only
# fragments OCR finds on a product photograph are punctuation-laden noise, which
# the alphabetic-ratio test rejects.
LOGO_WORD_CONF = 45.0
LOGO_WORD_MIN_ALPHA = 3
LOGO_WORD_ALPHA_RATIO = 0.6

VISION_MODEL = os.environ.get("VISION_MODEL", "claude-sonnet-4-6")
VISION_ENABLED = os.environ.get("RFQ_VISION", "1") not in ("0", "false", "no")
VISION_MIN_PX = 120          # below this, not worth a call
VISION_TIMEOUT = 25.0

_VISION_PROMPT = (
    "This image was cropped out of a lighting specification document. "
    "Classify it as exactly one of:\\n"
    "  product_photo     - a photograph or render of the light fixture itself\\n"
    "  technical_drawing - an elevation, section or dimensioned drawing\\n"
    "  logo              - a company logo or wordmark\\n"
    "  page_fragment     - a slab of page text, a table, a form or checkboxes\\n"
    "  unclear           - none of the above, or you cannot tell\\n"
    "Reply with the single word only."
)
_VISION_ROLES = {"product_photo", "technical_drawing", "logo",
                 "page_fragment", "unclear"}


def _confident_words(img) -> int:
    """How many real words are printed in this crop.

    A logo carries its own wordmark and reads confidently. A product photograph
    yields only noise. Returns 0 if OCR is unavailable -- keep the image.
    """
    try:
        import pytesseract
        from PIL import ImageOps

        data = pytesseract.image_to_data(
            ImageOps.contain(img.convert("RGB"), (1600, 1600)),
            config="--psm 3", timeout=25,
            output_type=pytesseract.Output.DICT)
        n = 0
        for text, conf in zip(data["text"], data["conf"]):
            text = str(text).strip()
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                continue
            if conf < LOGO_WORD_CONF or not text:
                continue
            alpha = sum(ch.isalpha() for ch in text)
            if alpha >= LOGO_WORD_MIN_ALPHA and alpha / len(text) >= LOGO_WORD_ALPHA_RATIO:
                n += 1
        return n
    except Exception:
        return 0


def _classify_vision(png_bytes: bytes, width: int, height: int) -> str | None:
    """Ask Claude what this crop is. None on any failure -- caller keeps it."""
    if not VISION_ENABLED or min(width, height) < VISION_MIN_PX:
        return None
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import base64
        import httpx

        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": VISION_MODEL, "max_tokens": 16,
                  "messages": [{"role": "user", "content": [
                      {"type": "image", "source": {
                          "type": "base64", "media_type": "image/png",
                          "data": base64.b64encode(png_bytes).decode()}},
                      {"type": "text", "text": _VISION_PROMPT}]}]},
            timeout=VISION_TIMEOUT)
        r.raise_for_status()
        for block in r.json().get("content", []):
            if block.get("type") == "text":
                word = block["text"].strip().lower().split()[0].strip(".,")
                if word in _VISION_ROLES:
                    return word
        return None
    except Exception:
        return None


'''

OLD_SIG = '''def _assets_for_item(pdf_bytes: bytes, pages: list[int]) -> tuple[list[dict], list[str]]:'''
NEW_SIG = HELPER + '''def _assets_for_item(pdf_bytes: bytes, pages: list[int]) -> tuple[list[dict], list[str]]:'''

OLD_COUNTERS = '''    seen_hashes: set[str] = set()
    dupes = 0'''
NEW_COUNTERS = '''    seen_hashes: set[str] = set()
    dupes = 0
    tally: dict[str, int] = {}'''

OLD_RASTER = '''            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                dupes += 1
                continue
            seen_hashes.add(digest)
            role = "photo" if kept == 0 else f"image_{kept}"
            images.append({"role": role,
                           "filename": f"p{page_no}_{role}.png",'''
NEW_RASTER = '''            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                dupes += 1
                continue
            seen_hashes.add(digest)
            # Step 1: a wordmark means branding. Step 2 only for what is left.
            if _confident_words(crop):
                role = "LOGO"
            else:
                role = _classify_vision(data, crop.width, crop.height) or (
                    "photo" if kept == 0 else f"image_{kept}")
            tally[role] = tally.get(role, 0) + 1
            images.append({"role": role,
                           "filename": f"p{page_no}_{role}.png",'''

OLD_DRAW = '''                else:
                    seen_hashes.add(hashlib.sha256(data).hexdigest())
                    images.append({"role": "drawing",
                                   "filename": f"p{page_no}_drawing.png",'''
NEW_DRAW = '''                else:
                    seen_hashes.add(hashlib.sha256(data).hexdigest())
                    # Text is vector too, so on a prose page the "drawing"
                    # bounding box is the whole page.
                    if (crop.width * crop.height
                            >= page_img.width * page_img.height * FULL_PAGE_COVERAGE
                            and _confident_words(crop) >= FULL_PAGE_WORDS):
                        drole = "PAGE"
                    else:
                        drole = "drawing"
                    tally[drole] = tally.get(drole, 0) + 1
                    images.append({"role": drole,
                                   "filename": f"p{page_no}_{drole}.png",'''

OLD_NOTE = '''    if dupes:
        notes.append(f"{dupes} duplicate image(s) suppressed (repeated logo or header art)")'''
NEW_NOTE = '''    if dupes:
        notes.append(f"{dupes} duplicate image(s) suppressed (repeated logo or header art)")
    if tally:
        notes.append("images classified: " + ", ".join(
            f"{n} {r}" for r, n in sorted(tally.items(), key=lambda kv: -kv[1])))
    junk = tally.get("LOGO", 0) + tally.get("PAGE", 0) + tally.get("logo", 0) \\
        + tally.get("page_fragment", 0)
    if junk:
        notes.append(f"{junk} image(s) labelled for review -- delete if not wanted")'''


def main() -> int:
    if "--revert" in sys.argv:
        shutil.copy2(BACKUP, TARGET)
        print("reverted from", BACKUP)
        return 0

    src = open(TARGET).read()

    if "_classify_vision" in src:
        print("already patched, nothing to do")
        return 0
    if "seen_hashes" not in src:
        print("ABORT: run patch_dedup.py first -- this builds on it.")
        return 1
    if "_confident_words" in src:
        print("ABORT: patch_logos.py is still applied and this supersedes it.")
        print("Run:  python3 /app/patch_logos.py --revert   then try again.")
        return 1

    edits = [
        ("helper block", OLD_SIG, NEW_SIG),
        ("counters", OLD_COUNTERS, NEW_COUNTERS),
        ("raster loop", OLD_RASTER, NEW_RASTER),
        ("drawing branch", OLD_DRAW, NEW_DRAW),
        ("notes", OLD_NOTE, NEW_NOTE),
    ]
    for name, old, new in edits:
        if src.count(old) != 1:
            print(f"ABORT: '{name}' matched {src.count(old)} times, expected 1")
            return 1

    shutil.copy2(TARGET, BACKUP)
    for _, old, new in edits:
        src = src.replace(old, new, 1)

    compile(src, TARGET, "exec")
    open(TARGET, "w").write(src)
    print("patched. backup at", BACKUP)
    print("restart the container, then re-run an RFQ.")
    print("vision off:  docker exec ... -e RFQ_VISION=0   (or unset in compose)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
