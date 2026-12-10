#!/usr/bin/env python3
"""
Patch routes_assets.py: deduplicate images within an item.

The problem: a studio logo sits at the top of every page, so it is cropped and
kept once per page. CB-506 came back with eleven images, three of which were
byte-identical at 13810 bytes. CB-101 had six, all identical at 5454.

The fix: hash each encoded PNG and skip any the item has already produced.
Byte-identical images across pages are branding by definition -- two different
fixtures never render to identical bytes -- so this cannot drop a real product
photo, and it needs no threshold tuning.

Scope is per item, deliberately. Deduplicating across the whole document would
leave the logo in exactly one item's folder, which looks intentional and is
worse than leaving it in all of them.

Run INSIDE the container:
    python3 /app/patch_dedup.py
    python3 /app/patch_dedup.py --revert
"""
import re
import shutil
import sys

TARGET = "/app/routes_assets.py"
BACKUP = "/app/routes_assets.py.predupe"

OLD_SIG = '''def _assets_for_item(pdf_bytes: bytes, pages: list[int]) -> tuple[list[dict], list[str]]:
    """Return the images for one item, plus notes on anything that misfired."""
    images: list[dict] = []
    notes: list[str] = []
    if not pages:
        return images, ["no pages mapped to this item"]
'''

NEW_SIG = '''def _assets_for_item(pdf_bytes: bytes, pages: list[int]) -> tuple[list[dict], list[str]]:
    """Return the images for one item, plus notes on anything that misfired."""
    images: list[dict] = []
    notes: list[str] = []
    # Studio logos sit at the top of every page and get cropped once per page.
    # Byte-identical output across pages is branding, never a product, so hash
    # what we keep and skip repeats. Per item, not per document -- see header.
    seen_hashes: set[str] = set()
    dupes = 0
    if not pages:
        return images, ["no pages mapped to this item"]
'''

OLD_RASTER = '''            data = _encode_png(crop)
            if data is None:
                notes.append(f"page {page_no}: image {idx} failed to encode, suppressed")
                continue
            role = "photo" if kept == 0 else f"image_{kept}"'''

NEW_RASTER = '''            data = _encode_png(crop)
            if data is None:
                notes.append(f"page {page_no}: image {idx} failed to encode, suppressed")
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                dupes += 1
                continue
            seen_hashes.add(digest)
            role = "photo" if kept == 0 else f"image_{kept}"'''

OLD_DRAW = '''                data = _encode_png(crop)
                if data is None:
                    notes.append(f"page {page_no}: drawing crop failed to encode")
                else:
                    images.append({"role": "drawing",'''

NEW_DRAW = '''                data = _encode_png(crop)
                if data is None:
                    notes.append(f"page {page_no}: drawing crop failed to encode")
                elif hashlib.sha256(data).hexdigest() in seen_hashes:
                    dupes += 1
                else:
                    seen_hashes.add(hashlib.sha256(data).hexdigest())
                    images.append({"role": "drawing",'''

OLD_RETURN = '''        if kept == 0 and vcount < DRAWING_VECTOR_FLOOR:
            notes.append(f"page {page_no}: no usable image found")

    return images, notes'''

NEW_RETURN = '''        if kept == 0 and vcount < DRAWING_VECTOR_FLOOR:
            notes.append(f"page {page_no}: no usable image found")

    # Report rather than hide it: the count tells you the filter is working
    # without opening the output folder, and a high number means the source
    # carries heavy page branding.
    if dupes:
        notes.append(f"{dupes} duplicate image(s) suppressed (repeated logo or header art)")

    return images, notes'''


def main() -> int:
    if "--revert" in sys.argv:
        shutil.copy2(BACKUP, TARGET)
        print("reverted from", BACKUP)
        return 0

    src = open(TARGET).read()

    if "seen_hashes" in src:
        print("already patched, nothing to do")
        return 0

    edits = [
        ("function signature", OLD_SIG, NEW_SIG),
        ("raster loop", OLD_RASTER, NEW_RASTER),
        ("drawing branch", OLD_DRAW, NEW_DRAW),
        ("return", OLD_RETURN, NEW_RETURN),
    ]
    for name, old, new in edits:
        if src.count(old) != 1:
            print(f"ABORT: '{name}' matched {src.count(old)} times, expected 1")
            print("File differs from what this patch was written against. Nothing changed.")
            return 1

    shutil.copy2(TARGET, BACKUP)
    for _, old, new in edits:
        src = src.replace(old, new, 1)

    # hashlib import
    if not re.search(r"^import hashlib$", src, re.M):
        src = re.sub(r"^import io$", "import hashlib\nimport io", src, count=1, flags=re.M)
        if "import hashlib" not in src:
            src = re.sub(r"^(from __future__.*\n)", r"\1import hashlib\n", src,
                         count=1, flags=re.M)

    compile(src, TARGET, "exec")          # syntax check before writing
    open(TARGET, "w").write(src)
    print("patched. backup at", BACKUP)
    print("restart the container, then re-run an RFQ.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
