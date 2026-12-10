#!/usr/bin/env python3
"""
Patch routes_assets.py: drop what the classifier identifies, rather than
labelling it and shipping it.

patch_classify.py labelled logos and full-page crops and let a human delete
them. Having watched the labels come out correct on real RFQs, there is no
reason to ship the files -- skipping is also cheaper, since a dropped crop
costs no base64, no transfer and no Drive upload.

Dropped roles:
    LOGO           step 1, a wordmark was read in the crop
    PAGE           step 1, the "drawing" box covers a dense text page
    logo           step 2, vision called it a logo (catches textless marks)
    page_fragment  step 2, vision called it page furniture

Kept: product_photo, technical_drawing, photo, image_N, drawing, unclear.
Anything vision could not classify is KEPT -- an extra file in a folder is
cheaper than a missing product shot.

The counts still appear in the notes, so the scoring report says what was
removed and you can tell the filter is working without opening Drive.

Run INSIDE the container:
    python3 /app/patch_drop.py
    python3 /app/patch_drop.py --revert
"""
import shutil
import sys

TARGET = "/app/routes_assets.py"
BACKUP = "/app/routes_assets.py.prelabeldrop"

OLD_ROLES = '''_VISION_ROLES = {"product_photo", "technical_drawing", "logo",
                 "page_fragment", "unclear"}'''
NEW_ROLES = '''_VISION_ROLES = {"product_photo", "technical_drawing", "logo",
                 "page_fragment", "unclear"}

# Roles that never reach an item folder. "unclear" is deliberately absent:
# an extra file is cheaper than a missing product photo.
DROP_ROLES = {"LOGO", "PAGE", "logo", "page_fragment"}'''

OLD_RASTER = '''            tally[role] = tally.get(role, 0) + 1
            images.append({"role": role,
                           "filename": f"p{page_no}_{role}.png",'''
NEW_RASTER = '''            tally[role] = tally.get(role, 0) + 1
            if role in DROP_ROLES:
                # Skip before encoding to base64 and shipping it. kept is not
                # incremented, so the next real image is still "photo".
                continue
            images.append({"role": role,
                           "filename": f"p{page_no}_{role}.png",'''

OLD_DRAW = '''                    tally[drole] = tally.get(drole, 0) + 1
                    images.append({"role": drole,
                                   "filename": f"p{page_no}_{drole}.png",'''
NEW_DRAW = '''                    tally[drole] = tally.get(drole, 0) + 1
                    if drole in DROP_ROLES:
                        continue
                    images.append({"role": drole,
                                   "filename": f"p{page_no}_{drole}.png",'''

OLD_NOTE = '''    junk = tally.get("LOGO", 0) + tally.get("PAGE", 0) + tally.get("logo", 0) \\
        + tally.get("page_fragment", 0)
    if junk:
        notes.append(f"{junk} image(s) labelled for review -- delete if not wanted")'''
NEW_NOTE = '''    junk = sum(tally.get(r, 0) for r in DROP_ROLES)
    if junk:
        notes.append(f"{junk} image(s) dropped as branding or page furniture")'''


def main() -> int:
    if "--revert" in sys.argv:
        shutil.copy2(BACKUP, TARGET)
        print("reverted from", BACKUP)
        return 0

    src = open(TARGET).read()

    if "DROP_ROLES" in src:
        print("already patched, nothing to do")
        return 0
    if "_classify_vision" not in src:
        print("ABORT: run patch_classify.py first -- this builds on it.")
        return 1

    edits = [
        ("drop-roles set", OLD_ROLES, NEW_ROLES),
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
