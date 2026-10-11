"""
L6 VERIFY -- check the finished file, using methods that did not produce it.

The rule for this layer: NO CHECK MAY SHARE A SUBSTRATE WITH THE THING IT
CHECKS. Saloni's engine re-OCR'd the redacted page and reported what it could
READ, using names it had LEARNED. On Swish that produced 27 pages of PASS with
the design firm printed on nine of them, because "Vertie Estudio" was never
learned, so the check could not look for it. The rewrite repeated the shape of
that mistake: the leak scan searches for register variants, so anything the
register missed was invisible to detection and to verification simultaneously.
On Sunset Station that is exactly what happened to a named supplier.

So there are four checks, and they fail in different places:

  word diff             deterministic, no model. OCR the input, OCR the output,
                        diff. Every word that vanished must map to a painted
                        box; an unexplained disappearance IS over-redaction,
                        reported by name. This is what catches EDGES, an item
                        code and a truncated date without anyone reading a PDF.

  re-registration       build a FRESH identity list from the OUTPUT pages, by a
                        call that has never seen the input register. Anything
                        it names is a leak by definition, including identities
                        the original register never knew existed. This is the
                        check that has been structurally missing.

  blind vision audit    asks what it can SEE, told nothing about what was
                        removed -- catches what OCR structurally cannot, such
                        as a flattened logo.

  spec integrity        a known spec label whose value vanished, an item code
                        that disappeared, or a page that lost an unusual share
                        of its ink.

Re-OCR runs at a DIFFERENT psm from detection, because identical settings
reproduce identical blind spots.

A page whose checks could not run is NOT VERIFIED. It never looks clean.
"""
from __future__ import annotations

import io
import json
import re

import numpy as np
from PIL import Image

from . import geom
from .claude import Claude, ClaudeError
from .detect import EMAIL, PHONE, PHONE_INTL, URL, fuzzy_contains, norm
from .read import read_page

GENERIC_TOKENS = {
    "lighting", "light", "lights", "group", "studio", "studios", "design", "designs",
    "interior", "interiors", "associates", "associated", "partners", "company",
    "international", "hotel", "hotels", "resort", "casino", "inc", "llc", "corp",
    "architecture", "architects", "consulting", "consultants", "remodel", "guestroom",
    "guestrooms", "project", "procurement", "purchasing", "services", "industries",
    "glass", "metal", "works", "manufacturing", "custom", "brand", "email", "center",
    "event", "estudio", "https", "product", "products",
}

SPEC_LABELS = [
    "color temperature", "colour temperature", "finish", "dimensions",
    "overall dimensions", "oa dimensions", "ul approved", "ul listing",
    "wattage", "voltage", "lamp type", "socket", "quantity", "qty", "model",
    "model number", "item", "item number", "spec", "material", "materials",
    "mounting", "shade", "weight", "cord length", "lamping", "wiring",
    "switch", "backplate", "lead time", "installation",
]

ITEM_CODE = re.compile(r"^[A-Z]{1,5}[-.]?\d{2,5}[A-Z]?$|^[A-Z]{1,4}-[A-Z]{1,4}-\d{1,4}", re.I)

AUDIT_PROMPT = """This page is from a lighting specification that has been redacted \
before being sent to an overseas factory. Black rectangles cover removed content.

List anything still VISIBLE on this page that identifies a company, brand, design \
firm, person, hotel, or contact detail (phone, email, website, address) -- \
including logos and wordmarks drawn as artwork, and any text left readable beside \
or beneath a black box.

Ignore: the light fixtures themselves, technical drawings, dimensions, finishes, \
materials, item codes, certifications, room names, form labels, dates, and \
material or component suppliers named as what to use or match (a wire mesh, \
glass, fabric, trim or lamp brand, its model and its product web address).

Reply with JSON only:
{"visible":[{"what":"Vertie Estudio wordmark","where":"top right","text":"VERTIE ESTUDIO"}]}
If nothing identifying is visible: {"visible":[]}
"""

REREGISTER_PROMPT = """Below is the text read back off a redacted lighting RFQ that \
is about to be sent to an overseas factory. Every party's identity should already \
have been removed.

List every company, brand, design firm, procurement agent, supplier, person, \
hotel or property STILL NAMED in this text, and every contact detail (phone, \
email, website, postal address) still present.

Do not list: item or model codes, dimensions, finishes, materials, lamping, \
certifications such as UL or ETL, room and area names, column headings, form \
labels, dates, ordinary specification vocabulary, or a material or component \
supplier named as what to use or match (a wire mesh, glass, fabric, trim or \
lamp brand and its model).

Reply with JSON only:
{"still_named":[{"text":"BOII Lighting","type":"manufacturer","page":4}]}
If nothing is still named: {"still_named":[]}
"""

OVERREDACTION_PROMPT = """A lighting RFQ was redacted before going to a factory. \
Below are the texts that were blacked out, with the line each came from.

For each, say whether it was SPECIFICATION that the factory needs (dimensions, \
finishes, materials, lamping, wattage, voltage, colour temperature, item or model \
codes, certifications, quantities, mounting, room names, column headings, form \
labels, dates, ordinary words like Electrical, Lighting or Edges used in their \
ordinary sense) or an IDENTITY (a company, brand, person, hotel, or contact detail).

Reply with JSON only:
{"items":[{"i":0,"was":"specification","confidence":0.9}]}
"""


# ---------------------------------------------------------------- leak scan

def leak_scan(out_png_paths: dict, register: dict, pages: list[int],
              progress=None) -> tuple[list[dict], dict[int, object]]:
    """Re-OCR the OUTPUT and search for register variants and patterns.

    Returns the leaks AND the re-reads, so the word diff and the
    re-registration can reuse them rather than OCR-ing the output three times.
    psm 6 here against psm 3 in detection: the same settings reproduce the same
    blind spots.
    """
    # Probes are kept in their RAW form as well as normalised, because the
    # leak test is fuzzy: OCR of a redacted page mangles spelling, and an exact
    # substring test reported a plainly readable supplier name as absent.
    variants: list[tuple[str, str, str]] = []
    for e in register.get("entities", []):
        for v in e.get("variants", []):
            if len(norm(v)) >= 4:
                variants.append((v, e["canonical"], e["type"]))

    # Distinctive TOKENS of each identity, checked on their own. Verification
    # used to look only for whole identities, so "tyson@" (not "Tyson Stone",
    # not a full email) and "ORLEANS" (not the stored phrase) both passed on
    # Orleans while readable on the page. Generic words are excluded so
    # "Lighting" or "Group" alone never counts as a leak.
    frags: dict[str, tuple[str, str]] = {}
    for e in register.get("entities", []):
        for v in [e["canonical"], *e.get("variants", [])]:
            for tok in re.split(r"[^A-Za-z0-9]+", v):
                n = norm(tok)
                if len(n) >= 5 and not n.isdigit() and n not in GENERIC_TOKENS:
                    frags.setdefault(n, (e["canonical"], e["type"]))

    leaks: list[dict] = []
    rereads: dict[int, object] = {}
    for n, p in enumerate(pages, start=1):
        # Verify used to write one log line when it started and nothing until
        # it finished. On a 28-page file that is ten minutes of silence in
        # which you cannot tell running from wedged -- the same complaint the
        # status-screen design makes about a stage that holds too long.
        if progress:
            progress(f"verify: re-reading page {p} ({n} of {len(pages)})")
        png = out_png_paths.get(p)
        if png is None:
            continue
        try:
            pr = read_page(png, p, want_rotated=False, deskew=False, psm=6)
        except Exception:
            continue
        rereads[p] = pr
        joined = norm(" ".join(w.text for w in pr.words))
        from . import locate
        idx = locate.Index(pr.words)
        for probe, canonical, etype in variants:
            if fuzzy_contains(joined, probe):
                # Carry the words the leak was read from. Correction used to
                # get a name and have to find it again with the matcher that
                # had already missed it; on Westin that produced "correct: 0
                # candidate boxes" against 28 findings three checks agreed on.
                hits = idx.find(probe)
                leaks.append({"page": p, "found": canonical, "type": etype,
                              "how": "ocr_text",
                              "text": (hits[0].text if hits else probe)[:120],
                              "located": bool(hits)})
        seen_frag = set()
        for w in pr.words:
            n = norm(w.text)
            for f, (canonical, etype) in frags.items():
                if f in seen_frag or len(n) < 4:
                    continue
                if f == n or (len(f) >= 6 and f in n):
                    seen_frag.add(f)
                    leaks.append({"page": p, "found": w.text.strip()[:60],
                                  "type": etype, "how": f"fragment of {canonical}"})
        for w in pr.words:
            t = w.text.strip()
            if EMAIL.search(t):
                leaks.append({"page": p, "found": t[:80], "type": "email",
                              "how": "pattern"})
            elif PHONE.fullmatch(t) or PHONE_INTL.fullmatch(t):
                leaks.append({"page": p, "found": t[:40], "type": "phone",
                              "how": "pattern"})
            elif URL.search(t) and len(t) > 8:
                if any(md.split(".")[0] in t.lower() for md in register.get("material_domains", [])):
                    continue            # a material supplier's URL is kept on purpose
                leaks.append({"page": p, "found": t[:80], "type": "url",
                              "how": "pattern"})
    seen, out = set(), []
    for l in leaks:
        k = (l["page"], l["found"].lower())
        if k not in seen:
            seen.add(k)
            out.append(l)
    return out, rereads


# ---------------------------------------------------- independent re-register

def reregister(claude: Claude, rereads: dict[int, object],
               max_chars: int = 40000) -> tuple[list[dict], str | None]:
    """Name every identity still present in the OUTPUT, from scratch.

    This call has never seen the input register, so it cannot inherit its
    blind spots. Anything it names is a leak by definition -- including an
    identity the register never captured, which is the failure no other check
    in this system can detect.
    """
    parts, total = [], 0
    for p in sorted(rereads):
        t = " ".join(w.text for w in rereads[p].words)[:3000]
        if total + len(t) > max_chars:
            break
        parts.append(f"--- page {p} ---\n{t}")
        total += len(t)
    if not parts:
        return [], None
    try:
        res = claude.ask_json(REREGISTER_PROMPT + "\n\nTEXT:\n" + "\n".join(parts),
                              max_tokens=1500)
    except ClaudeError as exc:
        return [], f"re-registration failed: {exc}"
    out = []
    for r in res.get("still_named", []) or []:
        t = str(r.get("text", "")).strip()
        if not t:
            continue
        try:
            page = int(r.get("page", 0))
        except Exception:
            page = 0
        out.append({"page": page, "found": t[:100],
                    "type": str(r.get("type", "unknown"))[:40],
                    "how": "reregistration"})
    return out, None


# ------------------------------------------------------------- vision audit

def vision_audit(claude: Claude, out_png_paths: dict, pages: list[int],
                 progress=None) -> tuple[list[dict], list[int]]:
    """Ask a fresh call what it can still see. Returns (findings, unverified)."""
    findings: list[dict] = []
    unverified: list[int] = []
    for n, p in enumerate(pages, start=1):
        if progress:
            progress(f"verify: vision audit page {p} ({n} of {len(pages)})")
        png = out_png_paths.get(p)
        if png is None:
            continue
        try:
            for buf in _audit_images(png):
                res = claude.ask_json(AUDIT_PROMPT, images=[buf],
                                      max_tokens=600, task="audit")
                for v in res.get("visible", []) or []:
                    findings.append({"page": p,
                                     "what": str(v.get("what", ""))[:120],
                                     "where": str(v.get("where", ""))[:60],
                                     "text": str(v.get("text", ""))[:120]})
        except ClaudeError:
            unverified.append(p)
        except Exception:
            unverified.append(p)
    seen, out = set(), []
    for f in findings:
        k = (f["page"], f["text"].lower() or f["what"].lower())
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out, unverified


def _audit_images(png, max_px: int = 1400, tile_over: int = 2600) -> list[bytes]:
    """The page as one image, or as tiles when it is too big to read.

    A 36 x 48 inch drawing sheet shrunk to 1400 pixels has title-block text a
    few pixels high, so the one check that can see what OCR cannot was being
    handed an unreadable picture -- on exactly the pages where OCR is weakest.
    Large sheets are cut into overlapping quarters instead, each shrunk to a
    size a reader can actually use.
    """
    out: list[bytes] = []
    with Image.open(png) as img:
        rgb = img.convert("RGB")
        W, H = rgb.size
        if max(W, H) <= tile_over:
            small = rgb.copy()
            small.thumbnail((max_px, max_px))
            buf = io.BytesIO()
            small.save(buf, format="PNG", optimize=True)
            return [buf.getvalue()]
        ov = 0.08
        for gx in (0, 1):
            for gy in (0, 1):
                x0 = int(max(0, gx * W / 2 - ov * W))
                y0 = int(max(0, gy * H / 2 - ov * H))
                x1 = int(min(W, (gx + 1) * W / 2 + ov * W))
                y1 = int(min(H, (gy + 1) * H / 2 + ov * H))
                tile = rgb.crop((x0, y0, x1, y1))
                tile.thumbnail((max_px, max_px))
                buf = io.BytesIO()
                tile.save(buf, format="PNG", optimize=True)
                out.append(buf.getvalue())
    return out


# ------------------------------------------------------------- the word diff

# OCR against OCR, nothing else. The first real Swish run reported 1,998 words
# "removed" -- 30% of the document -- from 166 boxes. The cause: Swish's text
# layer scored well enough to be used, its tokens entered the input word list,
# and the output is image-only, so verify can only OCR it. OCR never reproduces
# a text layer's tokenisation ("811-823" vs "811", "-", "823"), so every
# text-layer token looked lost. Comparing like with like is the only fair test.
DIFFABLE_SOURCES = {"ocr"}   # the colour pass is deliberately excluded
CLEAN_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.,#&'/()\-]*$")


def _diffable(w) -> bool:
    """Is this word solid enough that losing it means something?

    The input read runs four OCR passes; the verify read runs one, at a
    different psm, deliberately. So the auxiliary passes -- rotated, faint,
    inverted -- produce tokens the verify read was never going to see, and
    counting those as losses buries the real ones. The first smoke test
    reported 358 wrongly-removed words, almost all of them reversed fragments
    such as 'WALI' and 'YAAOD' from the rotated pass.

    A loss is only evidence when the word was read by the primary pass, with
    reasonable confidence, and looks like a real token.
    """
    if w.source not in DIFFABLE_SOURCES or w.conf < 55:
        return False
    t = w.text.strip()
    if len(norm(t)) < 4 or not CLEAN_TOKEN.match(t):
        return False
    return sum(c.isalnum() for c in t) >= 3


def _still_there(png, w) -> bool:
    """Re-read one word's spot on the OUTPUT before calling it lost.

    The verify pass OCRs whole pages at a different setting on purpose, and
    that read sometimes garbles a token that is plainly intact -- on Orleans it
    reported item code LF-1103 as removed when it was untouched. A false
    over-redaction flag teaches people to ignore the report, so every candidate
    loss is re-checked on a crop around the word before it is reported.
    """
    import pytesseract
    try:
        with Image.open(png) as im:
            pad = max(8, (w.y1 - w.y0))
            crop = im.convert("L").crop((max(0, w.x0 - pad), max(0, w.y0 - pad // 2),
                                         w.x1 + pad, w.y1 + pad // 2))
        for psm in (7, 8):
            t = pytesseract.image_to_string(crop, config=f"--psm {psm}", timeout=20)
            if norm(w.text) and norm(w.text) in norm(t):
                return True
    except Exception:
        return False
    return False


def word_diff(reads: dict, rereads: dict, painted_by_page: dict,
              max_reported: int = 40, out_png: dict | None = None
              ) -> tuple[list[dict], dict]:
    """Every word that disappeared must be explained by a painted box.

    Deterministic, free, and it produces the wrongly-removed number directly --
    the second of the two numbers this system is supposed to ship on. Nothing
    else in the pipeline can see that an item code, the word EDGES or the year
    on a date were removed, because nothing else compares input to output.

    A word counts as explained when a painted box covers its centre. Anything
    else vanished for a reason no layer recorded, which is the definition of
    over-redaction.
    """
    losses: list[dict] = []
    stats = {"words_in": 0, "words_out": 0, "removed": 0, "explained": 0}

    for page, pr in reads.items():
        rr = rereads.get(page)
        if rr is None:
            continue
        boxes = []
        for c in painted_by_page.get(page, []):
            boxes.extend(c.boxes)

        after: dict[str, int] = {}
        for w in rr.words:
            after[norm(w.text)] = after.get(norm(w.text), 0) + 1
        before: dict[str, list] = {}
        for w in pr.words:
            if _diffable(w):
                before.setdefault(norm(w.text), []).append(w)

        stats["words_in"] += sum(len(v) for v in before.values())
        stats["words_out"] += len(rr.words)

        for key, occurrences in before.items():
            if not key:
                continue
            gone = len(occurrences) - after.get(key, 0)
            if gone <= 0:
                continue
            # Prefer to attribute the loss to occurrences that ARE covered.
            covered = [w for w in occurrences if _covered(w, boxes)]
            uncovered = [w for w in occurrences if not _covered(w, boxes)]
            stats["removed"] += gone
            stats["explained"] += min(gone, len(covered))
            unexplained = gone - len(covered)
            stats["unexplained"] = stats.get("unexplained", 0) + max(0, unexplained)
            for w in uncovered[:max(0, unexplained)]:
                if out_png and page in out_png and _still_there(out_png[page], w):
                    stats["unexplained"] = max(0, stats.get("unexplained", 0) - 1)
                    continue
                losses.append({
                    "page": page, "text": w.text[:60],
                    "box": list(w.box()),
                    "kind": "unexplained_loss",
                    "detail": f"'{w.text[:40]}' is no longer readable but no "
                              f"box covers it",
                })
    losses.sort(key=lambda d: (-len(d["text"]), d["page"]))
    return losses[:max_reported], stats


def _covered(w, boxes) -> bool:
    cx, cy = (w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


# ---------------------------------------------------------- spec integrity

def spec_integrity(reads: dict, painted_by_page: dict,
                   out_png_paths: dict) -> list[dict]:
    """Deterministic damage checks. No model involved."""
    flags: list[dict] = []
    for page, pr in reads.items():
        boxes = []
        for c in painted_by_page.get(page, []):
            boxes.extend(c.boxes)
        if not boxes:
            continue

        words = sorted(pr.words, key=lambda w: (w.y0, w.x0))

        # a) a known spec label whose value was entirely covered
        for i, w in enumerate(words):
            label = w.text.rstrip(":").lower()
            if label not in SPEC_LABELS:
                continue
            after = [x for x in words[i + 1:i + 6]
                     if abs((x.y0 + x.y1) / 2 - (w.y0 + w.y1) / 2) < 14
                     and x.x0 > w.x1]
            if after and all(_covered(x, boxes) for x in after):
                flags.append({"page": page, "kind": "spec_value_removed",
                              "detail": f"'{w.text}' value fully covered"})

        # b) an item code that was painted. Policy keeps catalogue and model
        #    numbers; page 14 of Sunset Station lost its ITEM cell, which makes
        #    that line unquotable.
        for w in words:
            if ITEM_CODE.match(w.text.strip()) and _covered(w, boxes):
                flags.append({"page": page, "kind": "item_code_removed",
                              "detail": f"item-code-shaped token '{w.text}' "
                                        f"was covered"})

        # c) a page that lost an unusual share of its ink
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


# --------------------------------------------------- did the box do anything

def worth_reporting(text: str) -> bool:
    """Four characters, three of them alphanumeric.

    Re-OCR of a drawing sheet differs from the first read on punctuation and
    single characters every time. Reporting each one buried the real findings:
    one run listed 127 "wrongly removed" items of which nearly all were "|",
    "@" or "IS".
    """
    t = (text or "").strip()
    return len(t) >= 4 and sum(ch.isalnum() for ch in t) >= 3


def ink_delta(painted_by_page: dict, in_png: dict, out_png: dict,
              min_frac: float = 0.02) -> list[dict]:
    """Every box must have removed ink. Deterministic, no model, no OCR.

    A box drawn in the wrong place, or one token short, is indistinguishable
    from a good box everywhere else in the pipeline -- the page 7 title block
    shipped with the hotel name covered to "AIRPOR" and a "T" left readable,
    and nothing in the system noticed. Comparing the ink inside each box
    before and after is exact: a box over blank paper removed nothing and is
    mislocated; a box whose neighbouring pixels still carry ink on the same
    line is worth a look.

    Reported, never acted on automatically: the answer to a mislocated box is
    to locate it properly, not to guess a bigger one.
    """
    out: list[dict] = []
    for page, cands in painted_by_page.items():
        src, dst = in_png.get(page), out_png.get(page)
        if not src or not dst:
            continue
        try:
            with Image.open(src) as a, Image.open(dst) as b:
                before = np.asarray(a.convert("L"), dtype=np.uint8)
                after = np.asarray(b.convert("L"), dtype=np.uint8)
        except Exception:
            continue
        if before.shape != after.shape:
            continue
        H, W = before.shape
        for c in cands:
            for bx in c.boxes:
                x0, y0, x1, y1 = (max(0, int(bx[0])), max(0, int(bx[1])),
                                  min(W, int(bx[2])), min(H, int(bx[3])))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                ink = float((before[y0:y1, x0:x1] < 200).mean())
                if ink < min_frac:
                    out.append({
                        "page": page, "kind": "box_removed_nothing",
                        "detail": f"a box at ({x0},{y0}) covers blank paper "
                                  f"-- '{c.text[:40]}' is probably still "
                                  f"readable somewhere else on this page",
                    })
    return out


# ------------------------------------------------------- consistency check

def consistency_by_entity(clusters: dict[str, list[int]], painted_by_page: dict,
                          min_pages: int = 2) -> list[dict]:
    """Pages of one template must remove the same PARTIES.

    Counting boxes is too coarse: Westin pages 3 and 8 carried a similar
    number of boxes to their siblings because the dates and the project number
    were painted, and only the hotel name was missing. Comparing which
    entities were painted names the specific miss.
    """
    flags: list[dict] = []
    for fp, pages in clusters.items():
        if len(pages) < min_pages:
            continue
        ents: dict[int, set] = {}
        for p in pages:
            ents[p] = {c.entity_id for c in painted_by_page.get(p, [])
                       if getattr(c, "entity_id", "")}
        common: dict[str, int] = {}
        for got in ents.values():
            for e in got:
                common[e] = common.get(e, 0) + 1
        expected = {e for e, n in common.items() if n > len(pages) / 2}
        for p in pages:
            missing = expected - ents[p]
            for e in sorted(missing):
                flags.append({
                    "page": p, "kind": "template_entity_missing",
                    "detail": f"entity {e} is removed on "
                              f"{common[e]} of the {len(pages)} pages sharing "
                              f"this layout, but not on this one",
                })
    return flags


def consistency(clusters: dict[str, list[int]], painted_by_page: dict,
                min_pages: int = 3) -> list[dict]:
    """Pages of the same template should be redacted the same way.

    Sunset Station is fifteen pages of two templates, and the vendor block was
    painted on one page and left readable on four others of the same template.
    Within a cluster that is a MISS, not a difference, and the system can say so
    itself rather than us noticing by reading the PDF.
    """
    flags: list[dict] = []
    for fp, pages in clusters.items():
        if len(pages) < min_pages:
            continue
        counts = {p: sum(len(c.boxes) for c in painted_by_page.get(p, []))
                  for p in pages}
        vals = sorted(counts.values())
        median = vals[len(vals) // 2]
        if median == 0:
            continue
        for p, n in counts.items():
            if n < median * 0.5:
                flags.append({
                    "page": p, "kind": "template_inconsistency",
                    "detail": f"{n} boxes here against a typical {median} on "
                              f"the {len(pages)} pages sharing this layout",
                })
    return flags


# ------------------------------------------------------ over-redaction audit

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
                                 "context": c.context[:160], "source": c.source,
                                 "confidence": float(row.get("confidence", 0.5))})
    return disputed, errors


# ------------------------------------------------------------- structure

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



def ink_loss(painted_by_page: dict, png_by_page: dict, min_frac: float = 0.008,
             midtone: float = 0.30) -> list[dict]:
    """Flag any box that covered PICTURE content rather than text.

    The word diff counts words. Kansas Star lost three material photographs and
    scored wrongly_removed 5, because a photo is not a word. Text is nearly
    black-and-white; a photograph or render is mostly mid-tones. A painted box
    over a sizeable area of mid-tone pixels in the ORIGINAL page is picture
    content destroyed, and is reported by page.
    """
    flags: list[dict] = []
    for page, cands in painted_by_page.items():
        png = png_by_page.get(page)
        if png is None:
            continue
        try:
            with Image.open(png) as im:
                g = np.asarray(im.convert("L"))
        except Exception:
            continue
        H, W = g.shape
        for c in cands:
            for b in c.boxes:
                a = (b[2] - b[0]) * (b[3] - b[1])
                if a < min_frac * W * H:
                    continue
                reg = g[max(0, int(b[1])):int(b[3]), max(0, int(b[0])):int(b[2])]
                if reg.size == 0:
                    continue
                m = float(((reg > 40) & (reg < 215)).mean())
                if m >= midtone:
                    flags.append({"page": page, "kind": "picture_covered",
                                  "detail": f"a {a / (W * H):.0%} box over picture content "
                                            f"({c.source}: {c.text[:50]})"})
    return flags
