"""
The pipeline. L0 INGEST .. L8 REPORT.

Every layer writes its output to the job folder, which buys three things:
replay (change a prompt, re-run L3 onward without re-OCRing), debugging, and a
test harness that can score a change without touching the API.

Three structural changes from the previous build, each traceable to the Sunset
Station output:

  PAGE WORK RUNS IN PARALLEL.  OCR is a Tesseract subprocess and Claude calls
  are HTTP; both release the GIL, and both were being done strictly one page at
  a time. This is the largest available throughput win and it changes no
  decision, because every verdict that matters is taken at document level.

  THE HARD GATE.  enforce_keeps runs last, between deciding and painting, and
  after every correction round. Page 14 lost its item code; that is now
  structurally impossible rather than a judgment that went wrong.

  VERIFICATION NO LONGER SHARES THE DETECTOR'S BLIND SPOT.  A fresh identity
  list is built from the OUTPUT by a call that has never seen the register, the
  input and output word lists are diffed deterministically, and pages sharing a
  template are checked against each other for consistency.
"""
from __future__ import annotations

import csv
import re
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import detect, geom, logos, render, verify, units
from .claude import Claude, ClaudeError
from .decide import (adjudicate, apply_rules, columns_by_template, corroborate,
                     drop_form_text, drop_stray_fragments, mark_role_initials,
                     enforce_inventory, enforce_keeps,
                     drop_prose_guesses, drop_tiny_artwork,
                     require_second_source,
                     hold_artwork_on_drawings,
                     enforce_spec_columns, entity_verdicts, trim_labels)
from .detect import Candidate
from .policy import load as load_policy, page_action
from .read import (dedupe, inventory_images, mine_metadata, page_to_dict,
                   read_page, reindex, render_pages, rulings, text_layer)
from . import decide, inventory, locate
from .understand import (KEEP_ROLES, build_register, classify_pages,
                         inspect_unread, read_page_structure)

STAGES = ["ingest", "read", "understand", "detect", "decide", "render",
          "verify", "correct", "report"]



def _reading_differs(ocr_text: str, tl_text: str) -> bool:
    """True when an OCR word and a text-layer word on the same spot are different readings, not the same word."""
    from difflib import SequenceMatcher
    a = re.sub(r"[^a-z0-9]", "", ocr_text.lower())
    b = re.sub(r"[^a-z0-9]", "", tl_text.lower())
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() < 0.5

def _log(job: Path, msg: str) -> None:
    with (job / "log.txt").open("a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def merge_inputs(paths: list[Path], out: Path, job: Path) -> list[dict]:
    """Merge sources into one PDF. A broken file is a flag, never a silent drop.

    pikepdf's strict mode rejects files pdfplumber reads fine, so a bare
    pikepdf.open() as the merge gate loses good sources. Try lenient, then
    repair, then report.

    Merge-first is deliberate: one pass over the whole set means a design firm
    name that is crisp on file 3 gets caught on file 7 where it is faint.
    """
    import pikepdf

    manifest, pdf = [], pikepdf.Pdf.new()
    page_no = 1
    for p in paths:
        try:
            src = pikepdf.open(str(p))
        except Exception:
            try:
                src = pikepdf.open(str(p), allow_overwriting_input=True)
            except Exception as exc:
                manifest.append({"file": p.name, "ok": False,
                                 "error": f"{type(exc).__name__}: {exc}"[:160]})
                _log(job, f"ingest: FAILED to open {p.name}")
                continue
        n = len(src.pages)
        pdf.pages.extend(src.pages)
        manifest.append({"file": p.name, "ok": True, "pages": n,
                         "first_page": page_no, "last_page": page_no + n - 1})
        page_no += n
    if page_no == 1:
        raise RuntimeError("no readable PDF among the inputs")
    pdf.save(str(out))
    pdf.close()
    return manifest



# Labels whose VALUE identifies a party. Deliberately a short list: propagating
# every label would carry a single wrong decision onto every page -- the
# painted "SERIES" on Orleans page 3 would have spread to all eighteen.
PROPAGATE = {"project": "project", "projectname": "project", "client": "client",
             "owner": "owner", "property": "property", "hotel": "hotel",
             "jobno": "job", "job": "job", "consultantjob": "job", "projectno": "job",
             "preparedby": "preparedby", "designer": "designer", "designfirm": "designer"}


def _label_fields(pr) -> list[tuple[str, list]]:
    """(label key, value words) for every propagatable label on a page."""
    out = []
    for line in geom.lines(pr.words, pr.grid):
        for k, w in enumerate(line[:5]):
            if not detect.is_label_token(w.text):
                continue
            key = re.sub(r"[^a-z]", "", " ".join(x.text for x in line[:k + 1]).lower())
            key = next((v for kk, v in PROPAGATE.items() if key == kk or key.endswith(kk)), None)
            if not key:
                break
            val = []
            for x in line[k + 1:k + 11]:
                if detect.is_label_token(x.text):
                    break
                val.append(x)
            if val:
                out.append((key, val))
            break
    return out


def _propagate_fields(painted: list, reads: dict, pages: list[int]) -> list:
    """Same label, same treatment, on every page.

    Orleans carried one title block on nine pages and produced six different
    outcomes: the hotel name removed on some pages and readable on others, the
    job number likewise. A decision about a FIELD -- "the value after PROJECT
    NAME:" -- is now taken once and applied wherever that field appears.
    """
    fields = {p: _label_fields(reads[p]) for p in pages}

    def covered(p, w):
        cx, cy = (w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2
        return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                   for c in painted if c.page == p for b in c.boxes)

    removed = set()
    for p, fl in fields.items():
        for key, val in fl:
            if sum(covered(p, w) for w in val) >= max(1, len(val) / 2):
                removed.add(key)

    out = []
    for p, fl in fields.items():
        for key, val in fl:
            if key in removed:
                todo = [w for w in val if not covered(p, w)]
                if todo:
                    out.append(detect.make(p, todo, "propagation", "field_" + key,
                                           context=" ".join(w.text for w in val)[:200],
                                           reason=f"'{key}' value removed on another page"))
    return out


SEVERITY_ORDER = {"leak": 0, "over_redaction": 1, "review": 2,
                  "not_verified": 3, "info": 4}


def _tidy_flags(flags: list[dict]) -> list[dict]:
    """One row per distinct problem, worst first.

    FFE reported 111 leaks, which is one footer address repeated on 22 pages
    plus a handful of others. A reader cannot tell from that how many things
    are actually wrong, so the list gets ignored -- and an ignored report is
    the same as no report.
    """
    groups: dict[tuple, dict] = {}
    for f in flags:
        key = (f.get("severity", "info"),
               " ".join(str(f.get("detail", "")).lower().split())[:80])
        g = groups.setdefault(key, {**f, "pages": []})
        pg = f.get("page", 0)
        if pg and pg not in g["pages"]:
            g["pages"].append(pg)
    out = []
    for (sev, _), g in groups.items():
        pages = sorted(g.pop("pages", []))
        if len(pages) > 1:
            g["detail"] = f"{g['detail']}  [on {len(pages)} pages: " \
                          f"{', '.join(str(x) for x in pages[:12])}" \
                          f"{' ...' if len(pages) > 12 else ''}]"
            g["page"] = pages[0]
        out.append(g)
    out.sort(key=lambda f: (SEVERITY_ORDER.get(f.get("severity", "info"), 9),
                            f.get("page", 0)))
    return out


def _align_material_suppliers(register: dict) -> None:
    """Link entity names to the domains printed with them."""
    from . import locate
    domains = {d.lower() for d in register.get("material_domains", [])}
    for e in register.get("entities", []) or []:
        canon = locate.fold(e.get("canonical", ""))
        if not canon:
            continue
        for d in domains:
            label = locate.fold(d.split(".")[0].replace("www", ""))
            if label and (label == canon or label in canon or canon in label):
                e["type"] = "material_supplier"
                break
    # every kept supplier's own domain joins the exempt list
    extra = set(domains)
    for e in register.get("entities", []) or []:
        if e.get("type") in ("material_supplier", "component_supplier"):
            for v in e.get("variants", []) or []:
                v = str(v).lower()
                if "." in v and "/" not in v:
                    extra.add(v.strip())
    # A platform's own domain is never a supplier to source from, whatever
    # the understanding pass called it. Scrubbing it here keeps the leak
    # check, the column rules and the keep verdicts all working from the same
    # clean list instead of each re-deciding it.
    from .decide import PLATFORM_DOMAINS, _url_host
    _plat_stems = {d.split(".")[0] for d in PLATFORM_DOMAINS}
    extra = {d for d in extra
             if _url_host(d) not in PLATFORM_DOMAINS
             and _url_host(d).split(".")[0] not in _plat_stems}
    register["material_domains"] = sorted(extra)
    register["spec_references"] = [
        r for r in (register.get("spec_references") or [])
        if _url_host(str(r.get("text", ""))) not in PLATFORM_DOMAINS
        and _url_host(str(r.get("text", ""))).split(".")[0] not in _plat_stems]


def _box_signature(painted: list) -> set:
    """What is covered, to the nearest pixel. Order and count independent."""
    sig = set()
    for c in painted:
        for b in c.boxes:
            sig.add((c.page, round(b[0]), round(b[1]), round(b[2]), round(b[3])))
    return sig


def _same_entity(found: str, name: str) -> bool:
    """Does text read off the REDACTED page refer to this register name?

    Character-level folding is not enough. On Swish, OCR of the output turned
    "Bloom Lighting Group" into "Blaom Ligiiting Group" -- o became a, h became
    ii -- and a rule per confusion pair never ends. A similarity ratio over the
    normalised, folded strings handles the whole family.

    Mis-mapping here is cheap by construction: every name it can map TO is a
    register entity already confirmed for removal, so the worst case is painting
    a confirmed identity somewhere else on the page -- which is correct anyway.
    """
    from difflib import SequenceMatcher
    a = detect._ocr_fold(detect.norm(found))
    b = detect._ocr_fold(detect.norm(name))
    if len(a) < 5 or len(b) < 5:
        return a == b and bool(a)
    if a in b or b in a:
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.8


def _correction_candidates(outstanding: list[dict], register: dict, reads: dict,
                           keep_pages: list[int], rnd: int,
                           indexes: dict | None = None) -> list[Candidate]:
    """Turn verification findings back into boxes on the page.

    The first real Swish run found the same leaks three independent ways --
    the leak scan, re-registration and the vision audit all agreed on pages 1,
    6, 16 and 19 -- and two correction rounds later every one survived. The old
    code looked for the whole normalised phrase INSIDE A SINGLE WORD:

        hits = [w for w in words if target in norm(w.text)]

    so "swishlouisville" could never match, because no one word contains a
    two-word name. Only single-token leaks like an email were ever fixable.

    Three things now make a finding locatable:

      1. It is searched with the register matcher itself -- multi-word windows,
         interior-word drop, one-edit OCR slips -- not a substring test.
      2. The OUTPUT's spelling is mapped back to a register entity.
         Re-registration reads the redacted page, so it reports
         "Blaom Ligiiting Group"; the INPUT word list says "Bloom Lighting
         Group". Searching the input for the output's spelling cannot work, so
         the finding is resolved to the entity and all its variants are used.
      3. A URL is also reduced to its domain, because a long product URL wraps
         across rows and will not match whole, while its domain sits in one
         token.
    """
    ents = register.get("entities", [])
    out: list[Candidate] = []
    unmapped: list[dict] = []

    for item in outstanding:
        text = (item.get("text") or item.get("found") or "").strip()
        page = item.get("page") or 0
        if not text:
            continue      # a vision description with no quotable text

        # A finding is painted only if it maps to a KNOWN identity, or is a
        # contact detail by pattern. On Orleans the verifier wrongly named
        # "APRIL 12, 2024", "TYPICAL GUESTROOM" and "China brand" as leaks, and
        # correction painted whatever it was told -- the finding's own text was
        # always added as a variant. Anything unmapped is now a flag for a
        # person, never a box.
        is_contact = bool(detect.EMAIL.search(text) or detect.EMAIL_PART.search(text)
                          or detect.PHONE.search(text) or detect.URL.search(text))
        variants = {text} if is_contact else set()
        for e in ents:
            names = [e["canonical"], *e.get("variants", [])]
            if any(_same_entity(text, n) for n in names):
                variants |= set(names)
        # A URL finding paints URL TEXT only. It used to add the bare domain
        # as a register variant, and "bankerwire" squashed matched the words
        # "BANKER WIRE" in a caption -- a company name painted because its
        # website appeared nearby. Material suppliers' URLs are left alone.
        m = re.search(r"([A-Za-z0-9\-]{3,})\.(com|net|org|mx|ca|co|uk|au|io)\b",
                      text, re.I)
        if m:
            dom = m.group(1).lower()
            if any(dom in md for md in register.get("material_domains", [])):
                continue
            pages_ = [page] if page in reads else [p for p in keep_pages if p in reads]
            for pg in pages_:
                if pg not in reads:
                    continue
                hits = [w for w in reads[pg].words
                        if dom in detect.norm(w.text) and detect.URLISH.search(w.text)]
                for run_ in geom.runs(hits):
                    out.append(detect.make(pg, run_, "correction", "url",
                                           reason=f"correction round {rnd}: {text[:60]}"))
            variants.discard(text)
            if not variants:
                continue
        if not variants:
            unmapped.append(item)
            continue

        reg = {"entities": [{"id": "FIX", "type": item.get("type", "leak"),
                             "variants": sorted(variants, key=len, reverse=True)}]}
        pages = [page] if page in reads else [p for p in keep_pages if p in reads]
        for pg in pages:
            if pg not in reads:
                continue
            pr = reads[pg]
            idx = (indexes or {}).get(pg)
            # The line matcher first (exact and cheap), then the locator. The
            # locator is what makes a finding actionable at all: verification
            # named the Westin hotel on three pages and correction produced
            # zero boxes, because the same line matcher that missed it during
            # detection was asked to find it again.
            got = detect.match_register(pr.words, reg, pg, pr.grid)
            got += detect.match_register_located(pr.words, reg, pg, pr.grid,
                                                 index=idx)
            for c in detect.merge_overlaps(got):
                c.source = "correction"
                c.reason = f"correction round {rnd}: {text[:60]}"
                out.append(c)
    return out, unmapped

# Words in a project name that identify nobody: a type name, a test marker, a
# file-naming habit. Filtering them keeps a junk project name ("FFE", "test 2")
# from becoming a search term. Nothing company-specific belongs here.
_PROJECT_STOP = {
    "rfq", "rfqs", "quote", "quotes", "redaction", "redact", "test", "tests",
    "final", "copy", "new", "old", "draft", "ffe", "lighting", "light",
    "fixtures", "fixture", "spec", "specs", "package", "project", "bid",
    "hotel", "resort", "the", "and", "for", "v1", "v2", "v3", "rev",
}


def _project_seeds(project: str) -> list[str]:
    """Search terms from the project name the operator typed into the form."""
    raw = re.sub(r"[_\-]+", " ", str(project or ""))
    raw = re.sub(r"[^A-Za-z0-9 &.']+", " ", raw)
    words = [w for w in raw.split() if w]
    keep = [w for w in words
            if w.lower() not in _PROJECT_STOP and not w.isdigit() and len(w) > 2]
    if not keep:
        return []
    out = [" ".join(keep)] if len(keep) > 1 else []
    out += [w for w in keep if len(w) >= 4]
    # Deliberately role-free. Saying "project name" invited the model to file
    # the hotel as the PROJECT and then reach for another party as the client:
    # one run came back with "client_hotel_owner: Flick Mars, LP" and no design
    # firm at all. The operator knows a name matters here, not what it is.
    return [f"a party or property named in this job: {v}" for v in dict.fromkeys(out)]


_SNAP_SOURCES = {"register", "pattern", "correction", "label_value", "contact_block"}
_STRAIGHT = {"ocr", "text_layer", "ocr_faint", "ocr_invert"}


def snap_to_words(cands: list, reads: dict) -> list:
    """A box never cuts a word in half (4 Oct 2026, MonteCedro footer).

    A located register match can start a few characters late -- the factory copy showed "BL" before the
    box over "BLOOM LIGHTING GROUP" because the box began at x=119 while the word ran from x=85. Any
    horizontal word the box already covers by at least 30% is now covered whole. Image and logo boxes are
    left alone; the protection gates run after this, so protected words are still clipped out."""
    for c in cands:
        pr = reads.get(c.page)
        if pr is None or c.source not in _SNAP_SOURCES or not c.boxes:
            continue
        snapped = []
        for b in c.boxes:
            x0, y0, x1, y1 = b
            for w in pr.words:
                if w.source not in _STRAIGHT:
                    continue
                ix = min(x1, w.x1) - max(x0, w.x0)
                iy = min(y1, w.y1) - max(y0, w.y0)
                if ix <= 0 or iy <= 0:
                    continue
                share = ix * iy / max(1, (w.x1 - w.x0) * (w.y1 - w.y0))
                if 0.3 <= share < 0.999:
                    x0, y0, x1, y1 = min(x0, w.x0), min(y0, w.y0), max(x1, w.x1), max(y1, w.y1)
            snapped.append(type(b)((x0, y0, x1, y1)) if isinstance(b, (list, tuple)) else (x0, y0, x1, y1))
        c.boxes = snapped
    return cands


# Short forms a drawing actually prints. See _add_initial_variants' docstring.
_NOT_INITIALS = frozenset({
    "LED", "OAH", "OAL", "OAW", "CFA", "UL", "ETL", "NTS", "TBD", "TYP",
    "MFR", "QTY", "EA", "FT", "IN", "MM", "CM", "CD", "CCT", "CRI", "IP",
    "AC", "DC", "DIA", "REV", "DWG", "SIM", "GFI", "ADA", "FFE", "OFCI",
    "OFOI", "CFCI", "CFOI", "PS", "KS", "QQ", "K1", "K2", "K3", "K4",
    # 18 Oct 2026: _add_initial_variants had never run (it read "name" on a
    # register keyed by "canonical"), so this stoplist was never exercised and
    # held only drafting abbreviations. Turning the function on would have
    # painted ordinary English: measured over 55 runs, "3 and 7 Studio" yields
    # "AS" and one document prints a standalone "AS" 7 times. "WE" and "AM"
    # were generated too. An initialism that is also a common word is skipped:
    # the entity full name is still redacted, so the cost is possibly missing
    # one short-form leak, against painting every occurrence of a real word.
    # Over-redaction is the worse failure -- a factory PDF with holes in its
    # spec text cannot be quoted against.
    "AS", "AT", "IT", "IS", "AN", "IF", "ON", "OR", "TO", "SO", "BY", "WE",
    "US", "ME", "MY", "NO", "UP", "DO", "GO", "BE", "HE", "OF", "OK", "AM",
    "PM", "ALL", "AND", "THE", "FOR", "NOT", "NEW", "SEE", "USE", "ADD",
    "SET", "TOP", "END", "PER", "VIA", "OUT", "ONE", "TWO", "MAX", "MIN",
})
_KEEP_TYPES = frozenset({"material_supplier", "material", "component_supplier"})


def _add_initial_variants(register: dict) -> int:
    """Add each removable identity's initials to its own variants.

    11 Oct 2026 (Hotel Vin GR-503): with the MARKZEFF logo finally painted,
    the sheet still read "SUBMIT FINISH SAMPLE TO MZ FOR APPROVAL". A drawing
    uses the short form because the long one does not fit; the register only
    held the long one.
    """
    import re as _re

    have = set()
    for e in register.get("entities", []) or []:
        for v in [e.get("canonical") or e.get("name") or ""] + list(e.get("variants") or []):
            have.add(_re.sub(r"[^a-z0-9]+", "", str(v).lower()))
    added = 0
    for e in register.get("entities", []) or []:
        if (e.get("type") or "") in _KEEP_TYPES:
            continue
        # 18 Oct 2026: register entities carry the identity under "canonical"
        # (understand.py builds them that way; "name" only appears on OUTPUT,
        # pipeline.py:1216). Reading "name" here returned None for every
        # entity, so this function skipped all of them and had never once
        # added an initial since it was written on 11 Oct. The MARKZEFF "MZ"
        # leak it was built to close was therefore still open.
        name = str(e.get("canonical") or e.get("name") or "").strip()
        if not name:
            continue
        parts = [p for p in _re.split(r"[\s&/,.\-]+", name) if p]
        if len(parts) >= 2:
            ini = "".join(p[0] for p in parts if p[0].isalpha()).upper()
        else:
            # one word: only a CamelCase run has a short form ("MarkZeff").
            caps = _re.findall(r"[A-Z]", name[1:])
            ini = (name[:1] + "".join(caps)).upper() if caps else ""
        if not (2 <= len(ini) <= 4) or not ini.isalpha():
            continue
        if ini in _NOT_INITIALS or ini.lower() in have:
            continue
        e.setdefault("variants", []).append(ini)
        have.add(ini.lower())
        added += 1
    return added



def _norm_to_px(r: dict, w: int, h: int):
    """A reviewer's 0-1 rectangle in this page's pixel space, or None.

    Normalised on the wire so the caller never has to know the render DPI,
    which varies per page (large sheets are rendered down).
    """
    try:
        x0, y0, x1, y1 = (float(r["x0"]), float(r["y0"]),
                          float(r["x1"]), float(r["y1"]))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
        return None
    bx = (int(min(x0, x1) * w), int(min(y0, y1) * h),
          int(max(x0, x1) * w), int(max(y0, y1) * h))
    return bx if bx[2] > bx[0] and bx[3] > bx[1] else None


def run(job_dir: Path, inputs: list[Path], project: str,
        policy: dict | None = None, progress=None,
        suppress: list[dict] | None = None,
        add: list[dict] | None = None) -> dict:
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = policy or load_policy()
    claude = Claude()
    t0 = time.time()
    timings: dict[str, float] = {}
    errors: list[str] = []
    early_flags: list[dict] = []          # raised before the flag list exists
    workers = max(1, int(cfg.get("page_workers", 3)))

    def stage(name):
        if progress:
            progress(name)
        _log(job_dir, f"stage: {name}")
        return time.time()

    # ------------------------------------------------------------ L0 INGEST
    ts = stage("ingest")
    merged = job_dir / "merged.pdf"
    manifest = merge_inputs(inputs, merged, job_dir)
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    seeds = mine_metadata(merged) if cfg.get("mine_metadata", True) else []
    # The project name typed into the form was never used. On the Westin job
    # the operator typed the client's own name and nothing ever searched for
    # it. It is a hint, not proof, so it goes to the register as a seed and
    # has to be corroborated there like any other.
    seeds += _project_seeds(project)
    if seeds:
        _log(job_dir, f"ingest: {len(seeds)} identity seeds "
                      f"(metadata and project name)")
    timings["ingest"] = round(time.time() - ts, 1)

    # -------------------------------------------------------------- L1 READ
    ts = stage("read")
    png_dir = job_dir / "pages"
    page_pngs, page_dpi = render_pages(merged, png_dir, dpi=cfg["render_dpi"],
                                       max_pixels=int(cfg.get("max_page_pixels", 40_000_000)))
    big = {p: d for p, d in page_dpi.items() if d < cfg["render_dpi"]}
    if big:
        _log(job_dir, f"read: {len(big)} large-format page(s) rendered below "
                      f"{cfg['render_dpi']} dpi to fit memory: {big}")
    pages = list(range(1, len(page_pngs) + 1))
    png_by_page = {i + 1: p for i, p in enumerate(page_pngs)}
    images_by_page = inventory_images(merged, page_dpi)

    # A memory budget, not a fixed page count. Three letter pages (~8 MP each)
    # run together as before; a 40 MP drawing sheet takes most of the budget
    # and runs nearly alone. A page bigger than the whole budget still runs --
    # on its own.
    budget = float(cfg.get("page_pixel_budget", 48_000_000))
    in_flight = [0.0]
    gate = threading.Condition()

    def _px(p):
        from PIL import Image as _I
        with _I.open(png_by_page[p]) as im:
            return float(im.width * im.height)

    def _read_one(p):
        need = min(_px(p), budget)
        with gate:
            gate.wait_for(lambda: in_flight[0] + need <= budget or in_flight[0] == 0)
            in_flight[0] += need
        try:
            return _read_one_inner(p)
        finally:
            with gate:
                in_flight[0] -= need
                gate.notify_all()

    def _read_one_inner(p):
        pr = read_page(png_by_page[p], p)
        tl_words, quality, cid = text_layer(merged, p, page_dpi[p])
        pr.text_layer_quality = quality
        pr.cid_decoded = cid
        if cid:
            pr.notes.append("CID-encoded text layer decoded")
        if quality >= 0.45:                      # trustworthy: use as supplement
            pr.text_layer_used = True
            # OCR geometry wins. The text layer's positions come from font
            # metrics, not ink, and on Telluride some sat up to 100 px off the
            # actual glyphs; dedupe preferred them (confidence 100), so boxes
            # were painted beside words instead of on them -- "Jo█", "A████2024".
            # It also starved the word diff: Orleans compared 18 words across
            # 18 pages. The text layer now only ADDS words OCR did not find.
            # 4 Oct 2026 (MonteCedro): a ROTATED-pass word is not a reading of horizontal ink. The normal pass
            # missed "$2,097.60", the 270-degree pass read the same ink as "09°L60'7$", and that garbage then
            # blocked the text layer's own "$2,097.60" -- so the price was never seen and reached the factory.
            # Rotated words no longer block the text layer, and a rotated word lying on a horizontal
            # text-layer word is dropped as the artefact it is.
            rot = ("ocr_rot90", "ocr_rot270")
            ocr_words = [w for w in pr.words if w.source not in rot]

            def _hits(t):
                return [w for w in ocr_words
                        if geom.overlap_frac(t.box(), w.box()) > 0.2 or geom.overlap_frac(w.box(), t.box()) > 0.2]

            # 5 Oct 2026 (Houston p25): a low-confidence OCR MISreading must not block the PDF's own text. OCR read
            # the title block's "DATE: 09.18.26" as "PROJ 1012.00" (51% / 47%), the text-layer words were dropped
            # as "already read", and the date was never seen. When every OCR word on that spot is unsure and
            # reads something else, the text layer's word replaces them.
            replaced: set[int] = set()
            extra = []
            for t in tl_words:
                if t.source == "text_rot":     # always keep: vertical line grouping needs them
                    extra.append(t)
                    continue
                hits = _hits(t)
                if not hits:
                    extra.append(t)
                elif (t.source == "text_layer" and sum(c.isalnum() for c in t.text) >= 2
                      and all(h.conf < 60 and _reading_differs(h.text, t.text) for h in hits)):
                    extra.append(t)
                    replaced |= {id(h) for h in hits}
            flat = [t.box() for t in extra if t.source == "text_layer"]
            base = [w for w in pr.words
                    if id(w) not in replaced
                    and (w.source not in rot
                         or not any(geom.overlap_frac(w.box(), b) > 0.2 or geom.overlap_frac(b, w.box()) > 0.2
                                    for b in flat))]
            pr.words = dedupe(base + extra)
            reindex(pr)
        elif tl_words:
            pr.notes.append(f"text layer ignored (quality {quality})")
        grid = rulings(merged, p, page_dpi[p], pr.width, pr.height)
        if grid is not None and grid.has_columns:
            pr.grid = grid                       # vector rulings beat ink guesses
        pr.images = images_by_page.get(p, [])
        return p, pr

    reads: dict[int, object] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for p, pr in pool.map(_read_one, pages):
            reads[p] = pr
    page_texts = {p: " ".join(w.text for w in reads[p].words)[:6000]
                  for p in pages}
    for p in pages:
        _log(job_dir, f"read: page {p} - {len(reads[p].words)} words, "
                      f"text-layer quality {reads[p].text_layer_quality}, "
                      f"{len(reads[p].unread)} unread regions")
    (job_dir / "words.json").write_text(json.dumps(
        {str(p): page_to_dict(r) for p, r in reads.items()})[:40_000_000])
    timings["read"] = round(time.time() - ts, 1)

    clusters = geom.cluster({p: reads[p].fingerprint for p in pages})
    (job_dir / "templates.json").write_text(json.dumps(
        {f"T{i}": v for i, v in enumerate(clusters.values())}, indent=2))

    # -------------------------------------------------------- L2 UNDERSTAND
    ts = stage("understand")
    page_types: dict[int, dict] = {}
    register = {"entities": [], "spec_references": []}
    structures: dict[int, dict] = {p: {"regions": [], "identities": [],
                                       "keeps": [], "artwork_logos": []}
                                   for p in pages}

    if claude.available:
        page_types = classify_pages(claude, page_texts)
        register = build_register(claude, page_texts, seeds)
        for e in register.get("errors", []) or []:
            errors.append(e)
        _log(job_dir, "understand: "
                      f"{len(register.get('entities', []))} entities from "
                      f"{register.get('chunks', 1)} chunk(s), slots "
                      f"{register.get('slots', {})}")
        for role in register.get("slots_missing", []) or []:
            early_flags.append({"page": 0, "severity": "review",
                          "detail": f"no {role.replace('_', ' ')} named anywhere "
                                    f"in this package -- check by eye"})

        if cfg.get("use_page_structure", True):
            def _structure(p):
                return p, read_page_structure(claude, png_by_page[p], reads[p])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for p, (st, err) in pool.map(_structure, pages):
                    structures[p] = st
                    if err:
                        errors.append(err)
                    elif st.get("page_type") and p not in page_types:
                        page_types[p] = {"type": st["page_type"],
                                         "confidence": 0.7}
    else:
        errors.append("ANTHROPIC_API_KEY missing - no register, no structure, "
                      "no adjudication")
        page_types = {p: {"type": "spec_sheet", "confidence": 0.0,
                          "unverified": True} for p in pages}

    (job_dir / "register.json").write_text(json.dumps(register, indent=2))
    (job_dir / "page_types.json").write_text(json.dumps(page_types, indent=2))
    (job_dir / "structure.json").write_text(json.dumps(structures, indent=2))
    _log(job_dir, f"understand: {len(register.get('entities', []))} entities "
                  f"from {register.get('chunks', 0)} chunk(s)")
    timings["understand"] = round(time.time() - ts, 1)

    dropped = [p for p in pages
               if page_action(cfg, page_types.get(p, {}).get("type", "")) == "drop"]
    keep_pages = [p for p in pages if p not in dropped]

    # Findings that need a human decision rather than a box.
    review_flags: list[dict] = []

    # ------------------------------------------------------------ L3 DETECT
    ts = stage("detect")
    cands: list[Candidate] = []
    keeps_by_page: dict[int, list] = {}

    # One locator index per page, built once and reused by detection, by the
    # head pass below and by every correction round. Building it per variant
    # would be minutes a page.
    indexes: dict[int, locate.Index] = {}
    for p in keep_pages:
        pr = reads[p]
        w, grid = pr.words, pr.grid
        indexes[p] = locate.Index(w, grid)
        cands += detect.match_register(w, register, p, grid)
        cands += detect.match_register_located(w, register, p, grid,
                                               index=indexes[p])
        cands += detect.match_patterns(w, p, grid)
        cands += detect.match_units(w, p, grid)
        cands += detect.match_label_values(w, p, grid)
        if cfg.get("remove_contact_blocks", True):
            cands += detect.match_contact_blocks(w, p, grid)
        cands += detect.candidates_from_regions(
            pr, structures[p], set(cfg.get("identity_roles", [])))
        keeps_by_page[p] = detect.keep_boxes(
            pr, structures[p], set(cfg.get("keep_roles", KEEP_ROLES)))
        # 26 Oct 2026: regions a reviewer marked "do not redact" join the
        # keep zones. Same gate, already enforced per box in decide.py, so a
        # human decision takes exactly the path a detected keep already takes.
        for _r in (suppress or []):
            try:
                if int(_r.get("page", 0)) != p:
                    continue
            except (TypeError, ValueError):
                continue
            _bx = _norm_to_px(_r, pr.width, pr.height)
            if _bx:
                keeps_by_page[p].append(_bx)

    # An entity located anywhere in the package is corroborated. On pages that
    # do not have it yet, its distinctive head word alone may now be matched --
    # the only route to a title block OCR scrambled beyond a whole-name match,
    # and the direct fix for four identical pages coming out two different
    # ways. Never run for an entity we never located: a bare head word is
    # ordinary specification vocabulary.
    located = {c.entity_id for c in cands
               if c.source == "register" and c.entity_id}
    if located:
        found_pages = {(c.entity_id, c.page) for c in cands
                       if c.source == "register"}
        for p in keep_pages:
            missing = {e for e in located if (e, p) not in found_pages}
            if not missing:
                continue
            cands += detect.match_register_located(
                reads[p].words, register, p, reads[p].grid,
                index=indexes[p], heads_for=missing)

    # The city inside a client's name, on pages where that client was found.
    for p in keep_pages:
        here = {c.entity_id for c in cands
                if c.page == p and c.source == "register" and c.entity_id}
        if here:
            claimed = {i for c in cands if c.page == p and c.source == "register"
                       for i in (c.words or [])}
            cands += detect.match_place_words(reads[p].words, register, p, here,
                                              reads[p].grid, indexes.get(p),
                                              taken=claimed)

    # What the factory quotes from, worked out by rule before anything is
    # painted: item codes, the values of specification labels, electrical and
    # lamping values, dimensions, placeholders, and everything the register
    # named as a specification reference.
    # A name that matches a domain printed beside it is a material or
    # component supplier, whatever type the register guessed. On one Kansas
    # Star page "Banker Wire" was removed while its own URL was kept, and
    # "Nathan Allen Glass Studios" was kept while its URL was removed -- three
    # suppliers on one page, three different outcomes. The domain settles it.
    _align_material_suppliers(register)
    _n_ini = _add_initial_variants(register)
    if _n_ini:
        _log(job_dir, f"detect: {_n_ini} identity short form(s) added (initials a drawing prints instead of the full name)")

    inv_by_page: dict[int, dict] = {}
    if cfg.get("protect_inventory", True):
        refs = [r.get("text", "") for r in register.get("spec_references", [])]
        # Every party the register named, so the inventory can refuse to
        # protect one as a specification value (Hotel Vin, 11 Oct).
        _ident_names = []
        for _e in (register.get("entities") or []):
            _ident_names.append(_e.get("name") or "")
            _ident_names += list(_e.get("variants") or [])
        for p in keep_pages:
            inv_by_page[p] = inventory.build(reads[p], reads[p].grid,
                                             spec_refs=refs,
                                             index=indexes.get(p),
                                             identities=_ident_names)
        _log(job_dir, f"detect: {sum(len(v) for v in inv_by_page.values())} words "
                      f"protected as specification by rule")

    if cfg.get("use_repetition", True):
        for p, got in detect.repeated_marks(reads, keep_pages).items():
            cands += got

    if claude.available:
        verdicts_img, img_errs = logos.classify_images(
            claude, png_by_page, {p: images_by_page.get(p, []) for p in keep_pages})
        errors += img_errs
        cands += logos.candidates_from_images(
            {p: images_by_page.get(p, []) for p in keep_pages}, verdicts_img)
        for p in keep_pages:
            cands += logos.candidates_from_artwork(
                structures[p], png_by_page[p], reads[p])

        if cfg.get("inspect_unread_ink", True):
            jobs = []
            for p in keep_pages:
                for region in reads[p].unread[:int(cfg.get("max_unread_per_page", 3))]:
                    if region["area_frac"] > 0.35:
                        continue
                    jobs.append((p, region))

            def _inspect(item):
                p, region = item
                return p, inspect_unread(claude, png_by_page[p], region, p)

            if jobs:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for p, (found, err) in pool.map(_inspect, jobs):
                        if err:
                            errors.append(err)
                        elif found:
                            # Rule one: images are specification by default.
                            # Unread ink is often a PHOTOGRAPH, and a photo
                            # beside a brand caption reads as "identifying".
                            # Kansas Star lost all three material photos and
                            # Orleans page 15 its whole title block this way.
                            # Only a SMALL confirmed mark -- a flattened logo,
                            # a stamp -- is painted. Anything larger becomes a
                            # flag for a person.
                            if (found["box"][2] - found["box"][0]) * \
                               (found["box"][3] - found["box"][1]) <= \
                               cfg.get("max_unread_paint_frac", 0.012) * \
                               reads[p].width * reads[p].height \
                               and found.get("confidence", 0) >= 0.8:
                                cands += logos.candidates_from_unread([found], p)
                            else:
                                review_flags.append({
                                    "page": p, "found": found["what"],
                                    "type": "unread_mark",
                                    "detail": "large unreadable area vision thinks "
                                              "may identify a party -- not painted, "
                                              "check by eye"})

    cands = detect.merge_overlaps(cands)
    (job_dir / "candidates.json").write_text(
        json.dumps([c.dict() for c in cands], indent=2))
    (job_dir / "keep_zones.json").write_text(json.dumps(
        {str(p): [list(b) for b in v] for p, v in keeps_by_page.items()}, indent=2))
    _log(job_dir, f"detect: {len(cands)} candidates, "
                  f"{sum(len(v) for v in keeps_by_page.values())} keep zones")
    timings["detect"] = round(time.time() - ts, 1)

    # ------------------------------------------------------------ L4 DECIDE
    ts = stage("decide")
    verdicts = entity_verdicts(register, cfg)
    settled, unclear, rule_audit = apply_rules(cands, cfg, register, verdicts)
    promoted, unclear = corroborate(settled, unclear)
    settled += promoted

    adjudicated, audit, adj_errs = ([], [], [])
    if claude.available and unclear:
        adjudicated, audit, adj_errs = adjudicate(
            claude, unclear, register, page_types, cfg)
        errors += adj_errs

    cols_by_page = columns_by_template({p: reads[p] for p in keep_pages},
                                       {fp: [p for p in v if p in keep_pages]
                                        for fp, v in clusters.items()})

    def final_gates(cands_: list) -> tuple[list, list]:
        """Every gate, in one place, for the first pass and every correction."""
        out_, notes = snap_to_words(cands_, reads), []
        out_, n = mark_role_initials(out_, reads); notes += n
        if cfg.get("enforce_keep_zones", True):
            out_, n = enforce_keeps(out_, keeps_by_page); notes += n
        out_, n = drop_form_text(out_); notes += n
        out_, n = trim_labels(out_, reads); notes += n
        out_, n = enforce_spec_columns(out_, reads, cols_by_page); notes += n
        # A guessed box over one or two characters, then the protection gate:
        # nothing may sit on an item code, a specification value, an
        # electrical figure or a dimension.
        out_, n = drop_stray_fragments(out_, reads); notes += n
        out_, n = drop_prose_guesses(out_, reads, register); notes += n
        if cfg.get("guesses_need_a_second_source", True):
            out_, n = require_second_source(out_, page_types, reads); notes += n
        out_, n = drop_tiny_artwork(out_, reads, register); notes += n
        if cfg.get("protect_drawing_ink", True):
            out_, n = hold_artwork_on_drawings(out_, page_types, reads, register); notes += n
        if cfg.get("protect_inventory", True) and inv_by_page:
            out_, n = enforce_inventory(out_, inv_by_page, reads); notes += n
        return out_, notes

    agreed = decide.mark_agreement(settled + adjudicated) if cfg.get(
        "agreement_overrides_gates", True) else 0
    if agreed:
        _log(job_dir, f"decide: {agreed} candidate(s) agreed on by two "
                      f"independent sources")
    painted = detect.merge_overlaps(settled + adjudicated)
    _propagated = _propagate_fields(painted, reads, keep_pages)
    painted = detect.merge_overlaps(painted + _propagated)
    painted, blocked = final_gates(painted)

    (job_dir / "decisions.json").write_text(json.dumps(
        {"entity_verdicts": verdicts,
         "painted": [c.dict() for c in painted],
         "rule_audit": rule_audit,
         "adjudication": audit,
         "blocked_by_keep_zone": blocked}, indent=2))
    _log(job_dir, f"decide: {len(painted)} boxes "
                  f"({len(settled)} by rule, {len(adjudicated)} adjudicated, "
                  f"{len(blocked)} blocked by a keep zone)")
    timings["decide"] = round(time.time() - ts, 1)

    # ------------------------------------ L5 RENDER / L6 VERIFY / L7 CORRECT
    flags: list[dict] = list(early_flags)
    out_pdf = job_dir / "factory.pdf"
    review_pdf = job_dir / "review.pdf"
    rounds = 0
    size_info: dict = {}
    unverified: list[int] = []
    still_named: list[dict] = []

    # Per-page results persist ACROSS rounds. The first Swish run re-audited all
    # 28 pages in each of three rounds -- 84 vision calls where ~35 would do,
    # and verify came to over half of a 37-minute job. A page nothing touched
    # renders to identical pixels, so its previous verdict still stands; only
    # pages a correction actually changed are re-read and re-audited.
    leaks_by_page: dict[int, list] = {}
    visible_by_page: dict[int, list] = {}
    rereads: dict[int, object] = {}
    to_check = list(keep_pages)

    while True:
        ts = stage("render" if rounds == 0 else f"render (round {rounds + 1})")
        out_dir = job_dir / f"out_{rounds}"
        out_dir.mkdir(exist_ok=True)
        by_page: dict[int, list[Candidate]] = {}
        for c in painted:
            by_page.setdefault(c.page, []).append(c)

        def _paint(p):
            boxes = [b for c in by_page.get(p, []) for b in c.boxes]
            return p, render.paint(png_by_page[p], boxes,
                                   out_dir / f"page_{p:04d}.png", fill=cfg["fill"])

        out_png: dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for p, path in pool.map(_paint, keep_pages):
                out_png[p] = path
        size_info = render.build_pdf([out_png[p] for p in keep_pages], out_pdf,
                                     cfg["size_cap_mb"], cfg["render_dpi"],
                                     dpis=[page_dpi[p] for p in keep_pages])
        # Accumulate. These used to be ASSIGNED each round, so the report showed
        # only the last round's cost and ~950 s of a 2,245 s run went missing.
        timings["render"] = round(timings.get("render", 0) + time.time() - ts, 1)

        ts = stage("verify" if rounds == 0 else f"verify (round {rounds + 1})")
        _log(job_dir, f"verify: checking {len(to_check)} of {len(keep_pages)} pages")
        new_leaks, new_rereads = verify.leak_scan(
            out_png, register, to_check, progress=lambda m: _log(job_dir, m))
        rereads.update(new_rereads)
        for p in to_check:
            leaks_by_page[p] = [l for l in new_leaks if l["page"] == p]

        if claude.available and cfg.get("verify_vision", True):
            vis, unv = verify.vision_audit(claude, out_png, to_check,
                                           progress=lambda m: _log(job_dir, m))
            for p in to_check:
                visible_by_page[p] = [v for v in vis if v["page"] == p]
            unverified = sorted((set(unverified) - set(to_check)) | set(unv))

        still_named = []
        if claude.available and cfg.get("verify_reregistration", True):
            still_named, rr_err = verify.reregister(claude, rereads)
            if rr_err:
                errors.append(rr_err)
        timings["verify"] = round(timings.get("verify", 0) + time.time() - ts, 1)

        leaks = [l for p in keep_pages for l in leaks_by_page.get(p, [])]
        visible = [v for p in keep_pages for v in visible_by_page.get(p, [])]
        outstanding = leaks + visible + still_named
        # `rounds` counts CORRECTIONS APPLIED, not renders. max = 2 therefore
        # allows three renders: the first pass, then one after each correction.
        # The last render produces the file that actually ships, and the verify
        # after it reports the state of THAT file.
        if rounds >= cfg["max_correction_rounds"] or not outstanding:
            break

        # -------------------------------------------------------- L7 CORRECT
        ts = stage(f"correct (round {rounds + 1})")
        fixes, unmapped = _correction_candidates(outstanding, register, reads,
                                                 keep_pages, rounds + 1,
                                                 indexes=indexes)
        review_flags.extend(unmapped)
        before = _box_signature(painted)
        painted = detect.merge_overlaps(painted + fixes)
        painted = detect.merge_overlaps(painted + _propagate_fields(painted, reads, keep_pages))
        painted, more_blocked = final_gates(painted)
        blocked += more_blocked
        after = _box_signature(painted)
        to_check = sorted({c.page for c in fixes})
        _log(job_dir, f"correct: {len(fixes)} candidate boxes, "
                      f"{len(after - before)} new / {len(before - after)} gone "
                      f"after merge, on pages {to_check}")
        timings["correct"] = round(timings.get("correct", 0) + time.time() - ts, 1)
        rounds += 1
        # The old test was `len(painted) - before <= 0`, a COUNT. Merging
        # overlaps can lower the count while adding coverage: on FFE 353
        # correction boxes merged to a count 59 lower, the loop called that
        # "nothing changed", broke, and never re-rendered -- so the shipped
        # PDF had none of the fixes while the report and the review copy
        # showed all of them. Compare the set of boxes instead, so any change
        # in what is covered sends us round to render again.
        if after == before:
            break

    # ---------------------------------- over-redaction, diff, consistency
    ts = stage("verify (damage)")
    # 26 Oct 2026: the reviewer has the last word. Keep zones are not enough --
    # AUTHORITATIVE_SOURCES (register, image_logo, artwork_logo, unread,
    # correction) override a keep zone by design, and image_logo is exactly
    # what the picture-box rule stops on. Applied here, after every gate and
    # every correction round, so nothing downstream can paint it back.
    if suppress:
        _sup_px: dict[int, list] = {}
        for _r in suppress:
            try:
                _p = int(_r.get("page", 0))
            except (TypeError, ValueError):
                continue
            _pr = reads.get(_p)
            if _pr is None:
                continue
            _bx = _norm_to_px(_r, _pr.width, _pr.height)
            if _bx:
                _sup_px.setdefault(_p, []).append(_bx)
        if _sup_px:
            _kept, _dropped = [], 0
            for _c in painted:
                _zs = _sup_px.get(_c.page) or []
                if not _zs:
                    _kept.append(_c)
                    continue
                _bs = [_b for _b in _c.boxes
                       if not any(geom.overlap_frac(_b, _z) > 0.25 for _z in _zs)]
                _dropped += len(_c.boxes) - len(_bs)
                if _bs:
                    _c.boxes = _bs
                    _kept.append(_c)
            painted = _kept
            _log(job_dir, "reviewer suppression: %d box(es) left unpainted across "
                          "%d page(s)" % (_dropped, len(_sup_px)))
            early_flags.append({
                "severity": "review", "page": sorted(_sup_px)[0],
                "detail": "a reviewer marked %d region(s) 'do not redact'; "
                          "%d box(es) were not painted" % (
                              sum(len(v) for v in _sup_px.values()), _dropped)})

    # 26 Oct 2026: boxes a reviewer drew by hand. Appended after the gates and
    # after the suppression pass -- the gates exist to second-guess detectors,
    # not people, and a box drawn deliberately must not be trimmed away.
    if add:
        _added = 0
        for _r in (add or []):
            try:
                _p = int(_r.get("page", 0))
            except (TypeError, ValueError):
                continue
            _pr = reads.get(_p)
            if _pr is None:
                continue
            _bx = _norm_to_px(_r, _pr.width, _pr.height)
            if not _bx:
                continue
            painted.append(Candidate(
                page=_p,
                text=(str(_r.get("label") or "drawn by a reviewer"))[:120],
                boxes=[_bx], source="correction", kind="reviewer",
                reason="a reviewer drew this box on the review page"))
            _added += 1
        if _added:
            _log(job_dir, "reviewer additions: %d box(es) painted" % _added)
            early_flags.append({
                "severity": "review",
                "page": int((add or [{}])[0].get("page") or 1),
                "detail": "a reviewer drew %d region(s) to redact" % _added})

    by_page = {}
    for c in painted:
        by_page.setdefault(c.page, []).append(c)

    # 26 Oct 2026: the geometry of what actually shipped. Written here because
    # `painted` is final at this point -- corrections are done and this is the
    # same set the factory paint and the review render both consume. Both the
    # pixel box and a 0-1 normalised box are given, so a caller can draw an
    # overlay without knowing this page's render DPI.
    try:
        _fb = []
        for _p, _cs in sorted(by_page.items()):
            _pr = reads.get(_p)
            _w = getattr(_pr, "width", 0) or 0
            _h = getattr(_pr, "height", 0) or 0
            for _i, _c in enumerate(_cs):
                for _j, _b in enumerate(_c.boxes):
                    _fb.append({
                        "id": "p%d-%d-%d" % (_p, _i, _j),
                        "page": _p,
                        "px": [int(v) for v in _b],
                        "nx": ([round(_b[0] / _w, 6), round(_b[1] / _h, 6),
                                round(_b[2] / _w, 6), round(_b[3] / _h, 6)]
                               if _w and _h else None),
                        "source": _c.source,
                        "kind": _c.kind,
                        "text": (_c.text or "")[:160],
                        "why": (_c.reason or "")[:200],
                        # the sources that paint a whole image rather than a
                        # word -- these are what the picture-box rule stops on
                        "picture": _c.source in ("image_logo", "artwork_logo"),
                    })
        (job_dir / "final_boxes.json").write_text(json.dumps({
            "pages": {str(_p): {"w": getattr(reads.get(_p), "width", 0),
                                "h": getattr(reads.get(_p), "height", 0),
                                "dpi": page_dpi.get(_p)}
                      for _p in sorted(by_page)},
            "boxes": _fb,
        }, indent=1))
    except Exception as _exc:          # never fail a job over a debug artefact
        _log(job_dir, "final_boxes.json not written: %s" % _exc)

    disputed, over_errs = ([], [])
    if claude.available and painted and cfg.get("verify_overredaction", True):
        disputed, over_errs = verify.overredaction_audit(claude, painted)
        errors += over_errs
    damage = verify.spec_integrity({p: reads[p] for p in keep_pages},
                                   by_page, out_png)
    damage += verify.ink_loss(by_page, png_by_page)
    damage += verify.ink_delta(by_page, png_by_page, out_png)
    losses, diff_stats = ([], {})
    if cfg.get("verify_word_diff", True):
        losses, diff_stats = verify.word_diff(
            {p: reads[p] for p in keep_pages}, rereads, by_page, out_png=out_png)
    inconsistent = []
    if cfg.get("verify_consistency", True):
        inconsistent = verify.consistency(
            {fp: [p for p in v if p in keep_pages] for fp, v in clusters.items()},
            by_page)
    struct = verify.structure_check(out_pdf)

    # Over-redaction findings now ACT. They used to be reported and nothing
    # else: WAC shipped with "120-277VAC/24VDC" destroyed and correctly
    # flagged. A box is withdrawn only when it rests on a guess -- a region
    # role, a label's value, repetition, an adjudicated call -- never when a
    # register identity, a contact pattern or a logo put it there, because
    # removing one of those would re-open a leak.
    WITHDRAWABLE = {"region_role", "label_value", "repetition", "region"}

    def _real_loss(text: str) -> bool:
        """Is this finding worth acting on, or is it OCR noise?

        Re-reading a drawing sheet never gives the same characters twice: the
        word diff reports "|", "@", "\\", "IS", "1\"" and single digits by the
        dozen. Acting on those is what made the previous run withdraw boxes
        that were covering the hotel's own city line and re-open seven leaks.
        A loss has to be a real word before it can take a box away.
        """
        t = (text or "").strip()
        letters = sum(ch.isalnum() for ch in t)
        return len(t) >= 4 and letters >= 3

    hurt = {(d.get("page"), (d.get("text") or d.get("detail") or "")[:40])
            for d in (disputed + damage + losses)
            if _real_loss(d.get("text") or d.get("detail") or "")}
    hurt_pages = {p_ for p_, _ in hurt}
    withdrawn = []
    if cfg.get("withdraw_over_redaction", True) and hurt_pages:
        keep_c = []
        for c in painted:
            # A box that covers a party's name is never withdrawn, whatever
            # the damage pass says. Losing a little specification is a
            # nuisance; re-exposing the client is the failure this system
            # exists to prevent.
            identity = bool(getattr(c, "entity_id", "")) or c.kind in {
                "design_firm", "client_hotel_owner", "procurement_agent",
                "manufacturer", "person", "bloom", "vendor"}
            if (not identity and c.page in hurt_pages
                    and c.source in WITHDRAWABLE
                    and any(c.page == p_ and len(t) >= 4
                            and (t[:12].lower() in c.text.lower()
                                 or c.text[:12].lower() in t.lower())
                            for p_, t in hurt if t)):
                withdrawn.append({"page": c.page, "text": c.text[:80],
                                  "source": c.source})
                continue
            keep_c.append(c)
        if withdrawn:
            painted = keep_c
            by_page = {}
            for c in painted:
                by_page.setdefault(c.page, []).append(c)
            for p_ in sorted({w["page"] for w in withdrawn}):
                render.paint(png_by_page[p_], [b for c in by_page.get(p_, [])
                                               for b in c.boxes],
                             out_png[p_])
            size_info = render.build_pdf([out_png[p] for p in keep_pages], out_pdf,
                                         cap_mb=float(cfg["size_cap_mb"]),
                                         start_dpi=cfg["render_dpi"],
                                         line_art=bool(cfg.get("line_art_1bit")),
                                         dpis=[page_dpi[p] for p in keep_pages])
            _log(job_dir, f"correct: withdrew {len(withdrawn)} box(es) that "
                          f"covered specification, and re-rendered")
            # Re-check ONLY the pages that changed. Withdrawing a box can in
            # principle re-expose something, and the file that ships must be
            # the file that was checked.
            changed = sorted({w["page"] for w in withdrawn})
            re_leaks, _ = verify.leak_scan(
                {p_: out_png[p_] for p_ in changed}, register, changed)
            for l in re_leaks:
                flags.append({"severity": "leak", "page": l["page"],
                              "detail": f"after withdrawing a box: "
                                        f"{l['type']}: {l['found']}"})
            _log(job_dir, f"verify: re-checked {len(changed)} changed page(s), "
                          f"{len(re_leaks)} finding(s)")
    timings["verify_damage"] = round(time.time() - ts, 1)

    # ----------------------------------------------------------- review copy
    ts = stage("report")
    rev_dir = job_dir / "review_pages"
    rev_dir.mkdir(exist_ok=True)

    def _review(p):
        return p, render.review_page(png_by_page[p], by_page.get(p, []),
                                     rev_dir / f"page_{p:04d}.png",
                                     keeps=keeps_by_page.get(p, []))

    rev_pngs: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for p, path in pool.map(_review, pages):
            rev_pngs[p] = path
    render.build_pdf([rev_pngs[p] for p in pages], review_pdf, cap_mb=999.0,
                     start_dpi=cfg["render_dpi"],
                                         line_art=bool(cfg.get("line_art_1bit")), dpis=[page_dpi[p] for p in pages])

    # ----------------------------------------------------------------- flags
    for l in leaks:
        flags.append({"severity": "leak", "page": l["page"],
                      "detail": f"{l['type']}: {l['found']}"})
    for s in still_named:
        flags.append({"severity": "leak", "page": s.get("page", 0),
                      "detail": f"still named in the output: {s['found']} "
                                f"({s['type']})"})
    for v in visible:
        flags.append({"severity": "leak", "page": v["page"],
                      "detail": f"vision sees: {v['what']} ({v['where']})"})
    for d in disputed:
        # A date or a job number removed BY POLICY is not over-redaction. The
        # damage checker sees a value missing beside a label and says so, and
        # seven such lines per job buried the findings that mattered.
        t = (d.get("text") or "").strip()
        if units.DATE.fullmatch(t) or units.DATE.fullmatch(t.replace(" ", "")):
            continue
        flags.append({"severity": "over_redaction", "page": d["page"],
                      "detail": f"removed but looks like spec: {d['text']}"})
    damage = [d for d in damage
              if verify.worth_reporting(d.get("text") or d.get("detail") or "")
              or d.get("kind") in ("box_removed_nothing", "template_entity_missing")]
    for d in damage:
        flags.append({"severity": "over_redaction", "page": d["page"],
                      "detail": d["detail"]})
    for d in losses:
        flags.append({"severity": "over_redaction", "page": d["page"],
                      "detail": d["detail"]})
    for d in inconsistent:
        flags.append({"severity": "leak", "page": d["page"],
                      "detail": d["detail"]})
    for b in blocked:
        flags.append({"severity": "info", "page": b["page"],
                      "detail": f"{b['reason']}: {b['text']}"})
    # Things a person must look at: verifier findings that matched no known
    # identity, and large unreadable areas vision thought might identify
    # someone. None of these were painted.
    seen_rv = set()
    for r in review_flags:
        key = (r.get("page"), str(r.get("found", ""))[:60])
        if key in seen_rv:
            continue
        seen_rv.add(key)
        flags.append({"severity": "review", "page": r.get("page") or 0,
                      "detail": r.get("detail") or
                                f"verifier reports '{str(r.get('found',''))[:60]}' "
                                f"({r.get('type','?')}) - not a known identity, not "
                                f"painted; check by eye"})
    for p in unverified:
        flags.append({"severity": "not_verified", "page": p,
                      "detail": "verification call failed for this page"})
    for s in struct:
        flags.append({"severity": "structure", "page": 0, "detail": s["detail"]})
    if not claude.available or register.get("error"):
        flags.append({"severity": "not_verified", "page": 0,
                      "detail": "identity register could not be built - only "
                                "emails, phones, URLs and addresses were "
                                "removed. Treat this file as NOT redacted."})
    if claude.failures:
        flags.append({"severity": "not_verified", "page": 0,
                      "detail": f"{claude.failures} Claude call(s) failed after "
                                "retries - see errors"})
    if size_info.get("over_cap"):
        flags.append({"severity": "oversize", "page": 0,
                      "detail": f"{size_info['size_mb']} MB over "
                                f"{cfg['size_cap_mb']} MB cap"})
    for p, pr in reads.items():
        if pr.notes:
            flags.append({"severity": "info", "page": p,
                          "detail": "; ".join(pr.notes)})

    # ---------------------------------------------------------------- report
    rows = []
    for c in sorted(painted, key=lambda c: (c.page, c.box[1], c.box[0])):
        rows.append({"page": c.page, "text": c.text[:200], "category": c.kind,
                     "source": c.source, "entity": c.entity_id,
                     "boxes": len(c.boxes), "why": c.reason[:200],
                     "context": c.context[:200]})
    fieldnames = ["page", "text", "category", "source", "entity", "boxes",
                  "why", "context"]
    with (job_dir / "report.csv").open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=fieldnames)
        wtr.writeheader()
        wtr.writerows(rows)

    leak_count = sum(1 for f in flags if f["severity"] == "leak")
    over_count = sum(1 for f in flags if f["severity"] == "over_redaction")

    result = {
        "ok": True,
        "project": project,
        "policy_version": cfg["version"],
        "pages_in": len(pages),
        "pages_out": len(keep_pages),
        "pages_dropped": [{"page": p, "type": page_types.get(p, {}).get("type")}
                          for p in dropped],
        "boxes": len(painted),
        "box_rects": sum(len(c.boxes) for c in painted),
        "entities": [{"type": e["type"], "name": e["canonical"]}
                     for e in register.get("entities", [])],
        "templates": {f"T{i}": v for i, v in enumerate(clusters.values())},
        "scorecard": {"leaks": leak_count, "wrongly_removed": over_count,
                      **diff_stats},
        "keep_zones": sum(len(v) for v in keeps_by_page.values()),
        "blocked_by_keep_zone": len(blocked),
        "flags": flags,
        "flag_counts": {s: sum(1 for f in flags if f["severity"] == s)
                        for s in ("leak", "over_redaction", "review", "not_verified",
                                  "structure", "oversize", "info")},
        "needs_review": bool(leak_count or over_count
                             or any(f["severity"] in ("not_verified", "structure", "review")
                                    for f in flags)),
        "size_mb": size_info.get("size_mb"),
        "over_cap": size_info.get("over_cap", False),
        "correction_rounds": rounds,
        "claude": claude.usage(),
        "errors": errors,
        "timings_s": timings,
        "elapsed_s": round(time.time() - t0, 1),
        "files": {"factory": str(out_pdf), "review": str(review_pdf),
                  "report": str(job_dir / "report.csv")},
    }
    flags = _tidy_flags(flags)
    (job_dir / "result.json").write_text(json.dumps(result, indent=2))
    _log(job_dir, f"done in {result['elapsed_s']}s - {len(flags)} flags, "
                  f"{leak_count} leak, {over_count} over-redaction")
    timings["report"] = round(time.time() - ts, 1)
    return result


def cleanup_pages(job_dir: Path) -> None:
    """Drop the bulky intermediates once the deliverables are uploaded."""
    for d in ("pages", "review_pages"):
        shutil.rmtree(job_dir / d, ignore_errors=True)
    for d in job_dir.glob("out_*"):
        shutil.rmtree(d, ignore_errors=True)
