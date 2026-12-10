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
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import detect, geom, logos, render, verify
from .claude import Claude, ClaudeError
from .decide import (adjudicate, apply_rules, columns_by_template, corroborate,
                     drop_form_text, enforce_keeps, enforce_spec_columns,
                     entity_verdicts, trim_labels)
from .detect import Candidate
from .policy import load as load_policy, page_action
from .read import (dedupe, inventory_images, mine_metadata, page_to_dict,
                   read_page, reindex, render_pages, rulings, text_layer)
from .understand import (KEEP_ROLES, build_register, classify_pages,
                         inspect_unread, read_page_structure)

STAGES = ["ingest", "read", "understand", "detect", "decide", "render",
          "verify", "correct", "report"]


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
                           keep_pages: list[int], rnd: int) -> list[Candidate]:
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
            pages_ = [page] if page in reads else keep_pages
            for pg in pages_:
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
        pages = [page] if page in reads else keep_pages
        for pg in pages:
            pr = reads[pg]
            for c in detect.match_register(pr.words, reg, pg, pr.grid):
                c.source = "correction"
                c.reason = f"correction round {rnd}: {text[:60]}"
                out.append(c)
    return out, unmapped

def run(job_dir: Path, inputs: list[Path], project: str,
        policy: dict | None = None, progress=None) -> dict:
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = policy or load_policy()
    claude = Claude()
    t0 = time.time()
    timings: dict[str, float] = {}
    errors: list[str] = []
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
    if seeds:
        _log(job_dir, f"ingest: {len(seeds)} identity seeds from metadata")
    timings["ingest"] = round(time.time() - ts, 1)

    # -------------------------------------------------------------- L1 READ
    ts = stage("read")
    png_dir = job_dir / "pages"
    page_pngs = render_pages(merged, png_dir, dpi=cfg["render_dpi"])
    pages = list(range(1, len(page_pngs) + 1))
    png_by_page = {i + 1: p for i, p in enumerate(page_pngs)}
    images_by_page = inventory_images(merged, cfg["render_dpi"])

    def _read_one(p):
        pr = read_page(png_by_page[p], p)
        tl_words, quality, cid = text_layer(merged, p, cfg["render_dpi"])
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
            ocr_boxes = [w.box() for w in pr.words]
            extra = [t for t in tl_words
                     if not any(geom.overlap_frac(t.box(), b) > 0.2
                                or geom.overlap_frac(b, t.box()) > 0.2 for b in ocr_boxes)]
            pr.words = dedupe(pr.words + extra)
            reindex(pr)
        elif tl_words:
            pr.notes.append(f"text layer ignored (quality {quality})")
        grid = rulings(merged, p, cfg["render_dpi"], pr.width, pr.height)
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

    for p in keep_pages:
        pr = reads[p]
        w, grid = pr.words, pr.grid
        cands += detect.match_register(w, register, p, grid)
        cands += detect.match_patterns(w, p, grid)
        cands += detect.match_label_values(w, p, grid)
        cands += detect.candidates_from_regions(
            pr, structures[p], set(cfg.get("identity_roles", [])))
        keeps_by_page[p] = detect.keep_boxes(
            pr, structures[p], set(cfg.get("keep_roles", KEEP_ROLES)))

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
        out_, notes = cands_, []
        if cfg.get("enforce_keep_zones", True):
            out_, n = enforce_keeps(out_, keeps_by_page); notes += n
        out_, n = drop_form_text(out_); notes += n
        out_, n = trim_labels(out_, reads); notes += n
        out_, n = enforce_spec_columns(out_, reads, cols_by_page); notes += n
        return out_, notes

    painted = detect.merge_overlaps(settled + adjudicated)
    painted = detect.merge_overlaps(painted + _propagate_fields(painted, reads, keep_pages))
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
    flags: list[dict] = []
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
                                     cfg["size_cap_mb"], cfg["render_dpi"])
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
                                                 keep_pages, rounds + 1)
        review_flags.extend(unmapped)
        before = len(painted)
        painted = detect.merge_overlaps(painted + fixes)
        painted = detect.merge_overlaps(painted + _propagate_fields(painted, reads, keep_pages))
        painted, more_blocked = final_gates(painted)
        blocked += more_blocked
        added = len(painted) - before
        to_check = sorted({c.page for c in fixes})
        _log(job_dir, f"correct: {len(fixes)} candidate boxes, {added} new after "
                      f"merge, on pages {to_check}")
        timings["correct"] = round(timings.get("correct", 0) + time.time() - ts, 1)
        rounds += 1
        if added <= 0:
            break

    # ---------------------------------- over-redaction, diff, consistency
    ts = stage("verify (damage)")
    by_page = {}
    for c in painted:
        by_page.setdefault(c.page, []).append(c)

    disputed, over_errs = ([], [])
    if claude.available and painted and cfg.get("verify_overredaction", True):
        disputed, over_errs = verify.overredaction_audit(claude, painted)
        errors += over_errs
    damage = verify.spec_integrity({p: reads[p] for p in keep_pages},
                                   by_page, out_png)
    damage += verify.ink_loss(by_page, png_by_page)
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
                     start_dpi=cfg["render_dpi"])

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
        flags.append({"severity": "over_redaction", "page": d["page"],
                      "detail": f"removed but looks like spec: {d['text']}"})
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
