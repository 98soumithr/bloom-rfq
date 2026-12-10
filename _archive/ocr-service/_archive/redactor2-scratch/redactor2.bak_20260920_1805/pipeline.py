"""
The pipeline. L0 INGEST .. L8 REPORT.

Every layer writes its output to the job folder, which buys three things:
replay (change a prompt, re-run L3 onward without re-OCRing), debugging, and a
test harness that can score a change without touching the API.
"""
from __future__ import annotations

import csv
import json
import shutil
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from . import detect, logos, render, verify
from .claude import Claude, ClaudeError
from .decide import adjudicate, apply_rules
from .detect import Candidate
from .policy import load as load_policy, page_action
from .read import (inventory_images, page_to_dict, read_page, render_pages,
                   text_layer)
from .understand import build_register, classify_pages

STAGES = ["ingest", "read", "understand", "detect", "decide", "render",
          "verify", "correct", "report"]


def _log(job: Path, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with (job / "log.txt").open("a") as fh:
        fh.write(line + "\n")


def merge_inputs(paths: list[Path], out: Path, job: Path) -> list[dict]:
    """Merge sources into one PDF. A broken file is a flag, never a silent drop.

    pikepdf's strict mode rejects files pdfplumber reads fine, so a bare
    pikepdf.open() as the merge gate loses good sources. Try lenient, then
    repair, then report.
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


def run(job_dir: Path, inputs: list[Path], project: str,
        policy: dict | None = None, progress=None) -> dict:
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = policy or load_policy()
    claude = Claude()
    t0 = time.time()
    timings: dict[str, float] = {}
    errors: list[str] = []

    def stage(name):
        if progress:
            progress(name)
        _log(job_dir, f"stage: {name}")
        return time.time()

    # ---------------------------------------------------------- L0 INGEST
    ts = stage("ingest")
    merged = job_dir / "merged.pdf"
    manifest = merge_inputs(inputs, merged, job_dir)
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    timings["ingest"] = round(time.time() - ts, 1)

    # ------------------------------------------------------------ L1 READ
    ts = stage("read")
    png_dir = job_dir / "pages"
    page_pngs = render_pages(merged, png_dir, dpi=cfg["render_dpi"])
    pages = list(range(1, len(page_pngs) + 1))
    png_by_page = {i + 1: p for i, p in enumerate(page_pngs)}

    images_by_page = inventory_images(merged, cfg["render_dpi"])
    reads: dict[int, object] = {}
    page_texts: dict[int, str] = {}
    for p in pages:
        pr = read_page(png_by_page[p], p)
        tl_words, quality = text_layer(merged, p, cfg["render_dpi"])
        pr.text_layer_quality = quality
        if quality >= 0.45:                      # trustworthy: use as supplement
            pr.text_layer_used = True
            pr.words += tl_words
            from .read import _dedupe
            pr.words = _dedupe(pr.words)
        elif tl_words:
            pr.notes.append(f"text layer ignored (quality {quality})")
        pr.images = images_by_page.get(p, [])
        reads[p] = pr
        page_texts[p] = " ".join(w.text for w in pr.words)[:6000]
        _log(job_dir, f"read: page {p} — {len(pr.words)} words, "
                      f"text-layer quality {quality}")
    (job_dir / "words.json").write_text(json.dumps(
        {str(p): page_to_dict(r) for p, r in reads.items()})[:40_000_000])
    timings["read"] = round(time.time() - ts, 1)

    # ------------------------------------------------------ L2 UNDERSTAND
    ts = stage("understand")
    page_types, register = {}, {"entities": [], "spec_references": []}
    if claude.available:
        page_types = classify_pages(claude, page_texts)
        register = build_register(claude, page_texts)
        if register.get("error"):
            errors.append(f"register: {register['error']}")
    else:
        errors.append("ANTHROPIC_API_KEY missing — no register, no adjudication")
        page_types = {p: {"type": "spec_sheet", "confidence": 0.0,
                          "unverified": True} for p in pages}
    (job_dir / "register.json").write_text(json.dumps(register, indent=2))
    (job_dir / "page_types.json").write_text(json.dumps(page_types, indent=2))
    _log(job_dir, f"understand: {len(register.get('entities', []))} entities")
    timings["understand"] = round(time.time() - ts, 1)

    dropped = [p for p in pages
               if page_action(cfg, page_types.get(p, {}).get("type", "")) == "drop"]
    keep_pages = [p for p in pages if p not in dropped]

    # ---------------------------------------------------------- L3 DETECT
    ts = stage("detect")
    cands: list[Candidate] = []
    for p in keep_pages:
        w = reads[p].words
        cands += detect.match_register(w, register, p)
        cands += detect.match_patterns(w, p)
        cands += detect.match_label_values(w, p)

    if claude.available:
        verdicts, img_errs = logos.classify_images(claude, png_by_page,
                                                   {p: images_by_page.get(p, [])
                                                    for p in keep_pages})
        errors += img_errs
        cands += logos.candidates_from_images(
            {p: images_by_page.get(p, []) for p in keep_pages}, verdicts)
        for p in keep_pages:
            got, err = logos.sweep_page(claude, png_by_page[p], p, reads[p].words)
            cands += got
            if err:
                errors.append(err)
    cands = detect.merge_overlaps(cands)
    (job_dir / "candidates.json").write_text(
        json.dumps([c.dict() for c in cands], indent=2))
    _log(job_dir, f"detect: {len(cands)} candidates")
    timings["detect"] = round(time.time() - ts, 1)

    # ---------------------------------------------------------- L4 DECIDE
    ts = stage("decide")
    settled, unclear = apply_rules(cands, cfg, register)
    adjudicated, audit, adj_errs = ([], [], [])
    if claude.available and unclear:
        adjudicated, audit, adj_errs = adjudicate(
            claude, unclear, register, page_types, cfg)
        errors += adj_errs
    painted = detect.merge_overlaps(settled + adjudicated)
    (job_dir / "decisions.json").write_text(json.dumps(
        {"painted": [c.dict() for c in painted], "audit": audit}, indent=2))
    _log(job_dir, f"decide: {len(painted)} boxes "
                  f"({len(settled)} by rule, {len(adjudicated)} adjudicated)")
    timings["decide"] = round(time.time() - ts, 1)

    # ------------------------------------ L5 RENDER / L6 VERIFY / L7 CORRECT
    flags: list[dict] = []
    out_pdf = job_dir / "factory.pdf"
    review_pdf = job_dir / "review.pdf"
    rounds = 0
    size_info: dict = {}

    while True:
        ts = stage("render" if rounds == 0 else f"render (round {rounds + 1})")
        out_dir = job_dir / f"out_{rounds}"
        out_dir.mkdir(exist_ok=True)
        by_page: dict[int, list[Candidate]] = {}
        for c in painted:
            by_page.setdefault(c.page, []).append(c)
        out_png = {}
        for p in keep_pages:
            out_png[p] = render.paint(
                png_by_page[p], [c.box for c in by_page.get(p, [])],
                out_dir / f"page_{p:04d}.png", fill=cfg["fill"])
        size_info = render.build_pdf([out_png[p] for p in keep_pages], out_pdf,
                                     cfg["size_cap_mb"], cfg["render_dpi"])
        timings["render"] = round(time.time() - ts, 1)

        ts = stage("verify" if rounds == 0 else f"verify (round {rounds + 1})")
        leaks = verify.leak_scan(out_png, register, keep_pages)
        visible, unverified = ([], [])
        if claude.available:
            visible, unverified = verify.vision_audit(claude, out_png, keep_pages)
        damage = verify.spec_integrity(
            {p: reads[p] for p in keep_pages}, by_page, out_png)
        timings["verify"] = round(time.time() - ts, 1)

        if rounds >= cfg["max_correction_rounds"] or not (leaks or visible):
            break

        # ------------------------------------------------------ L7 CORRECT
        ts = stage(f"correct (round {rounds + 1})")
        added = 0
        affected: set[int] = set()
        for l in leaks:
            p = l["page"]
            target = detect.norm(l["found"])
            for w in reads[p].words:
                if target and target in detect.norm(w.text):
                    painted.append(Candidate(p, w.text, w.box(), "correction",
                                             l.get("type", "leak"),
                                             context="found by leak scan"))
                    affected.add(p)
                    added += 1
        for v in visible:
            p = v["page"]
            if claude.available:
                got, _ = logos.sweep_page(claude, out_png[p], p, reads[p].words)
                for c in got:
                    c.source = "correction"
                    painted.append(c)
                    affected.add(p)
                    added += 1
        painted = detect.merge_overlaps(painted)
        _log(job_dir, f"correct: added {added} boxes on {len(affected)} pages")
        timings[f"correct_{rounds + 1}"] = round(time.time() - ts, 1)
        rounds += 1
        if added == 0:
            break

    # ------------------------------------------- over-redaction + integrity
    ts = stage("verify (over-redaction)")
    disputed, over_errs = ([], [])
    if claude.available and painted:
        disputed, over_errs = verify.overredaction_audit(claude, painted)
        errors += over_errs
    struct = verify.structure_check(out_pdf)
    timings["verify_over"] = round(time.time() - ts, 1)

    # -------------------------------------------------------- review copy
    ts = stage("report")
    rev_dir = job_dir / "review_pages"
    rev_dir.mkdir(exist_ok=True)
    by_page = {}
    for c in painted:
        by_page.setdefault(c.page, []).append(c)
    rev_pngs = [render.review_page(png_by_page[p], by_page.get(p, []),
                                   rev_dir / f"page_{p:04d}.png")
                for p in pages]
    render.build_pdf(rev_pngs, review_pdf, cap_mb=999.0,
                     start_dpi=cfg["render_dpi"])

    # ------------------------------------------------------------- flags
    for l in leaks:
        flags.append({"severity": "leak", "page": l["page"],
                      "detail": f"{l['type']}: {l['found']}"})
    for v in visible:
        flags.append({"severity": "leak", "page": v["page"],
                      "detail": f"vision sees: {v['what']} ({v['where']})"})
    for d in disputed:
        flags.append({"severity": "over_redaction", "page": d["page"],
                      "detail": f"removed but looks like spec: {d['text']}"})
    for d in damage:
        flags.append({"severity": "over_redaction", "page": d["page"],
                      "detail": d["detail"]})
    for p in unverified:
        flags.append({"severity": "not_verified", "page": p,
                      "detail": "verification call failed for this page"})
    for s in struct:
        flags.append({"severity": "structure", "page": 0, "detail": s["detail"]})
    if not claude.available or register.get("error"):
        flags.append({"severity": "not_verified", "page": 0,
                      "detail": "identity register could not be built — only "
                                "emails, phones, URLs and addresses were removed. "
                                "Treat this file as NOT redacted."})
    if claude.failures:
        flags.append({"severity": "not_verified", "page": 0,
                      "detail": f"{claude.failures} Claude call(s) failed after "
                                "retries — see errors"})
    if size_info.get("over_cap"):
        flags.append({"severity": "oversize", "page": 0,
                      "detail": f"{size_info['size_mb']} MB over "
                                f"{cfg['size_cap_mb']} MB cap"})
    for p, pr in reads.items():
        if pr.notes:
            flags.append({"severity": "info", "page": p,
                          "detail": "; ".join(pr.notes)})

    # ------------------------------------------------------------ report
    rows = []
    for c in sorted(painted, key=lambda c: (c.page, c.box[1], c.box[0])):
        rows.append({"page": c.page, "text": c.text[:200], "category": c.kind,
                     "source": c.source, "entity": c.entity_id,
                     "context": c.context[:200]})
    with (job_dir / "report.csv").open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                             ["page", "text", "category", "source", "entity",
                              "context"])
        wtr.writeheader()
        wtr.writerows(rows)

    result = {
        "ok": True,
        "project": project,
        "policy_version": cfg["version"],
        "pages_in": len(pages),
        "pages_out": len(keep_pages),
        "pages_dropped": [{"page": p,
                           "type": page_types.get(p, {}).get("type")}
                          for p in dropped],
        "boxes": len(painted),
        "entities": [{"type": e["type"], "name": e["canonical"]}
                     for e in register.get("entities", [])],
        "flags": flags,
        "flag_counts": {s: sum(1 for f in flags if f["severity"] == s)
                        for s in ("leak", "over_redaction", "not_verified",
                                  "structure", "oversize")},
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
    _log(job_dir, f"done in {result['elapsed_s']}s — {len(flags)} flags")
    timings["report"] = round(time.time() - ts, 1)
    return result


def cleanup_pages(job_dir: Path) -> None:
    """Drop the bulky intermediates once the deliverables are uploaded."""
    for d in ("pages", "review_pages"):
        shutil.rmtree(job_dir / d, ignore_errors=True)
    for d in job_dir.glob("out_*"):
        shutil.rmtree(d, ignore_errors=True)
