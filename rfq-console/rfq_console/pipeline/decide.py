"""Stage 6 — decide: process or skip, with a reason code and a human sentence."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

from ..failures import StageFailure
from .classify import LABEL_TITLES, SPEC_LABELS
from .context import RunContext
from .items import combine, item_from_document, items_from_body
from .project_name import derive_project_name, safe_folder_name

PLURALS = {
    "spec_sheet": ("spec sheet", "spec sheets"),
    "design_packet": ("design packet", "design packets"),
    "procurement_form": ("procurement RFQ form", "procurement RFQ forms"),
    "fixture_schedule": ("fixture schedule", "fixture schedules"),
    "support_doc": ("support document", "support documents"),
    "ffe_package": ("mixed FF&E package", "mixed FF&E packages"),
    "photo": ("photo", "photos"),
    "noise": ("signature/logo image", "signature/logo images"),
    "unknown": ("unidentified file", "unidentified files"),
}


def count_phrase(label: str, n: int) -> str:
    one, many = PLURALS.get(label, (label, label + "s"))
    return f"{n} {one if n == 1 else many}"


def _names(files, limit=3) -> str:
    names = [f["name"] for f in files]
    s = ", ".join(names[:limit])
    return s + (f" +{len(names) - limit} more" if len(names) > limit else "")


def _join(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def eff(f) -> str | None:
    return f["label_override"] or f["label"]


def run(ctx: RunContext) -> dict:
    db = ctx.db
    body = ctx.load_output("analyze_body") or {}
    files = db.run_files(ctx.run_id)
    docs = [f for f in files if f["kind"] not in ("email", "zip")]
    unreadable = [f for f in docs if f["kind"] == "pdf" and f["held"] and (f["action"] or "").startswith("unreadable")]
    unreadable_ids = {f["id"] for f in unreadable}
    held = [f for f in docs if f["held"] and f["id"] not in unreadable_ids]
    specs = [f for f in docs if eff(f) in SPEC_LABELS and not f["held"]]
    held_specs = [f for f in held if eff(f) in SPEC_LABELS]
    photos = [f for f in docs if eff(f) == "photo"]
    by_label = Counter(eff(f) for f in docs if eff(f))
    review = [f for f in docs if f["needs_review"] and not f["label_override"] and not f["held"]]
    body_detail = bool(body.get("body_has_fixture_detail"))
    share_links = body.get("file_share_links", [])
    review_notes: list[str] = []
    item_notes: list[str] = []  # about the planned items; superseded by the combine stage in full mode

    # ---------- uncertain PDFs are processed, never held (decision 27 Sep: end to end, no review holds).
    # When nothing else in the email is processable, a PDF the classifier could not place (typically a
    # scanned page with no text layer) is treated as a spec document. If it is not one, extraction finds
    # no fixtures and the run fails with that concrete reason instead of stopping here.
    promoted = []
    if not specs and not body_detail:
        promoted = [f for f in docs if eff(f) == "unknown" and f["kind"] == "pdf" and not f["held"]]
        if promoted:
            specs = specs + promoted
            review_notes.append(f"Processed although the file type was uncertain: {_names(promoted)} "
                                "(treated as a spec document).")
    promoted_ids = {f["id"] for f in promoted}

    # ---------- procurement forms with item codes are real RFQs (decision 8 Oct).
    # A procurement form that the classifier found item_codes on (e.g. "1084/001") is a valid
    # cost-request RFQ — not a blank vendor template. Promote it to processable like a spec.
    promoted_forms = []
    if not specs and not body_detail:
        promoted_forms = [f for f in docs if eff(f) == "procurement_form" and not f["held"]
                          and json.loads(f["item_codes"] or "[]")]
        if promoted_forms:
            specs = specs + promoted_forms
            review_notes.append(f"Procurement form with item codes treated as RFQ: {_names(promoted_forms)}.")
    promoted_form_ids = {f["id"] for f in promoted_forms}

    # ---------- a document with item codes on it is spec content (decision 16 Oct, Syracuse).
    # Syracuse attached two "Lighting Index" PDFs. classify read them and wrote down 37 fixture
    # codes, then labelled them support_doc -- a fair call, an index is not a cut sheet. But the
    # line above selects by label only, so specs came out empty and the whole RFQ was skipped
    # with "forward the files as attachments" for files already attached. The codes sat unread.
    # Decide on the evidence, not the sticker. Across every run on disk support_doc carries codes
    # 8 times out of 8, while noise and photo never carry any, so this cannot promote junk.
    # One code is enough: a one-item RFQ is still an RFQ.
    # Same guard as the two blocks above -- only when nothing else is processable -- so this can
    # only turn a SKIP into a PROCESS, never change a run that already works.
    promoted_coded = []
    if not specs and not body_detail:
        skip_labels = SPEC_LABELS | {"noise", "photo", "procurement_form", "unknown"}
        promoted_coded = [f for f in docs if not f["held"] and eff(f) not in skip_labels
                          and json.loads(f["item_codes"] or "[]")]
        if promoted_coded:
            specs = specs + promoted_coded
            n_codes = sum(len(json.loads(f["item_codes"] or "[]")) for f in promoted_coded)
            kinds = _join(sorted({LABEL_TITLES.get(eff(f), eff(f) or "?") for f in promoted_coded}))
            specs_note = (f"Processed on the evidence, not the label: {_names(promoted_coded)} "
                          f"({kinds}) carries {n_codes} item code(s). No per-item cut sheets were "
                          "attached, so identity and quantities come from this roster only -- "
                          "check the factory sheet before it goes out.")
            review_notes.append(specs_note)
            ctx.log(specs_note, stage="decide", level="warn")
    promoted_coded_ids = {f["id"] for f in promoted_coded}

    # ---------- project name (subject first, document fallback)
    project = body.get("project") or derive_project_name(None)
    if project.get("source") != "subject":
        doc_texts = [(f["name"], ctx.file_text(f["id"])) for f in specs + held_specs]
        spec_ids = {f["id"] for f in specs}
        doc_texts += [(f["name"], ctx.file_text(f["id"])) for f in docs
                      if f["id"] not in spec_ids and f["kind"] in ("pdf", "docx")]
        project = derive_project_name((ctx.load_output("unpack") or {}).get("top", {}).get("subject"), doc_texts)
        if project["source"] == "placeholder":
            run_row = db.get_run(ctx.run_id)
            day = (run_row["received_at"] or "")[:10] if run_row else datetime.now(timezone.utc).date().isoformat()
            project["name"] = f"Unnamed RFQ {day} {ctx.run_id[-6:]}"
            review_notes.append("No project name in the subject or documents — placeholder name used.")
        elif project["source"] == "document":
            review_notes.append(f"Project name from document: {project['name']!r} (name from document).")
    project["folder"] = safe_folder_name(project["name"])

    db.update_run(ctx.run_id, project_name=project["name"], project_source=project["source"])

    actions: dict[int, str] = {}
    decision, code, reason = "skip", "", ""
    items: list[dict] = []
    unassigned: list[dict] = []
    process_files: list[int] = []

    if specs or body_detail:
        decision = "process"
        for f in specs:
            actions[f["id"]] = "process"
            process_files.append(f["id"])
        for f in docs:
            if f["id"] in actions or f["held"]:
                continue
            lab = eff(f)
            if lab == "photo":
                actions[f["id"]] = "keep (reference photo)"
            elif lab == "noise":
                actions[f["id"]] = "ignored (signature / logo)"
            elif lab:
                actions[f["id"]] = f"ignored ({LABEL_TITLES.get(lab, lab).lower()})"
        doc_items = [item_from_document(f["id"], f["name"], ctx.file_text(f["id"]),
                                        json.loads(f["item_codes"] or "[]")) for f in specs]
        body_items = items_from_body(body) if not specs else []
        items, unassigned = combine(doc_items + body_items, body)
        what = []
        spec_counts = Counter(eff(f) for f in specs)
        for lab in ("spec_sheet", "design_packet"):
            if spec_counts.get(lab):
                what.append(count_phrase(lab, spec_counts[lab]))
        if promoted:
            n = len(promoted)
            what.append(f"{n} document{'s' if n != 1 else ''} of uncertain type (processed as spec)")
        if promoted_forms:
            n = len(promoted_forms)
            what.append(count_phrase("procurement_form", n) + " with item codes")
        if specs and body_detail:
            code = "specs_and_body"
            head = f"{_join(what)} ({_names(specs)}) plus fixture details written in the email body"
        elif specs:
            code = "specs"
            head = f"{_join(what)} ({_names(specs)})"
        else:
            code = "body_only"
            fx = body.get("fixtures", [])
            head = f"fixture details written in the email body ({fx[0]['text'][:80]!r}{'…' if len(fx[0]['text']) > 80 else ''})"
            if photos:
                head += f" with {count_phrase('photo', len(photos))}"
        ignored = Counter(eff(f) for f in docs if f["id"] in actions and actions[f["id"]].startswith("ignored"))
        ign_txt = _join([count_phrase(k, v) for k, v in sorted(ignored.items(), key=lambda kv: (kv[0] == "noise", -kv[1]))])
        reason = f"Lighting RFQ: {head}." + (f" Ignored {ign_txt}." if ign_txt else "")
        if body.get("quantities"):
            srcs = sorted({q["source"] for q in body["quantities"]})
            reason += " Quantities from the " + " and ".join(
                "salesperson note" if s == "salesperson_note" else "client email" for s in srcs) + "."
        if unassigned:
            item_notes.append(f"{len(unassigned)} quantity statement(s) could not be matched to an item.")
        if review:
            review_notes.append(f"Uncertain classification: {_names(review)}.")
        if held:
            review_notes.append(f"Held for review (too heavy): {_names(held)}.")
        if unreadable:
            review_notes.append(f"Unreadable: {_names(unreadable)}.")
        conflicts = [i for i in items if i.get("body_overrode")]
        if conflicts:
            item_notes.append(f"Body quantity overrode the document for {len(conflicts)} item(s).")
        review_notes += item_notes
    else:
        # ---------- nothing processable: fail loudly where a human must look, else skip
        if held_specs:
            f = held_specs[0]
            pf = json.loads(f["preflight"] or "{}")
            raise StageFailure(
                "file_too_heavy",
                f"The spec document {f['name']!r} is too heavy to process safely: {'; '.join(pf.get('reasons', []))}.",
                tried=["Measured every page without rendering", "Held the file instead of processing it"],
                file_id=f["id"])
        if unreadable:
            f = unreadable[0]
            raise StageFailure(
                "unreadable_input",
                f"{_names(unreadable)}: {f['note'] or 'damaged or password-protected'} No other spec document or "
                "fixture detail in the body was found, so the unreadable file may be the spec.",
                tried=["Opened the PDF with two different readers (pdfium, pypdf)"],
                file_id=f["id"])
        doubtful = [f for f in review if eff(f) in ("unknown", "spec_sheet", "design_packet")]
        if doubtful:
            f = doubtful[0]
            raise StageFailure(
                "unsure_classification",
                f"Not sure what {_names(doubtful)} is (best guess: {LABEL_TITLES.get(eff(f), eff(f))}, "
                f"confidence {f['confidence'] or 0:.2f}). It could be a spec document, so the run was not skipped.",
                tried=[f"Classified with {f['method'] or 'heuristic'}"],
                file_id=f["id"])
        found = [count_phrase(k, v) for k, v in by_label.most_common() if k not in ("noise",)]
        found_txt = _join(found)
        noise_n = by_label.get("noise", 0)
        providers = sorted({l["provider"] for l in share_links})
        forms = [f for f in docs if eff(f) == "procurement_form"]
        if share_links:
            code = "form_and_link" if forms else "link_only"
            lead = (f"Only {found_txt} attached; the specs are behind a link"
                    if found_txt else "The specs are only behind a link")
            reason = (f"{lead} ({_join(providers)}: {share_links[0]['url'][:90]}). "
                      "Download the files and forward them as attachments to process this RFQ.")
        elif by_label.get("ffe_package"):
            code = "ffe_package"
            f = next(f for f in docs if eff(f) == "ffe_package")
            ev = json.loads(f["evidence"] or "[]")
            detail = next((e for e in ev if "prefix" in e), ev[0] if ev else "")
            reason = (f"Mixed FF&E package, not a lighting RFQ: lighting is mixed with furniture/upholstery/casegoods "
                      f"({detail}). Found {found_txt}.")
        elif by_label.get("fixture_schedule") or by_label.get("support_doc"):
            code = "schedules_only" if by_label.get("fixture_schedule") else "support_docs_only"
            reason = (f"Only {found_txt} — no per-item spec sheets or design packet, and no fixture details in the "
                      "email body.")
        elif by_label.get("procurement_form"):
            code = "procurement_form_only"
            reason = (f"Only {count_phrase('procurement_form', by_label['procurement_form'])} ({_names(forms)}) — "
                      "a blank vendor form with price fields, no lighting spec documents.")
        elif photos:
            code = "photos_only"
            reason = (f"Only {count_phrase('photo', len(photos))} attached and the email body has no fixture details "
                      "(dimensions, finish, quantity).")
        else:
            code = "nothing_rfq"
            reason = ("Nothing RFQ-related found: no lighting spec documents, no fixture details in the body and no "
                      "file-share links" + (f" (only {count_phrase('noise', noise_n)})" if noise_n else "") + ".")
        other_review = [f for f in review if f["id"] not in {d["id"] for d in doubtful}]
        if other_review:
            reason += f" ({len(other_review)} file(s) had low classification confidence.)"
        for f in docs:
            if f["held"]:
                continue
            lab = eff(f)
            actions[f["id"]] = "not processed (run skipped)" if lab != "noise" else "ignored (signature / logo)"

    for fid, action in actions.items():
        db.update("files", fid, action=action)
    needs_review = bool(review_notes) and decision == "process"
    db.update_run(ctx.run_id, project_name=project["name"], project_source=project["source"],
                  decision=decision, reason_code=code, reason=reason, item_count=len(items) if decision == "process" else 0)
    ctx.log(f"Decision: {decision.upper()} [{code}] {reason}", stage="decide")
    return {
        "decision": decision,
        "reason_code": code,
        "reason": reason,
        "project": project,
        "process_files": process_files,
        "items": items,
        "unassigned_quantities": unassigned,
        "model_room": body.get("model_room", {}),
        "needs_review": needs_review,
        "review_notes": review_notes,
        "item_notes": item_notes,
        "actions": {str(k): v for k, v in actions.items()},
    }


def summary_line(out: dict) -> str:
    return f"{out.get('decision', '?')} — {out.get('reason_code', '')}"
