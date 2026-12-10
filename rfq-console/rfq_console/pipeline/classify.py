"""Stage 4 — classify every document.

Labels: spec_sheet, design_packet, procurement_form, fixture_schedule, support_doc,
ffe_package, photo, noise, unknown.

Images are labelled photo / noise deterministically from pixel dimensions, byte size
and whether the part is inline — never from the filename.
Documents go to Claude (text of the first 3 pages + small page renders) when a key is
configured, else (or on any API failure) to the deterministic heuristic below.
"""
from __future__ import annotations

import io
import json
import re
import time
from collections import Counter
from pathlib import Path, PurePosixPath

from .context import RunContext, elapsed_ms
from .llm import LLMError, ask_json

LABELS = ["spec_sheet", "design_packet", "procurement_form", "fixture_schedule", "support_doc",
          "ffe_package", "photo", "noise", "unknown"]
SPEC_LABELS = {"spec_sheet", "design_packet", "ffe_package"}

LABEL_TITLES = {
    "spec_sheet": "Spec sheet",
    "design_packet": "Design / options packet",
    "procurement_form": "Procurement RFQ form",
    "fixture_schedule": "Fixture schedule",
    "support_doc": "Support document",
    "ffe_package": "Mixed FF&E package",
    "photo": "Photo",
    "noise": "Noise / signature image",
    "unknown": "Unknown",
}

# ------------------------------------------------------------------ images
PHOTO_MIN_SIDE = 400
PHOTO_MIN_BYTES = 25_000
NOISE_MAX_SIDE = 200
NOISE_MAX_BYTES = 8_000


def classify_image(width: int | None, height: int | None, size: int, inline: bool) -> dict:
    """Real photo vs signature/logo/icon from pixels, bytes and inline-ness."""
    w, h = width or 0, height or 0
    long_side, short_side = max(w, h), min(w, h)
    aspect = (long_side / short_side) if short_side else 99
    ev = [f"{w}x{h} px", f"{size / 1024:,.0f} KB", "inline" if inline else "attached"]
    if not (w and h):
        return {"label": "unknown", "confidence": 0.3, "evidence": ev + ["image size unreadable"], "item_codes": []}
    if long_side < NOISE_MAX_SIDE or size < NOISE_MAX_BYTES:
        return {"label": "noise", "confidence": 0.95, "evidence": ev + ["tiny image (icon / signature)"], "item_codes": []}
    if aspect > 4.0 and short_side < 300:
        return {"label": "noise", "confidence": 0.85, "evidence": ev + ["banner-shaped (logo / signature)"], "item_codes": []}
    if inline and (long_side < 450 or size < PHOTO_MIN_BYTES):
        return {"label": "noise", "confidence": 0.85, "evidence": ev + ["small inline image (signature / logo)"], "item_codes": []}
    if long_side >= PHOTO_MIN_SIDE and size >= PHOTO_MIN_BYTES:
        conf = 0.9 if long_side >= 800 else 0.8
        return {"label": "photo", "confidence": conf, "evidence": ev + ["photo-sized image"], "item_codes": []}
    return {"label": "noise", "confidence": 0.6, "evidence": ev + ["small image, probably not a product photo"],
            "item_codes": []}


# ------------------------------------------------------------------ heuristics
PROC_TERMS = ["request for quotation", "request for quote", "request for proposal", "unit price", "extended price",
              "total price", "lead time", "terms and conditions", "terms & conditions", "signature", "authorized",
              "bidder", "vendor name", "supplier", "bid due", "due date", "purchase order", "quote valid",
              "payment terms", "f.o.b", "fob", "sales tax", "insurance", "warranty", "company name",
              "submitted by", "fax", "bid form", "price per", "delivery date"]
SCHEDULE_HEADERS = ["type", "description", "manufacturer", "catalog", "catalog #", "lamp", "lamps", "volts", "voltage",
                    "mounting", "watts", "wattage", "finish", "qty", "remarks", "location", "dimming", "cct", "lumens",
                    "mfr", "model", "notes", "input watts"]
SPEC_KEYS = (r"finish|dimensions?|material|mounting|lamp(?:ing)?|lamp type|light source|wattage|voltage|diameter|"
             r"height|width|depth|length|overall height|oah|canopy|shade|glass|notes?|item|item no\.?|item #|"
             r"description|location|manufacturer|model|quantity|qty|designer|project|cct|cri|driver|dimming|base|"
             r"body|diffuser|chain|stem|weight|lumens|color temperature")
SPEC_TERMS = ["finish", "dimension", "material", "mounting", "lamp", "wattage", "voltage", "diameter", "overall height",
              "canopy", "shade", "glass", "led", "kelvin", "cri", "dimmable", "driver", "specification", "spec sheet",
              "cut sheet", "to bid", "fixture", "luminaire", "pendant", "sconce", "chandelier", "floor lamp",
              "table lamp", "brass", "bronze", "nickel", "linen"]
DESIGN_TERMS = ["design intent", "option a", "option b", "option 1", "option 2", "option 3", "concept", "custom",
                "inspiration", "rendering", "elevation", "alternate", "design package", "design packet", "precedent",
                "scheme", "mood"]
SUPPORT_TERMS = ["count", "counts", "total", "totals", "chart", "size table", "sizes", "summary", "takeoff",
                 "take-off", "legend", "linear feet", "lineal feet", "run length", "vanity", "strip", "tally",
                 "sub-total", "subtotal", "index"]
FFE_TERMS = ["upholstery", "upholstered", "casegood", "casegoods", "fabric", "c.o.m", "com ", "carpet", "rug",
             "drapery", "drapes", "sheer", "blackout", "furniture", "sofa", "lounge chair", "side chair", "headboard",
             "nightstand", "dresser", "ottoman", "wallcovering", "ff&e", "ffe", "yardage", "cushion", "seat",
             "credenza", "millwork", "bedding", "throw pillow", "wallcover", "flooring", "floor tile", "wall tile",
             "laminate", "leather", "vinyl", "solid surface", "quartz", "paint finish", "window treatment"]
# Interior-design finish schedules key rows by dotted material codes: PT.1 paint, WC.2 wallcovering, FB.3 fabric...
# 18 Oct 2026 (Four Seasons Chicago): the old cap of 20 silently dropped
# fixtures on any schedule with more than 20 items, AND blinded
# missing_codes(), which is built from this same list -- so nothing was
# ever reported missing. Four Seasons had 18 and squeezed under by two.
CODE_LIMIT = 200

FINISH_CODE_RE = re.compile(r"\b([A-Z]{1,4})\.\d{1,3}\b")
LIGHTING_FINISH_PREFIXES = {"L", "LT", "LTG", "LF", "LP", "LX", "EL"}
LIGHTING_PREFIXES = {"LT", "LTG", "LF", "LP", "LX", "LS", "LI", "EL"}

CODE_RE = re.compile(r"\b([A-Z]{1,6}(?:-[A-Z]{1,4})?-\d{2,4}(?:-[A-Z0-9]{1,4})*|[A-Z]{1,4}\d{2,4}[A-Z]?)\b")
PREFIX_RE = re.compile(r"\b([A-Z]{2,3})-\d{2,4}\b")
BLANK_RE = re.compile(r"_{4,}")


LAMP_CODE_RE = re.compile(r"^(?:A|E|G|GU|MR|PAR|BR|R|T|B|C|CA|ST|S|G|IP|UL|ETL|CRI|CCT|DMX|RGB|RGBW)\d{1,3}[A-Z]?$")


def find_codes(text: str | None) -> list[str]:
    """Item-code-like tokens (GMDL-500-LT, P-101, DF123), minus lamp/base/rating codes (A19, E26, IP65)."""
    out = set()
    for c in CODE_RE.findall(text or ""):
        if "-" not in c and (len(c) < 5 or LAMP_CODE_RE.match(c)):
            continue
        out.add(c)
    return sorted(out)


def _terms_found(t: str, terms: list[str]) -> list[str]:
    return [term for term in terms if re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", t)]


def heuristic_classify(text: str, filename: str, pages: int | None = None) -> dict:
    t = (text or "").lower()
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    fname = PurePosixPath(filename).stem.lower()
    words = len(t.split())
    evidence: dict[str, list[str]] = {k: [] for k in LABELS}
    score = Counter()

    if words < 8:
        return {"label": "unknown", "confidence": 0.3,
                "evidence": ["almost no readable text (scanned or image-only document?)"],
                "item_codes": [], "scores": {}}

    # --- procurement form
    blanks = len(BLANK_RE.findall(text))
    proc_terms = _terms_found(t, PROC_TERMS)
    if blanks:
        score["procurement_form"] += min(blanks, 12) * 0.6
        evidence["procurement_form"].append(f"{blanks} blank fill-in fields (____)")
    if proc_terms:
        score["procurement_form"] += 1.2 * min(len(proc_terms), 8)
        evidence["procurement_form"].append("form vocabulary: " + ", ".join(proc_terms[:5]))
    if re.search(r"request for (quotation|quote|proposal)", t):
        score["procurement_form"] += 3
    if re.search(r"(signature|signed|sign)\s*[:_]", t):
        score["procurement_form"] += 2
        evidence["procurement_form"].append("signature line")
    if re.search(r"unit price|extended price|price each", t):
        score["procurement_form"] += 2
        evidence["procurement_form"].append("price columns")
    if re.search(r"\brfq\b|bid form|request for", fname):
        score["procurement_form"] += 1
        evidence["procurement_form"].append(f"filename hint {filename!r} (weak)")

    # --- fixture schedule
    header_lines = 0
    for ln in lines:
        low = ln.lower()
        hits = sum(1 for h in SCHEDULE_HEADERS if re.search(r"(?<![a-z])" + re.escape(h) + r"(?![a-z])", low))
        if hits >= 4 and len(ln) < 250:
            header_lines += 1
    type_rows = sum(1 for ln in lines if re.match(r"^[A-Z]{1,3}\d{1,3}[a-z]?\b", ln))
    if header_lines:
        score["fixture_schedule"] += 4 * min(header_lines, 2)
        evidence["fixture_schedule"].append("table header (TYPE / DESCRIPTION / MANUFACTURER / CATALOG / LAMP / VOLTS…)")
    if type_rows >= 4:
        per_row = 0.5 if header_lines else 0.25  # tag-keyed rows alone are weak (charts have them too)
        score["fixture_schedule"] += per_row * min(type_rows, 20)
        evidence["fixture_schedule"].append(f"{type_rows} rows keyed by fixture type tags")
    if re.search(r"(fixture|luminaire|lighting)\s+schedule", t):
        score["fixture_schedule"] += 4
        evidence["fixture_schedule"].append("titled as a fixture schedule")
    if "schedule" in fname:
        score["fixture_schedule"] += 1
        evidence["fixture_schedule"].append("filename hint (weak)")

    # --- spec sheet
    kv_lines = sum(1 for ln in lines if re.match(r"^\s*(?:" + SPEC_KEYS + r")\s*[:\-–]", ln, re.I))
    spec_terms = _terms_found(t, SPEC_TERMS)
    codes = find_codes(text)
    prefixes = set(PREFIX_RE.findall(text or ""))
    non_light = prefixes - LIGHTING_PREFIXES
    if kv_lines:
        score["spec_sheet"] += 1.0 * min(kv_lines, 10)
        evidence["spec_sheet"].append(f"{kv_lines} spec fields (Finish:, Dimensions:, Lamp:…)")
    if spec_terms:
        score["spec_sheet"] += 0.6 * min(len(spec_terms), 8)
        evidence["spec_sheet"].append("lighting spec vocabulary: " + ", ".join(spec_terms[:5]))
    if 1 <= len(codes) <= 3 and header_lines == 0:
        score["spec_sheet"] += 2
        evidence["spec_sheet"].append("focused on one item: " + ", ".join(codes[:3]))
    if re.search(r"shop drawing", t):
        score["spec_sheet"] += 3
        evidence["spec_sheet"].append("shop drawing")
    if re.search(r"to bid|cut sheet|spec(ification)? sheet", t):
        score["spec_sheet"] += 2
    if re.search(r"spec|to bid|cut ?sheet|shop", fname):
        score["spec_sheet"] += 1
        evidence["spec_sheet"].append(f"filename hint {filename!r} (weak)")

    # --- design packet
    design_terms = _terms_found(t, DESIGN_TERMS)
    options = len(re.findall(r"\boption\s+(?:[a-d]|\d)\b", t))
    if design_terms:
        score["design_packet"] += 1.5 * min(len(design_terms), 6)
        evidence["design_packet"].append("design vocabulary: " + ", ".join(design_terms[:5]))
    if options >= 2:
        score["design_packet"] += 3 + min(options, 6) * 0.8
        evidence["design_packet"].append(f"{options} options presented")
    if "design intent" in t:
        score["design_packet"] += 3

    # --- support doc
    support_terms = _terms_found(t, SUPPORT_TERMS)
    head = " ".join(lines[:3]).lower()
    digits = sum(ch.isdigit() for ch in t)
    letters = sum(ch.isalpha() for ch in t)
    if support_terms:
        score["support_doc"] += 1.2 * min(len(support_terms), 6)
        evidence["support_doc"].append("support vocabulary: " + ", ".join(support_terms[:5]))
    if re.search(r"\b(count|counts|totals?|chart|sizes|size table|summary|takeoff|tally)\b", head):
        score["support_doc"] += 4
        evidence["support_doc"].append("titled as a count / chart / size table")
    if letters and digits / letters > 0.35:
        score["support_doc"] += 2
        evidence["support_doc"].append("mostly numbers")

    # --- FF&E package
    ffe_terms = _terms_found(t, FFE_TERMS)
    if ffe_terms:
        score["ffe_package"] += 1.2 * min(len(ffe_terms), 8)
        evidence["ffe_package"].append("FF&E vocabulary: " + ", ".join(ffe_terms[:6]))
    if len(prefixes) >= 3 and len(non_light) >= 2:
        score["ffe_package"] += 7
        evidence["ffe_package"].append("mixed code prefixes: " + ", ".join(sorted(p + "-" for p in prefixes)))
        score["spec_sheet"] *= 0.5
    if "ff&e" in t:
        score["ffe_package"] += 3
    # Interior finish specification (a designer's material schedule): not a lighting document at all.
    finish_codes = FINISH_CODE_RE.findall(text or "")
    finish_prefixes = set(finish_codes) - LIGHTING_FINISH_PREFIXES
    titled_finish = re.search(r"\b(?:finish|material|materials|interior finish)\s+(?:specification|schedule)s?\b", t)
    if (titled_finish and len(finish_codes) >= 3) or (len(finish_prefixes) >= 3 and len(finish_codes) >= 6):
        score["ffe_package"] += 9
        evidence["ffe_package"].insert(0, "interior finish specification: " + ", ".join(sorted(finish_prefixes)[:8])
                                       + " codes" + (" (titled as a finish specification)" if titled_finish else ""))
        score["spec_sheet"] *= 0.4

    # A per-item spec sheet rarely presents several options; a packet does.
    if options >= 3:
        score["spec_sheet"] *= 0.6

    # Procurement forms always carry some spec vocabulary in their item table; blanks dominate.
    if blanks >= 6:
        score["spec_sheet"] *= 0.6
        score["fixture_schedule"] *= 0.7

    ranked = score.most_common()
    if not ranked or ranked[0][1] < 3:
        return {"label": "unknown", "confidence": 0.4, "evidence": ["no strong signal for any label"],
                "item_codes": codes[:CODE_LIMIT], "scores": dict(score)}
    top_label, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    conf = 0.5 + 0.5 * (top - second) / top
    if top < 6:
        conf *= 0.85
    conf = round(min(conf, 0.95), 2)
    return {"label": top_label, "confidence": conf, "evidence": evidence[top_label][:5] or ["keyword score"],
            "item_codes": codes[:CODE_LIMIT], "scores": {k: round(v, 1) for k, v in score.items()}}


# ------------------------------------------------------------------ Claude
SYSTEM_PROMPT = """You classify documents attached to emails sent to a lighting manufacturer's RFQ (request for quote) inbox.
Return ONLY a JSON object, no prose, exactly:
{"label": "<one label>", "confidence": <0..1>, "evidence": ["short quote or observation", ...], "item_codes": ["code", ...]}

Labels (choose exactly one):
- spec_sheet: a per-item lighting specification / cut sheet / shop drawing for ONE fixture (or a few variants): item code, description, dimensions, finish, lamping, often an image. Example titles: "GMDL-500-LT Floor Lamp - TO BID". Also a spec sheet: a scanned or photographed page, screenshot, catalog page or hand-marked sketch showing a light fixture with dimensions or notes (e.g. a chandelier photo next to a sketch with 66"/54"/30" tiers), even with no text layer and no item code.
- design_packet: a lighting design-intent or options packet: several pages presenting custom fixtures, each with images and design notes, often "Option A / Option B".
- procurement_form: a purchasing RFQ / bid form to be filled in by a vendor: blank fields or underscores, unit/extended price columns, terms & conditions, signature and date lines. It may list items but its purpose is collecting prices and it has NO per-item specification pages.
IMPORTANT: a procurement company's RFQ package ("Request for Quote" cover, tag index, "Supplier: Custom - To Bid", special instructions) whose pages include per-item specification pages (a tag/item code with product name, finish, dimensions, socket, shade, material, image) is spec_sheet (or design_packet), NOT procurement_form: the spec pages are what the manufacturer quotes.
- fixture_schedule: a tabular schedule of many fixture types with columns like TYPE, DESCRIPTION, MANUFACTURER, CATALOG, LAMP, VOLTS, MOUNTING — one row per type, no per-item detail pages.
- support_doc: supporting tables such as fixture count totals, strip-light charts, mirror/vanity size tables, legends, indexes.
- ffe_package: an FF&E package where lighting is mixed with furniture, upholstery, casegoods, carpet, drapery etc. — usually several code prefixes like LT-, FF-, UP-, CG-, CP-, DR-. Also an interior-design FINISH SPECIFICATION or materials schedule (paint PT.1, wallcovering WC.2, fabric FB.3, flooring FL.1, tile TL.1, stone ST.1 codes): it is not a lighting document.
- photo: a real photograph of a fixture or space.
- noise: logos, signatures, banners, blank or irrelevant pages.
- unknown: none of the above fits or the content is unreadable.

Rules: judge by content, not filename. If a document clearly shows a light fixture but you are unsure whether it is a spec sheet or a design packet, choose spec_sheet with a lower confidence rather than unknown. confidence reflects how sure you are (below 0.7 means a human should check). evidence: 1-5 short quotes or observations from the document. item_codes: every fixture/item code you see (max 200)."""


# A document with per-item specification pages is never skipped as a form/schedule/support table: real case
# Intercontinental Times Square (27 Sep), a procurement company's "Request for Quote" package whose item pages
# carry tag, finish, socket, shade and dimensions. Real forms/schedules (Omaha, Brickell A-116A, Yellow Bell,
# Halifax) have no such pages.
# Schedules/support tables often carry spec-like rows (Corso "FIXTURE SCHEDULE - GARAGE"), so for them only tagged
# item pages count; for a procurement form one per-item spec page is enough.
SKIP_LABELS_WITH_SPEC_GUARD = {"procurement_form": 1, "fixture_schedule": None, "support_doc": None}
SPEC_LABEL_RE = re.compile(r"(?im)^\s*(finish(?:es)?|dimensions?|overall\s+dimensions|shade(?:\s+material|\s+shape)?|"
                           r"socket|lamp(?:ing|\s+type)?|bulb(?:\s+type)?|material|voltage|mounting|diffuser|canopy|"
                           r"height|width|diameter|lumens|cct|wattage)\b\s*[:\-]?")


def spec_page_guard(path: Path, label: str) -> str | None:
    """Why a skip label must not stand, or None."""
    from .reconcile import page_texts, tag_pages

    try:
        texts = page_texts(path)
    except Exception:  # noqa: BLE001 - no text layer: nothing to add
        return None
    tags = tag_pages(texts)
    spec_pages = sum(1 for t in texts if len({m.group(1).lower().split()[0] for m in SPEC_LABEL_RE.finditer(t)}) >= 3)
    if tags:
        return f"it has tagged item pages ({', '.join(list(tags)[:4])})"
    need = SKIP_LABELS_WITH_SPEC_GUARD[label]
    if need is not None and spec_pages >= need:
        return f"it has {spec_pages} per-item specification page(s) (finish/dimensions/socket/shade fields)"
    return None


def _render_pages(path: Path, max_pages: int, max_total: int) -> list[bytes]:
    import pypdfium2 as pdfium

    out: list[bytes] = []
    total = 0
    pdf = pdfium.PdfDocument(str(path))
    try:
        for i in range(min(len(pdf), max_pages)):
            page = pdf[i]
            try:
                w, h = page.get_size()
                scale = min(900 / max(w, h, 1), 1.5)
                pil = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                page.close()
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=55)
            data = buf.getvalue()
            if total + len(data) > max_total:
                break
            out.append(data)
            total += len(data)
    finally:
        pdf.close()
    return out


def llm_classify(ctx: RunContext, path: Path, name: str, text: str, kind: str, allow_renders: bool) -> dict:
    images: list[bytes] = []
    if kind == "pdf" and allow_renders:
        try:
            images = _render_pages(path, 3, ctx.settings.llm_max_image_bytes)
        except Exception:
            images = []
    prompt = (f"File name (weak evidence only): {name}\n"
              f"Text of the first pages ({len(text)} chars):\n-----\n{text[:12000]}\n-----\n"
              f"{len(images)} page render(s) attached." if text.strip() else
              f"File name (weak evidence only): {name}\nNo text layer; judge from the {len(images)} page render(s).")
    data = ask_json(ctx.settings, SYSTEM_PROMPT, prompt, images, max_tokens=600)
    label = str(data.get("label", "")).strip()
    if label not in LABELS:
        raise LLMError(f"model returned unknown label {label!r}")
    try:
        conf = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        raise LLMError("confidence is not a number")
    conf = max(0.0, min(1.0, conf))
    ev = [str(e)[:200] for e in (data.get("evidence") or [])][:5]
    codes = [str(c)[:40] for c in (data.get("item_codes") or [])][:CODE_LIMIT]
    return {"label": label, "confidence": round(conf, 2), "evidence": ev, "item_codes": codes}


# ------------------------------------------------------------------ stage
def run(ctx: RunContext) -> dict:
    s = ctx.settings
    db = ctx.db
    results: dict[str, dict] = {}
    for f in db.run_files(ctx.run_id):
        kind = f["kind"]
        if kind in ("email", "zip"):
            continue  # containers: their contents are classified individually
        t0 = time.monotonic()
        path = ctx.run_dir / f["rel_path"] if f["rel_path"] else None
        pf = json.loads(f["preflight"]) if f["preflight"] else {}
        method = "heuristic"
        note = None
        if kind == "image":
            res = classify_image(f["width"], f["height"], f["size"] or 0, bool(f["inline"]))
            method = "rules (pixels/bytes/inline)"
        elif kind == "pdf" and pf.get("error"):
            res = {"label": "unknown", "confidence": 0.0, "evidence": [pf["error"]], "item_codes": []}
            method = "preflight"
        elif kind in ("pdf", "docx", "text"):
            text = ctx.file_text(f["id"])
            res = None
            if s.llm_enabled:
                try:
                    allow_renders = not (ctx.safe_mode or f["safe_mode"] or f["held"])
                    res = llm_classify(ctx, path, f["name"], text, kind, allow_renders)
                    method = f"claude ({s.classifier_model})"
                except LLMError as exc:
                    note = f"Claude classification failed ({exc}); used the heuristic instead."
                    ctx.log(f"{f['name']}: {note}", stage="classify", file_id=f["id"], level="warn")
            if res is None:
                res = heuristic_classify(text, f["name"], f["pages"])
                method = "heuristic"
        else:
            ext = PurePosixPath(f["name"]).suffix or kind
            res = {"label": "unknown", "confidence": 0.5,
                   "evidence": [f"unsupported format ({ext}) — not analysed"], "item_codes": []}
            method = "rules (format)"
        if kind == "pdf" and path is not None and res["label"] in SKIP_LABELS_WITH_SPEC_GUARD:
            over = spec_page_guard(path, res["label"])
            if over:
                ctx.log(f"{f['name']}: labelled {res['label']} but {over}; treated as a spec sheet", stage="classify",
                        file_id=f["id"], level="warn")
                res = {**res, "label": "spec_sheet", "confidence": max(0.75, min(res["confidence"], 0.9)),
                       "evidence": [f"overridden: {over}"] + list(res.get("evidence") or [])[:4]}
                method += " + spec-page rule"
        needs_review = res["confidence"] < s.classify_confidence_threshold and res["label"] not in ("noise",)
        if kind == "other":
            needs_review = False  # listed, not a candidate document
        db.update("files", f["id"], label=res["label"], confidence=res["confidence"], method=method,
                  evidence=json.dumps(res.get("evidence", [])), item_codes=json.dumps(res.get("item_codes", [])),
                  needs_review=1 if needs_review else 0,
                  **({"note": note} if note else {}))
        ctx.log(f"{f['name']}: {res['label']} ({res['confidence']:.2f}, {method})"
                + (" — needs review" if needs_review else ""), stage="classify", file_id=f["id"],
                duration_ms=elapsed_ms(t0), level="warn" if needs_review else "info")
        results[str(f["id"])] = {**res, "method": method, "needs_review": needs_review}
    counts = Counter(r["label"] for r in results.values())
    return {"files": results, "counts": dict(counts)}


def summary_line(out: dict) -> str:
    counts = out.get("counts", {})
    return ", ".join(f"{n} {LABEL_TITLES.get(k, k).lower()}" for k, n in sorted(counts.items(), key=lambda x: -x[1])) \
        or "no documents"


def effective_label(f) -> str | None:
    return f["label_override"] or f["label"]
