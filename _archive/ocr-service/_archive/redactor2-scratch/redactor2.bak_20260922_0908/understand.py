"""
L2 UNDERSTAND -- what kind of pages these are, who is named in them, and which
words on each page belong to whom.

Rules judge a phrase by its SHAPE -- capitalised, contains a company-ish word,
sits in a margin -- and in a lighting spec the specification vocabulary has
exactly that shape. "Electrical", "Lighting", "Bar", "Restaurant", "Certified",
"Temperature" and "Window Treatment" were all removed as company names by v1.
Meanwhile "Vertie Estudio" survived in body text on nine pages, because the
engine deliberately will not guess at a bare proper name in the body. No word
list separates those populations. Only meaning can.

Two things changed here from the previous build, and both come from reading the
Sunset Station output:

1. THE REGISTER NO LONGER TRUNCATES SILENTLY.
   build_register took the first 60,000 characters and stopped. Past that the
   document simply did not exist -- no flag, no note. On a long package the
   later pages never contributed a single entity, and anything named only there
   was invisible to detection AND to the leak scan simultaneously, because the
   leak scan searches the same register. Now it chunks and merges, and the
   number of chunks is recorded.

2. THE PAGE PASS RETURNS WORD INDICES, NOT COORDINATES.
   This is the single highest-leverage decision in the redesign. The model is
   shown the page image AND the OCR word list with stable indices, and answers
   in indices. Boxes then come from Tesseract's own geometry, which is exact.
   The model never estimates a rectangle, so box drift, area caps, ink snapping
   and "the box ate a drawing" stop being categories of failure rather than
   being tuned down. An index that does not exist is rejected trivially, so a
   hallucination fails closed instead of painting over a specification.

   It also asks for REGIONS WITH ROLES and for KEEP spans. A vendor block is
   then removed as a block -- name, address, contact, email together -- rather
   than depending on whether some individual regex happened to fire. That is
   the direct fix for BOII Lighting being painted on one page and readable on
   the next four, in a document where every spec page has identical layout.

The variant list is not decoration. From the 26-file archive, identities appear
as initials (AML, MDSI, RG, SPF, PLD, AKO, NORR), inside a URL only (Kenneth
Ussenko appears ONLY as kennethussenkodesign.com), split across a line break
("tsandassociat" / "ed.com"), letter-spaced (P A R T S A N D L A B O R),
misspelled by OCR (VERTE ESTUDO, REGENECY), punctuated oddly (Avro|KO), as
ordinary English words (Elastic, Twentieth, Absolute, Stone), and buried in
codes (DEZLV-24002B carries the firm's initials).
"""
from __future__ import annotations

import io
import json

from PIL import Image

from .claude import Claude, ClaudeError

PAGE_TYPES = [
    "spec_sheet", "drawing", "schedule", "procurement_form",
    "manufacturer_cutsheet", "preamble_terms", "bloom_commercial",
    "cover", "non_lighting", "blank",
]

IDENTITY_TYPES = [
    "design_firm", "procurement_agent", "manufacturer", "vendor_rep",
    "person", "client_hotel_owner", "bloom", "lighting_consultant",
    "competitor_factory",
]

REGION_ROLES = [
    "title_block", "letterhead", "footer", "vendor_block", "contact_block",
    "logo", "spec_table", "item_code_cell", "dimension_callout", "notes",
    "drawing_area", "other",
]

# Roles whose contents are identity by construction. A factory's data does not
# live in a letterhead or a title block; identities are printed there.
IDENTITY_ROLES = {"title_block", "letterhead", "footer", "vendor_block",
                  "contact_block", "logo"}

# Roles the factory quotes from. Nothing may paint inside these -- not
# adjudication, not a correction round, not a policy setting.
KEEP_ROLES = {"item_code_cell", "dimension_callout"}


CLASSIFY_PROMPT = """You are sorting pages of a hospitality lighting RFQ package \
before it is sent to an overseas factory for pricing.

Classify EACH page into exactly one type:

- spec_sheet: one fixture's specification (item code, dimensions, finish, lamping)
- drawing: a technical/shop drawing or elevation, usually with a title block
- schedule: a table of many fixtures (item code, description, qty per row)
- procurement_form: an RFQ/bid form with vendor and project blocks, line items, prices
- manufacturer_cutsheet: a catalogue page produced by a lighting manufacturer
- preamble_terms: general conditions, FF&E guidelines, boilerplate instructions
- bloom_commercial: a quote, bid proposal, price list, warranty or terms page
  produced by Bloom Lighting Group itself (the supplier). Look for Bloom's own
  letterhead, unit prices, tariff/freight lines, payment terms.
- cover: a title or divider page
- non_lighting: fabric, carpet, furniture, paint, glass, stone -- not a light fixture
- blank: essentially empty

Pages are given as PAGE n followed by the OCR text of that page.

Reply with JSON only:
{"pages":[{"page":1,"type":"spec_sheet","confidence":0.9}]}
"""

REGISTER_PROMPT = """You are preparing a hospitality lighting RFQ to be sent to an \
overseas factory. Bloom Lighting Group is a middleman. If the factory can identify \
the designer, the hotel or the client, it can approach them directly and cut Bloom \
out. So every party's identity must be removed -- but the SPECIFICATION must \
survive intact, because the factory has to quote from it. Removing spec data is as \
serious a failure as leaking a name.

From the document text below, list every IDENTITY that appears.

Types:
  design_firm          interior design / architecture / design studio
  procurement_agent    purchasing agent, procurement company
  manufacturer         a lighting or material brand named in the document,
                       INCLUDING one printed as "Specified Vendor" or in a
                       MANUFACTURER column. A named supplier is an identity.
  vendor_rep           a sales rep or vendor company
  person               any individual's name
  client_hotel_owner   the hotel brand, property name, or owning entity
  bloom                Bloom Lighting Group itself (also removed)
  lighting_consultant  lighting designer / consultant firm
  competitor_factory   another factory or fabricator named

For EACH identity give every form it could appear in on the page:
  - the full name and any short form or initials actually used in the text
    (e.g. Anderson/Miller -> "AML", Meyer Davis -> "MDSI", Rockwell Group -> "RG")
  - its website domain and any email addresses
  - obvious OCR corruptions of it that you can see in the text
  - job/project codes that embed its initials (e.g. "DEZLV-24002B" for Dezmotif)

Separately, list SPEC REFERENCES: text that names a brand but is also information
the factory needs. Kinds:
  finish_reference              e.g. "Chemetal 936", "Texas Bronze #PSB-5339", "Kravet"
  catalog_model_number          e.g. "CW1241", "RL 5086NB", "ABYSSE-05-L"
  technical_standard            e.g. "UL Listed", "ETL", "Lutron compatible"
  material_reference            a MATERIAL or COMPONENT supplier named as what
                                to use or match: wire mesh, glass, fabric, trim,
                                leather, finish, lamps/bulbs. e.g. "Banker Wire
                                SJD-21", "Nathan Allan Glass Studios Veer
                                Organic", "Kravet LZ-30335.06.0", "Samuel & Sons
                                French Grosgrain", "EmeryAllen A19 DTW". Give the
                                supplier's web domain(s) in "domains". These
                                STAY in the document: the factory must source or
                                match them.
  job_code_with_firm_initials   a PROJECT or JOB number containing a firm's
                                initials, printed once per sheet in a title
                                block or header, e.g. "JOB #: DEZLV-24002B",
                                "SANMD", "SLKY722-0201"

CRITICAL -- do NOT confuse the two. A FIXTURE code identifies one light
fitting: it appears in an ITEM column, once per fixture, with a different value
for each fixture in the package (CB-504, CB-506, EN-501, RE-502, LF-3900,
MR-LT-503.1). It is the single most important thing on the page for the factory
and must NEVER be listed as a job code. A JOB code is the same for every
fixture in the document. If a code varies from fixture to fixture it is a
fixture code: classify it catalog_model_number, or leave it out entirely.

The company SUPPLYING or MAKING THE LIGHT FIXTURE being quoted (a "Specified
Vendor", a lighting rep, "BDL Lighting", "BOII Lighting") is an identity: put it
under entities. A supplier of a MATERIAL or COMPONENT that goes into the fixture
is a material_reference, not an entity. People are always entities, including a
material supplier's sales contact.

Do NOT list as identities: ordinary specification vocabulary (Electrical, \
Lighting, Bar, Restaurant, Certified, Color Temperature, Window Treatment, \
Hardware, Crafted), materials, finishes, room names, or form labels.

Reply with JSON only:
{"entities":[{"id":"E1","type":"design_firm","canonical":"Vertie Estudio",
  "variants":["VERTIE ESTUDIO","VERTE ESTUDO","vertie.mx","v.heredia@vertie.mx"],
  "note":"appears in body text and drawing title blocks"}],
 "spec_references":[{"text":"Chemetal 936","kind":"finish_reference"},
   {"text":"Banker Wire SJD-21","kind":"material_reference","domains":["bankerwire.com"]}]}
"""

PAGE_PROMPT = """This is one page of a hospitality lighting RFQ that will be sent \
to an overseas factory for pricing. You are shown the page image AND the OCR word \
list for that page. Each word has an index.

ANSWER ONLY IN WORD INDICES. Never invent an index. Never give coordinates for \
anything that has words -- the indices are converted to exact boxes, and a \
coordinate guess would cover specification text.

Report four things.

1. REGIONS -- the page's structure, as roles with the word indices inside them:
   title_block, letterhead, footer, vendor_block, contact_block, logo,
   spec_table, item_code_cell, dimension_callout, notes, drawing_area, other.
   Be complete about title_block, letterhead, footer, vendor_block and
   contact_block: everything printed there is an identity by construction.
   Be complete about item_code_cell and dimension_callout: nothing inside those
   may ever be removed.

2. IDENTITY SPANS -- words that name or identify a party: a design firm, a
   procurement agent, a manufacturer or specified vendor, a sales rep, a person,
   a hotel/client/owner, a lighting consultant, another factory, or Bloom
   Lighting Group itself. Include contact details: phone, email, website,
   postal address. Give the type.

   NOT an identity: a supplier of a MATERIAL or COMPONENT named as what to use
   or match (a wire mesh, glass, fabric, trim or lamp brand and its model, and
   its product URL). The factory needs those. Leave them out.

   A "Specified Vendor" or "MANUFACTURER" block IS an identity. Include the
   company name, its street address, its city/state/postcode, the contact
   person and the email, as one span covering all of them if they are adjacent.

   The LABEL stays and the VALUE goes: for "CONTACT: Angel Ochoa", report the
   indices of "Angel" and "Ochoa", not of "CONTACT:".

3. KEEP SPANS -- words that must survive because the factory quotes from them:
   item and model codes, dimensions, finishes, materials, lamping, wattage,
   voltage, colour temperature, quantities, certifications (UL/ETL), mounting,
   room and area names, column headings, form labels, issue dates, and ordinary
   words such as Electrical, Lighting, Certified, Crafted, Temperature,
   Hardware, Bar, Restaurant, Edges, Subtotal used in their ordinary sense.
   Always include the fixture's own item code.

4. ARTWORK LOGOS -- a company logo, wordmark or brand emblem drawn as artwork
   with NO text of its own (a coloured slash, a monogram, a graphic mark). Only
   for these, give a box as fractions of page width and height, origin top-left.
   If a wordmark has text beneath it (a strapline such as "STUDIOS" under a
   logo), put those word indices in an identity span as well -- half a wordmark
   removed is not a redaction.

Reply with JSON only:
{"page_type":"spec_sheet",
 "regions":[{"role":"vendor_block","words":[12,13,14,15]}],
 "identities":[{"words":[12,13],"type":"manufacturer","name":"BOII Lighting"}],
 "keeps":[{"words":[4],"why":"item code"}],
 "artwork_logos":[{"x0":0.30,"y0":0.02,"x1":0.58,"y1":0.07,"what":"wordmark"}]}
"""


# ------------------------------------------------------------ page classify

def classify_pages(claude: Claude, page_texts: dict[int, str],
                   batch: int = 8) -> dict[int, dict]:
    """Page type for every page. A failed batch degrades to unverified."""
    out: dict[int, dict] = {}
    pages = sorted(page_texts)
    for i in range(0, len(pages), batch):
        chunk = pages[i:i + batch]
        body = "\n\n".join(
            f"PAGE {p}\n{(page_texts[p] or '(no text found)')[:2500]}"
            for p in chunk)
        try:
            res = claude.ask_json(CLASSIFY_PROMPT + "\n\n" + body, max_tokens=900)
            for row in res.get("pages", []):
                p = int(row.get("page", 0))
                t = str(row.get("type", "")).strip()
                if p in page_texts and t in PAGE_TYPES:
                    out[p] = {"type": t,
                              "confidence": float(row.get("confidence", 0.5))}
        except ClaudeError:
            pass
    for p in pages:
        out.setdefault(p, {"type": "spec_sheet", "confidence": 0.0,
                           "unverified": True})
    return out


# ---------------------------------------------------------------- register

def build_register(claude: Claude, page_texts: dict[int, str],
                   seeds: list[str] | None = None,
                   chunk_chars: int = 45000) -> dict:
    """One entity register for the whole document, built from ALL of it.

    The previous build stopped at 60,000 characters with no flag, so on a long
    package the later pages contributed nothing. Since the leak scan searches
    the same register, an identity named only in the tail was invisible to
    detection and to verification at the same time -- the exact failure mode
    POLICY.md diagnosed in v1, one generation later. Chunk, merge, record how
    many chunks it took.
    """
    chunks: list[str] = []
    buf, total = [], 0
    for p in sorted(page_texts):
        t = (page_texts[p] or "")[:5000]
        if total + len(t) > chunk_chars and buf:
            chunks.append("\n".join(buf))
            buf, total = [], 0
        buf.append(f"--- page {p} ---\n{t}")
        total += len(t)
    if buf:
        chunks.append("\n".join(buf))

    seed_txt = ""
    if seeds:
        seed_txt = ("\n\nIDENTITY SEEDS found in the file's metadata and link "
                    "annotations. These are strong hints about who is involved; "
                    "use them to recognise names and initials in the text:\n"
                    + "\n".join(f"- {s}" for s in seeds[:40]))

    merged: dict[str, dict] = {}
    refs: dict[str, str] = {}
    material_domains: set[str] = set()
    errors: list[str] = []

    for i, doc in enumerate(chunks):
        try:
            res = claude.ask_json(
                REGISTER_PROMPT + seed_txt + "\n\nDOCUMENT TEXT:\n" + doc,
                max_tokens=4000)
        except ClaudeError as exc:
            errors.append(f"register chunk {i}: {exc}")
            continue
        for e in res.get("entities", []) or []:
            canonical = str(e.get("canonical", "")).strip()
            if not canonical:
                continue
            key = canonical.lower()
            variants = {canonical}
            for v in e.get("variants", []) or []:
                v = str(v).strip()
                if v:
                    variants.add(v)
            if key in merged:
                merged[key]["variants"] |= variants
            else:
                merged[key] = {
                    "type": str(e.get("type", "unknown")),
                    "canonical": canonical,
                    "variants": variants,
                    "note": str(e.get("note", ""))[:200],
                }
        for r in res.get("spec_references", []) or []:
            t = str(r.get("text", "")).strip()
            if t:
                refs[t.lower()] = str(r.get("kind", "unknown"))
                for dm in r.get("domains", []) or []:
                    dm = str(dm).strip().lower().replace("https://", "").replace("www.", "")
                    if dm:
                        material_domains.add(dm.split("/")[0])

    ents = []
    for i, (_, e) in enumerate(sorted(merged.items()), start=1):
        ents.append({
            "id": f"E{i}",
            "type": e["type"],
            "canonical": e["canonical"],
            "variants": sorted(e["variants"], key=len, reverse=True),
            "note": e["note"],
        })

    out = {
        "entities": ents,
        "spec_references": [{"text": t, "kind": k} for t, k in refs.items()],
        "material_domains": sorted(material_domains),
        "chunks": len(chunks),
        "seeds_used": len(seeds or []),
    }
    if errors:
        out["errors"] = errors
    if not ents and errors:
        out["error"] = errors[0]
    return out


def register_summary(reg: dict) -> str:
    return json.dumps(
        [{"id": e["id"], "type": e["type"], "name": e["canonical"]}
         for e in reg.get("entities", [])], ensure_ascii=False)


# -------------------------------------------------------------- page vision

def _word_list(pr, limit: int = 700) -> str:
    """The indexed word list handed to the model alongside the page image.

    Coarse position is included so the model can tie a word to what it sees;
    the exact box is never sent and never asked for, because the whole point is
    that geometry comes from OCR, not from the model.
    """
    rows = []
    for w in pr.words[:limit]:
        cx = round((w.x0 + w.x1) / 2 / max(1, pr.width), 2)
        cy = round((w.y0 + w.y1) / 2 / max(1, pr.height), 2)
        rows.append({"i": w.idx, "t": w.text[:40], "x": cx, "y": cy})
    return json.dumps(rows, ensure_ascii=False)


def read_page_structure(claude: Claude, png_path, pr,
                        max_px: int = 1600) -> tuple[dict, str | None]:
    """One vision call per page: regions, identity spans, keep spans, logos.

    Replaces the separate per-page logo sweep -- the same call now answers the
    logo question -- so the call count does not rise despite the richer output.
    """
    empty = {"page_type": "", "regions": [], "identities": [], "keeps": [],
             "artwork_logos": []}
    try:
        with Image.open(png_path) as img:
            small = img.convert("RGB")
            small.thumbnail((max_px, max_px))
            buf = io.BytesIO()
            small.save(buf, format="PNG", optimize=True)
            png = buf.getvalue()
    except Exception as exc:
        return empty, f"page {pr.page}: cannot open ({type(exc).__name__})"

    prompt = (PAGE_PROMPT + "\n\nWORDS ON THIS PAGE:\n" + _word_list(pr))
    try:
        res = claude.ask_json(prompt, images=[png], max_tokens=3000)
    except ClaudeError as exc:
        return empty, f"page {pr.page}: structure call failed: {exc}"

    valid = {w.idx for w in pr.words}

    def idxs(raw) -> list[int]:
        out = []
        for v in raw or []:
            try:
                i = int(v)
            except Exception:
                continue
            if i in valid:
                out.append(i)
        return sorted(set(out))

    regions = []
    for r in res.get("regions", []) or []:
        role = str(r.get("role", "other")).strip()
        if role not in REGION_ROLES:
            role = "other"
        ws = idxs(r.get("words"))
        if ws:
            regions.append({"role": role, "words": ws})

    identities = []
    for it in res.get("identities", []) or []:
        ws = idxs(it.get("words"))
        if not ws:
            continue
        t = str(it.get("type", "unknown")).strip()
        identities.append({"words": ws,
                           "type": t if t in IDENTITY_TYPES else "unknown",
                           "name": str(it.get("name", ""))[:100]})

    keeps = []
    for k in res.get("keeps", []) or []:
        ws = idxs(k.get("words"))
        if ws:
            keeps.append({"words": ws, "why": str(k.get("why", ""))[:80]})

    logos = []
    for b in res.get("artwork_logos", []) or []:
        try:
            x0, x1 = sorted((float(b["x0"]), float(b["x1"])))
            y0, y1 = sorted((float(b["y0"]), float(b["y1"])))
        except Exception:
            continue
        if (x1 - x0) * (y1 - y0) <= 0:
            continue
        logos.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                      "what": str(b.get("what", ""))[:60]})

    ptype = str(res.get("page_type", "")).strip()
    return {"page_type": ptype if ptype in PAGE_TYPES else "",
            "regions": regions, "identities": identities,
            "keeps": keeps, "artwork_logos": logos}, None


INSPECT_PROMPT = """This is a crop from a page of a lighting RFQ that will be sent \
to an overseas factory. Nothing in this crop was readable as text, so it may be \
artwork, a logo, handwriting, a stamp, or signage inside a photograph.

Does it identify a company, brand, design firm, person, hotel or contact detail?

Ignore the light fixture itself, product photographs, technical drawings, \
dimension callouts and decorative texture.

Reply with JSON only:
{"identifying":true,"what":"design firm wordmark","confidence":0.9}
"""


def inspect_unread(claude: Claude, png_path, region: dict,
                   page: int) -> tuple[dict | None, str | None]:
    """Look at ink that no OCR pass could read.

    This is the only route to a flattened logo, a handwritten note or signage
    inside a product render. Without it those are invisible to detection and to
    the leak scan at the same time, which is precisely how a page reports PASS
    with a logo still on it.
    """
    try:
        with Image.open(png_path) as img:
            box = region["box"]
            crop = img.convert("RGB").crop(box)
            if min(crop.size) < 24:
                return None, None
            crop.thumbnail((900, 900))
            buf = io.BytesIO()
            crop.save(buf, format="PNG", optimize=True)
            png = buf.getvalue()
    except Exception as exc:
        return None, f"page {page}: unread crop failed ({type(exc).__name__})"
    try:
        res = claude.ask_json(INSPECT_PROMPT, images=[png], max_tokens=200)
    except ClaudeError as exc:
        return None, f"page {page}: unread inspect failed: {exc}"
    if not bool(res.get("identifying")):
        return None, None
    return {"box": region["box"], "what": str(res.get("what", ""))[:80],
            "confidence": float(res.get("confidence", 0.5))}, None
