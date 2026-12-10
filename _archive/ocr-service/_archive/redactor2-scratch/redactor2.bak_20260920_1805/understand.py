"""
L2 UNDERSTAND -- what kind of pages are these, and who is named in them.

Two Claude calls' worth of work, done once per document. This is the layer that
replaces rule-based identity detection, and the reason it exists is the Swish
result: rules judge a phrase by its SHAPE -- capitalised, contains a company-ish
word, sits in a margin -- and in a lighting spec the specification vocabulary has
exactly that shape. "Electrical", "Lighting", "Bar", "Restaurant", "Certified",
"Temperature" and "Window Treatment" were all removed as company names. No word
list can separate those, because the words are genuinely ambiguous; only meaning
can.

The register is built ONCE for the whole document and applied everywhere. That is
what fixes the other half of Swish: "Vertie Estudio" survived in body text on
nine pages because the engine deliberately will not guess at a bare proper name
in the body. Asked once, with the whole document in view, it is obvious.

The variant list is not decoration. From the 26-file archive, identities appear
as: initials (AML, MDSI, RG, SPF, PLD, AKO, NORR), inside a URL only (Kenneth
Ussenko appears ONLY as kennethussenkodesign.com), split across a line break
("tsandassociat" / "ed.com"), letter-spaced (P A R T S A N D L A B O R),
misspelled by OCR (VERTE ESTUDO, REGENECY), punctuated oddly (Avro|KO), as
ordinary English words (Elastic, Twentieth, Absolute, Stone), and buried in codes
(DEZLV-24002B carries the firm's initials).
"""
from __future__ import annotations

import json

from .claude import Claude, ClaudeError

PAGE_TYPES = [
    "spec_sheet", "drawing", "schedule", "procurement_form",
    "manufacturer_cutsheet", "preamble_terms", "bloom_commercial",
    "cover", "non_lighting", "blank",
]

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
  design_firm         interior design / architecture / design studio
  procurement_agent   purchasing agent, procurement company
  manufacturer        a lighting or material brand named in the document
  vendor_rep          a sales rep or vendor company
  person              any individual's name
  client_hotel_owner  the hotel brand, property name, or owning entity
  bloom               Bloom Lighting Group itself (also removed)
  lighting_consultant lighting designer / consultant firm
  competitor_factory  another factory or fabricator named

For EACH identity give every form it could appear in on the page:
  - the full name and any short form or initials actually used in the text
    (e.g. Anderson/Miller -> "AML", Meyer Davis -> "MDSI", Rockwell Group -> "RG")
  - its website domain and any email addresses
  - obvious OCR corruptions of it that you can see in the text
  - job/project codes that embed its initials (e.g. "DEZLV-24002B" for Dezmotif)

Separately, list SPEC REFERENCES: text that names a brand but is also information
the factory needs. Kinds:
  finish_reference        e.g. "Chemetal 936", "Texas Bronze #PSB-5339", "Kravet"
  catalog_model_number    e.g. "CW1241", "RL 5086NB", "ABYSSE-05-L"
  technical_standard      e.g. "UL Listed", "ETL", "Lutron compatible"
  job_code_with_firm_initials  a job number containing a firm's initials

Do NOT list as identities: ordinary specification vocabulary (Electrical, \
Lighting, Bar, Restaurant, Certified, Color Temperature, Window Treatment, \
Hardware, Crafted), materials, finishes, room names, or form labels.

Reply with JSON only:
{"entities":[{"id":"E1","type":"design_firm","canonical":"Vertie Estudio",
  "variants":["VERTIE ESTUDIO","VERTE ESTUDO","vertie.mx","v.heredia@vertie.mx"],
  "note":"appears in body text and drawing title blocks"}],
 "spec_references":[{"text":"Chemetal 936","kind":"finish_reference"}]}
"""


def classify_pages(claude: Claude, page_texts: dict[int, str],
                   batch: int = 8) -> dict[int, dict]:
    """Page type for every page. A failed batch degrades to 'unknown'."""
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


def build_register(claude: Claude, page_texts: dict[int, str],
                   max_chars: int = 60000) -> dict:
    """One entity register for the whole document."""
    joined, total = [], 0
    for p in sorted(page_texts):
        t = (page_texts[p] or "")[:4000]
        if total + len(t) > max_chars:
            break
        joined.append(f"--- page {p} ---\n{t}")
        total += len(t)
    doc = "\n".join(joined)

    try:
        res = claude.ask_json(REGISTER_PROMPT + "\n\nDOCUMENT TEXT:\n" + doc,
                              max_tokens=4000)
    except ClaudeError as exc:
        return {"entities": [], "spec_references": [], "error": str(exc)}

    ents = []
    for e in res.get("entities", []):
        canonical = str(e.get("canonical", "")).strip()
        if not canonical:
            continue
        variants = {canonical}
        for v in e.get("variants", []) or []:
            v = str(v).strip()
            if v:
                variants.add(v)
        ents.append({
            "id": e.get("id") or f"E{len(ents) + 1}",
            "type": str(e.get("type", "unknown")),
            "canonical": canonical,
            "variants": sorted(variants, key=len, reverse=True),
            "note": str(e.get("note", ""))[:200],
        })

    refs = []
    for r in res.get("spec_references", []) or []:
        t = str(r.get("text", "")).strip()
        if t:
            refs.append({"text": t, "kind": str(r.get("kind", "unknown"))})

    return {"entities": ents, "spec_references": refs}


def register_summary(reg: dict) -> str:
    return json.dumps(
        [{"id": e["id"], "type": e["type"], "name": e["canonical"]}
         for e in reg.get("entities", [])], ensure_ascii=False)
