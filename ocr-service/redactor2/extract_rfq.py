"""
RFQ -> item records. Three passes, schedule-first.

  Pass 0  page_router.route_pdf      deterministic, no model calls
  Pass 1  build the item ROSTER      schedule pages first, spec pages second
  Pass 2  extract fields per item    parallel, per-item error boundary

Schedule-first is not an optimisation, it is required by the corpus: Hyatt's
spec page for PF-400 contains no quantity at all -- the 14 exists only in the
schedule on page 1. Hotel Renew and Dream Hotel behave the same way. The
schedule also yields a free expected-item-count assertion.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
from typing import Any

import httpx
import pikepdf

from page_router import (PageProfile, detect_schedule_pages, geometry_rhythm,
                         route_pdf)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("BLOOM_CLAUDE_MODEL", "claude-sonnet-4-6")
CONCURRENCY = int(os.environ.get("BLOOM_EXTRACT_CONCURRENCY", "4"))
ATTEMPTS = 3

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ROSTER_PROMPT = """You are building the item roster for a lighting RFQ.

Below are the readable pages. Some are SCHEDULE pages listing many fixtures at
once; some are SPEC pages describing one fixture in detail.

Identify every distinct lighting fixture and which pages describe it.

Item reference codes take unpredictable forms. All of these are real codes
from real RFQs: PA-214L-CUST-LT, CA01 - 900, KMDL-503.1-LT, MR-LT-500,
LF-1101, 11-LT-03, GR-02-LTG, PF-400. Find them by LABEL and position (often
top-right, or in a title block, or the leftmost column of a schedule), never
by guessing a pattern. Return each code EXACTLY as printed, including spaces
and punctuation.

If the document names fixtures but gives no codes at all (e.g. "STAR
CHANDELIER REPLACEMENT"), use the fixture name and set code_source to "name".

Respond with JSON only, no prose, no fences:
{"items": [{"code": "...", "code_source": "printed"|"name"|"inferred",
            "pages": [4,5], "schedule_quantity": 14|null,
            "confidence": "high"|"medium"|"low"}],
 "expected_item_count": 12|null,
 "expected_count_source": "schedule page 1"|null}

expected_item_count comes from a schedule or index if one exists. It verifies
nothing was missed, so give it only when a page actually lists the full set.
Otherwise null.
"""

FIELD_PROMPT = """Extract fields for ONE lighting fixture to populate a
factory quotation sheet. Return JSON only, no prose, no fences.

{
  "fixture_type": string|null,
  "spec_number": string|null,
  "description": string|null,
  "material": string|null,
  "finish": string|null,
  "component_finishes": [{"component": string, "material": string|null,
                          "finish": string|null}],
  "lamping": string|null,
  "dimensions_spec": string|null,
  "dimensions_drawing": string|null,
  "shade": string|null,
  "switch_type": string|null,
  "cord_color": string|null,
  "mounting": string|null,
  "quantity": integer|null,
  "quantity_basis": string|null,
  "notes": string|null,
  "variant_detected": boolean,
  "flags": [string],
  "confidence": "high"|"medium"|"low"
}

RULES.

1. MATERIAL vs FINISH.
   material = what it is made of: WOOD, LINEN, GLASS, BRASS, ACRYLIC, RESIN,
              STAINLESS STEEL, CAST BRONZE, MARBLE, OAK
   finish   = what is applied to the surface: MATTE BLACK, PLATED BRASS,
              ANTIQUED BRASS, POLISHED NICKEL, BLACK PATINA, HONED, MATTE
   "Cast bronze with black patina" -> material CAST BRONZE, finish BLACK
   PATINA. A single phrase often carries both; split it.

2. PER-COMPONENT SPECS. Many RFQs pair material and finish per component.
   Real examples: "MATERIAL 1: Metal / MATERIAL 1 FINISH: Matte Black Powder
   Coated / SHADE MATERIAL: Fabric / SHADE FINISH: Faux Linen in Oatmeal", or
   a single Finish block reading "Metal parts: Polished Nickel / Wood column:
   Oak, natural stain, matte / Stone base: honed white marble".
   When this happens fill component_finishes with one entry per component AND
   add flag "per_component_finish". Also fill material and finish with the
   PRIMARY component's values so the sheet has something usable. Never
   silently flatten several components into one pair.

3. QUANTITY. Integer or null. Put the literal source text in quantity_basis.
   Beware arithmetic. A real page reads: "893 Total / 49 per floors 2-19 X 18
   floors = 882 sconces + 11 on 20th Floor = 11 sconces / does not include
   attic stock". The answer is 893 -- the stated TOTAL, not a term of the sum.
   When a page shows arithmetic or several candidate numbers, take the stated
   total and add flag "quantity_from_arithmetic".
   When several labelled quantities exist ("Total Qty 6 / Area Qty 6 / Bulk
   Qty 0"), take the TOTAL and add flag "multiple_quantity_fields".
   "2 EA" -> 2. Never return a string.

4. spec_number is the client's own item code as printed. Absent on 30-40% of
   RFQs. If absent return null and flag "spec_number_absent". NEVER invent one.
   Some RFQs give a legend code instead of a material, e.g. "Material: SS1" or
   "SP2, ML1". These reference a finish schedule not present in the document.
   Return them verbatim and add flag "legend_code_not_resolved".

5. MERGED FIELDS. Label the parts inside the value, one per line. Omit absent
   parts; do not pad with N/A.
     lamping: "TYPE: LED 2700K\\nWATTAGE: 15W\\nQTY: 2\\nDIMMER: YES"
     shade:   "STYLE: DRUM\\nMATERIAL: OFF-WHITE LINEN\\nDIMS: 14\\" DIA x 9\\" H"

6. dimensions_spec is the dimension text in the specification.
   dimensions_drawing is what you read off the technical drawing. Keep them
   separate EVEN WHEN THEY CONFLICT -- the conflict is useful to the client.
   If they disagree add flag "dimension_conflict". "Refer to Furniture
   Drawing" is a legitimate value; pass it through rather than inventing a
   measurement.

7. VARIANTS. If one code covers several types or sizes (Type A and Type B,
   three sizes on one line), set variant_detected true, add flag
   "multi_variant", and capture all dimensions. Do not flatten.

8. Return SOURCE CASE. Do not uppercase; casing is applied at write time.

9. If a field is not on the page return null. Do not substitute "N/A" or "TBD"
   unless that is the literal specification text.

Set confidence "low" if the pages came from OCR, are hard to read, or you had
to infer more than one field. Low confidence gets surfaced to a human, which
is the intended outcome, not a failure.
"""

# ---------------------------------------------------------------------------
# Claude plumbing
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> Any:
    """Extract the first complete JSON object from a model response.

    json.loads on the whole string fails with "Extra data" whenever the model
    appends anything after the object -- a closing note, a second object, a
    stray sentence. That is a deterministic failure: the same prompt produces
    the same trailing text on every retry, so retrying never helps. Scan for
    the first balanced object instead, respecting string literals and escapes.
    """
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(),
                     flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start == -1:
        raise json.JSONDecodeError("no JSON object in response", cleaned, 0)

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start:index + 1])
    raise json.JSONDecodeError("unbalanced JSON object", cleaned, start)


async def _call(client: httpx.AsyncClient, content: Any,
                max_tokens: int = 4096) -> Any:
    payload = {"model": MODEL, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": content}]}
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
               "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    last: Exception | None = None
    for attempt in range(ATTEMPTS):
        try:
            response = await client.post(ANTHROPIC_URL, headers=headers,
                                         json=payload, timeout=180.0)
            if response.status_code in (429, 500, 502, 503, 529):
                raise httpx.HTTPError(f"retryable {response.status_code}")
            response.raise_for_status()
            blocks = response.json()["content"]
            return _parse_json("".join(b.get("text", "") for b in blocks
                                       if b.get("type") == "text"))
        except (httpx.HTTPError, json.JSONDecodeError, KeyError) as exc:
            last = exc
            await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"claude call failed after {ATTEMPTS} tries: {last}")


def subset_pdf(pdf_bytes: bytes, pages: list[int]) -> bytes:
    with pikepdf.open(io.BytesIO(pdf_bytes)) as src:
        out = pikepdf.Pdf.new()
        for number in pages:
            if 1 <= number <= len(src.pages):
                out.pages.append(src.pages[number - 1])
        buf = io.BytesIO()
        out.save(buf)
        return buf.getvalue()


def _pdf_block(pdf_bytes: bytes) -> dict:
    return {"type": "document",
            "source": {"type": "base64", "media_type": "application/pdf",
                       "data": base64.b64encode(pdf_bytes).decode()}}


# ---------------------------------------------------------------------------
# Pass 1: roster
# ---------------------------------------------------------------------------

async def build_roster(client: httpx.AsyncClient,
                       profiles: list[PageProfile]) -> dict:
    schedule_pages = detect_schedule_pages(profiles)
    usable = [p for p in profiles if p.lane != "SKIP"]
    ordered = ([p for p in usable if p.number in schedule_pages] +
               [p for p in usable if p.number not in schedule_pages])

    blocks = []
    for profile in ordered:
        label = "SCHEDULE" if profile.number in schedule_pages else profile.lane
        body = profile.text.strip() or "(no text layer)"
        blocks.append(f"--- PAGE {profile.number} [{label}] ---\n{body[:6000]}")

    result = await _call(client, ROSTER_PROMPT + "\n\n".join(blocks),
                         max_tokens=8192)
    result["schedule_pages"] = schedule_pages
    return result


def fallback_roster(profiles: list[PageProfile]) -> dict:
    """No readable text anywhere. Cut item boundaries from the page rhythm.

    Pierre & Co is 25 pages with zero text layer and a dead-regular
    spec/drawing/drawing triple repeating eight times. Codes get synthesised
    and flagged; "no code" must never mean "no item".
    """
    period = geometry_rhythm(profiles) or 1
    items = []
    for index in range(0, len(profiles), period):
        group = [p.number for p in profiles[index:index + period]]
        items.append({"code": f"UNCODED-{index // period + 1:02d}",
                      "code_source": "inferred", "pages": group,
                      "schedule_quantity": None, "confidence": "low"})
    return {"items": items, "expected_item_count": None,
            "expected_count_source": f"page rhythm of {period}",
            "schedule_pages": []}


# ---------------------------------------------------------------------------
# Pass 2: fields
# ---------------------------------------------------------------------------

async def extract_item(client: httpx.AsyncClient, pdf_bytes: bytes,
                       entry: dict, lanes: dict[int, str],
                       semaphore: asyncio.Semaphore) -> dict:
    pages = entry.get("pages") or []
    record: dict[str, Any] = {
        "anchor_code": entry.get("code"),
        "code_source": entry.get("code_source"),
        "page_numbers": pages,
        "lanes": sorted({lanes.get(p, "?") for p in pages}),
        "flags": [], "error": None,
    }
    async with semaphore:
        try:
            hint = ""
            if entry.get("schedule_quantity") is not None:
                hint = (f"\n\nThe document's schedule lists quantity "
                        f"{entry['schedule_quantity']} for this item. Prefer "
                        f"it unless the spec page states a different total.")
            content = [_pdf_block(subset_pdf(pdf_bytes, pages)),
                       {"type": "text", "text": FIELD_PROMPT + hint}]
            result = await _call(client, content, max_tokens=3072)
            record["flags"].extend(result.pop("flags", []) or [])
            record["confidence"] = result.pop("confidence", "unknown")
            if result.pop("variant_detected", False):
                record["flags"].append("multi_variant")
            record.update(result)
        except Exception as exc:  # one bad item must not kill the run
            record["error"] = str(exc)
            record["confidence"] = "low"
            record["flags"].append("extraction_failed")
        return record


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

MATERIAL_TOKENS = frozenset("""
wood linen glass brass acrylic resin steel stainless bronze fabric marble
aluminium aluminum ceramic plaster rattan leather oak walnut iron parchment
paper cotton silk
""".split())
FINISH_MARKERS = frozenset("""
plated painted powder powdercoat powdercoated matte satin polished brushed
antiqued patina anodized anodised lacquer varnish coated gloss burnished
oxidized honed stain darkened blackened frosted smoked nickel chrome textured
leaf gilded weathered aged natural white black brass bronze copper gold silver
opal clear amber
""".split())


def normalise(record: dict) -> dict:
    flags = list(record.get("flags") or [])

    quantity = record.get("quantity")
    if isinstance(quantity, str):
        match = re.search(r"\d+", quantity.replace(",", ""))
        quantity = int(match.group()) if match else None
        flags.append("quantity_parsed_from_text")
    if not isinstance(quantity, int) or quantity <= 0:
        quantity = None
        if "quantity_absent" not in flags:
            flags.append("quantity_absent")
    record["quantity"] = quantity

    # Backstop for the failure the client caught live: a finish built only
    # from material words means the model fell into the known trap.
    finish = (record.get("finish") or "").strip().lower()
    material = (record.get("material") or "").strip().lower()
    if finish and finish != material:
        words = set(re.findall(r"[a-z]+", finish))
        looks_wrong = (words and not (words & FINISH_MARKERS)
                       and (words & MATERIAL_TOKENS))
        # Only act when material is EMPTY. If material already holds a
        # different value the model split the phrase correctly and the finish
        # simply names a metal ("blackened brass"). Flagging those trains
        # people to ignore flags, which is worse than not flagging at all.
        if looks_wrong and not material:
            record["material"] = record["finish"]
            record["finish"] = None
            flags.append("finish_looked_like_material")

    if record.get("spec_number") in ("", "N/A", "NA", "n/a", "TBD"):
        record["spec_number"] = None
        flags.append("spec_number_absent")
    elif record.get("spec_number"):
        # The model sometimes emits this flag alongside a perfectly good spec
        # number. Trust the value over the flag.
        flags = [f for f in flags if f != "spec_number_absent"]

    if len(record.get("component_finishes") or []) > 1:
        flags.append("per_component_finish")

    spec = (record.get("dimensions_spec") or "").strip().lower()
    drawing = (record.get("dimensions_drawing") or "").strip().lower()
    if spec and drawing and spec != drawing:
        flags.append("dimension_conflict")

    if any(lane in ("OCR", "VISION", "DRAWING")
           for lane in record.get("lanes") or []):
        flags.append("source_not_text_layer")

    record["flags"] = sorted(set(flags))
    return record


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def extract_rfq(pdf_bytes: bytes, *, source_path: str) -> dict:
    profiles = route_pdf(source_path)
    lanes = {p.number: p.lane for p in profiles}
    readable = [p for p in profiles if p.lane != "SKIP" and p.tokens > 5]

    async with httpx.AsyncClient() as client:
        roster = (await build_roster(client, profiles) if readable
                  else fallback_roster(profiles))
        if not (roster.get("items") or []):
            roster = fallback_roster(profiles)

        semaphore = asyncio.Semaphore(CONCURRENCY)
        records = await asyncio.gather(*(
            extract_item(client, pdf_bytes, entry, lanes, semaphore)
            for entry in roster["items"]
        ))

    items = [normalise(r) for r in records]

    expected = roster.get("expected_item_count")
    mismatch = expected is not None and expected != len(items)

    flagged = [{"anchor_code": i["anchor_code"], "pages": i["page_numbers"],
                "confidence": i.get("confidence"), "flags": i["flags"]}
               for i in items
               if i["flags"] or i.get("confidence") == "low" or i["error"]]

    return {
        "page_count": len(profiles),
        "item_count": len(items),
        "items": items,
        "pass0": {
            "lanes": {lane: sum(1 for p in profiles if p.lane == lane)
                      for lane in ("TEXT", "OCR", "VISION", "DRAWING", "SKIP")},
            "schedule_pages": roster.get("schedule_pages", []),
            "recovered_pages": [p.number for p in profiles
                                if any("recovered" in n for n in p.notes)],
            "pages": [p.to_dict() for p in profiles],
        },
        "run_report": {
            "expected_item_count": expected,
            "expected_count_source": roster.get("expected_count_source"),
            "count_mismatch": mismatch,
            "quarantined": bool(mismatch or any(i["error"] for i in items)
                                or not items),
            "flagged_count": len(flagged),
            "flagged_items": flagged,
            "failed_items": [i["anchor_code"] for i in items if i["error"]],
        },
    }
