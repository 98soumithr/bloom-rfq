"""Stage 5 — analyze_body.

Splits the salesperson's note (top, before the first quoted "From:" block) from the
client thread, then extracts links, fixture lines, quantity statements with their
source, model-room signals and the subject-derived project name.

The salesperson's *instructions* (freight, pricing, competitors, who to send the
quote to) are detected only so the console can show that they were ignored.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qs, unquote, urlparse

from .context import RunContext
from .llm import LLMError, ask_json
from .project_name import derive_project_name

SPLIT_RE = re.compile(
    r"^[ \t>]*(?:-{2,}\s*(?:Forwarded message|Original Message)\s*-{2,}.*|Begin forwarded message:.*|"
    r"From:\s+\S.*|On .{5,200}\bwrote:\s*|_{10,}\s*)$",
    re.I | re.M,
)
URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)

PROVIDERS = [
    (r"(^|\.)dropbox\.com$|(^|\.)db\.tt$|dropboxusercontent\.com$", "Dropbox"),
    (r"^drive\.google\.com$|^docs\.google\.com$", "Google Drive"),
    (r"sharepoint\.com$", "SharePoint"),
    (r"^onedrive\.live\.com$|^1drv\.ms$|onedrive\.com$", "OneDrive"),
    (r"(^|\.)wetransfer\.com$|^we\.tl$", "WeTransfer"),
    (r"(^|\.)sync\.com$", "sync.com"),
    (r"^acrobat\.adobe\.com$|^adobe\.ly$|documentcloud\.adobe\.com$|^express\.adobe\.com$|^shared-assets\.adobe\.com$", "Adobe"),
    (r"(^|\.)box\.com$|^app\.box\.com$", "Box"),
    (r"(^|\.)egnyte\.com$|(^|\.)hightail\.com$|(^|\.)smash\.gg$|(^|\.)fromsmash\.com$", "Other file share"),
]

FIXTURE_NOUNS = (r"chandeliers?|pendants?|sconces?|floor lamps?|table lamps?|desk lamps?|lamps?|fixtures?|downlights?|"
                 r"cove lights?|strip lights?|tape lights?|vanity lights?|flush ?mounts?|semi-flush|lanterns?|bath bars?|"
                 r"picture lights?|torchieres?|wall lights?|ceiling lights?|luminaires?|reading lights?|swing arms?|"
                 r"lights?")
NOUN_RE = re.compile(r"\b(?:" + FIXTURE_NOUNS + r")\b", re.I)
DIM_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:\"|”|''|'|’|in\b|inch(?:es)?\b|mm\b|cm\b|ft\b|feet\b)|\b(?:dia\.?|diameter|oah|o\.a\.h\.?)\b|"
    r"\b\d+(?:\.\d+)?\s*[x×]\s*\d+", re.I)
FINISH_RE = re.compile(r"\b(?:brass|bronze|nickel|chrome|black|white|gold|matte|satin|polished|brushed|antique|linen|"
                       r"glass|crystal|oak|walnut|alabaster|marble|patina|opal|frosted|silk|fabric)\b", re.I)
QTY_RE = re.compile(
    r"\(?\b(\d{1,6})\s*(?:qty|pcs|pieces|units|ea\b|each|nos\b)\)?|\b(?:qty|quantity|quantities)\s*(?:of|:|=|-|–)?\s*(\d{1,6})\b"
    r"|\((\d{1,6})\)\s*(?=[A-Za-z])", re.I)
CODE_PART = r"[A-Z]{1,6}-?\d{1,5}(?:-[A-Z0-9]{1,4})*|\d{2,6}"
PAIR_RE = re.compile(r"(?<![\w.:/])(" + CODE_PART + r")\s*(?::|=|–|—|\s-\s)\s*(\d{1,6})(?![\d:.])(?!\s*(?:am|pm)\b)", re.I)
CODE_QTY_RE = re.compile(r"(?<![\w.])(" + CODE_PART + r")\b[^\n\d]{0,20}?\b(?:qty|quantity)\s*[:=\-]?\s*(\d{1,6})\b", re.I)
SPEC_KEYS = (r"item|description|type|fixture|base|shade|body|height|width|depth|length|diameter|dia|"
             r"dimensions?|size|finish(?:es)?|material|lamp|lamping|bulb|switch|cord|qty|quantity|mounting|"
             r"canopy|glass|voltage|cct|notes?|stem|arm|chain|stone|fabric|trim|socket|wattage|lumens|cri|"
             r"color(?: temperature)?|colour|diffuser|frame|hardware|backplate|drop|oah|thickness|projection|"
             r"extension|weight|profile|elevation")
SPEC_KEY_RE = re.compile(r"^\s*(?:(?:total|overall|max(?:imum)?\.?|min(?:imum)?\.?|approx\.?)\s+)?(?:" + SPEC_KEYS +
                         r")(?:\s*/\s*\w+)?\s*[:\-–]\s*\S", re.I)
# A one- or two-word section header inside a spec block ("Overall", "Base", "Shade details").
SPEC_HEADER_RE = re.compile(r"^\s*(?:overall|general|(?:" + SPEC_KEYS + r"))(?:\s+(?:details?|info|specs?))?\s*:?\s*$", re.I)
# "Desk lamp: 607", "Sconce - 775", "556 table lamp", "1214 sconces" (fixture name and a bare count).
NOUN_QTY_RE = re.compile(r"^\s*((?:[A-Za-z][\w./-]*\s+){0,3}?(?:" + FIXTURE_NOUNS + r"))\s*[:=\-–]\s*(\d{1,6})\s*(?:pcs|pieces|units|ea)?\s*\.?$"
                         r"|^\s*(\d{1,6})\s+((?:[A-Za-z][\w./-]*\s+){0,3}?(?:" + FIXTURE_NOUNS + r"))\b", re.I)
# "- Bull Silhouettes: 36" in a list introduced by "the quantities are listed below": a count for a named item
# even when the name is not a lighting noun. Only inside such a quantity context, never for spec keys.
NAMED_QTY_RE = re.compile(r"^\s*((?:[A-Za-z][\w'./&-]*\s+){0,4}[A-Za-z][\w'./&-]*)\s*[:=]\s*(\d{1,6})\s*"
                          r"(?:pcs|pieces|units|ea)?\s*\.?$")
QTY_CONTEXT_RE = re.compile(r"\bquantit|\bqty\b|\bcounts?\b|how many", re.I)
NAMED_QTY_EXCLUDE = re.compile(r"^(?:" + SPEC_KEYS + r"|phone|fax|tel|cell|mobile|suite|unit|floor|level|page|room|"
                               r"ext|po|job|project|ref|order|invoice|zip|o|m|c|t|p|f)\b", re.I)
BULLET_RE = re.compile(r"^(?:[-*•·▪◦‣–—]\s+|\(?\d{1,2}[.)]\s+|[a-z][.)]\s+)")
MODEL_ROOM_RE = re.compile(r"\bmodel\s*(?:room|unit|suite)s?\b|\bmock[\s-]?up\s*rooms?\b", re.I)
INSTRUCTION_RE = re.compile(
    r"\b(?:freight|shipping|ship to|margin|markup|mark-up|discount|competitor|competition|compet\w*|commission|"
    r"target price|budget|price (?:it )?(?:aggressive|sharp|tight)\w*|aggressive\w*|send (?:the )?(?:quote|pricing) to|"
    r"quote (?:it )?to|cc\b|copy \w+ on|lead ?time|net \d+|fob)\b", re.I)
SIGNATURE_START = re.compile(r"^\s*(?:--\s*$|thanks[,!.]?\s*$|thank you[,!.]?\s*$|best(?: regards)?[,!.]?\s*$|"
                             r"regards[,!.]?\s*$|cheers[,!.]?\s*$|sent from my)", re.I)


def provider_for(url: str) -> str | None:
    host = (urlparse(url).hostname or "").lower()
    for pat, name in PROVIDERS:
        if re.search(pat, host):
            return name
    return None


def unwrap_url(url: str) -> str:
    """Undo Outlook SafeLinks / Google redirect wrappers."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    q = parse_qs(p.query)
    if host.endswith("safelinks.protection.outlook.com") and "url" in q:
        return unquote(q["url"][0])
    if host in ("www.google.com", "google.com") and p.path == "/url" and "q" in q:
        return unquote(q["q"][0])
    if host.endswith("urldefense.com") and "__" in url:
        m = re.search(r"__(https?://.+?)__", url)
        if m:
            return m.group(1)
    return url


def find_links(sections: list[tuple[str, str]], extra: list[tuple[str, str]]) -> list[dict]:
    seen = {}
    for source, text in sections + extra:
        for raw in URL_RE.findall(text or ""):
            url = unwrap_url(raw.rstrip(".,;:>"))
            if url in seen:
                continue
            prov = provider_for(url)
            seen[url] = {"url": url, "provider": prov or "other", "file_share": bool(prov), "source": source}
    return list(seen.values())


def split_note(text: str) -> tuple[str, str, str | None]:
    m = SPLIT_RE.search(text or "")
    if not m:
        return text or "", "", None
    return text[: m.start()].rstrip(), text[m.start():].strip(), m.group(0).strip()[:80]


def _clean(line: str) -> str:
    line = re.sub(r"^[\s>]+", "", line).strip()
    line = BULLET_RE.sub("", line)          # "- Base - Dark green stone", "· Total length: 16\"", "1) Shade: linen"
    line = line.replace("\u00a0", " ").strip()
    return line.strip("*_ ").strip() if line.startswith(("*", "_")) else line  # "*Chandelier (4 qty):*" (bold)


def _merge_headed_lines(lines: list[str]) -> list[str]:
    """'Chandelier (4 qty):' followed by '5’Dia x 5’OAH' reads as one fixture line.

    A line naming a fixture and ending with ':' absorbs the next one or two non-empty lines that carry
    dimensions or finishes but name no fixture of their own."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln and ln.endswith(":") and NOUN_RE.search(ln) and not SPEC_KEY_RE.match(ln):
            parts, j, seen = [ln], i + 1, 0
            while j < len(lines) and seen < 2:
                nxt = lines[j]
                if not nxt:
                    if seen:
                        break
                    j += 1
                    continue
                if NOUN_RE.search(nxt) or not (DIM_RE.search(nxt) or FINISH_RE.search(nxt)):
                    break
                parts.append(nxt)
                seen += 1
                j += 1
            if seen:
                out.append(" ".join(parts))
                out.extend([""] * (j - i - 1))  # keep line positions stable for the block pass
                i = j
                continue
        out.append(ln)
        i += 1
    return out


def _strip_signature(lines: list[str]) -> list[str]:
    for i, ln in enumerate(lines):
        if SIGNATURE_START.match(ln):
            return lines[:i]
    return lines


def _qty_in(line: str) -> int | None:
    m = QTY_RE.search(line)
    if not m:
        return None
    val = next(g for g in m.groups() if g)
    return int(val)


def extract_from_section(text: str, source: str) -> dict:
    """Heuristic extraction for one section (salesperson_note or client_text)."""
    lines = _merge_headed_lines([_clean(ln) for ln in (text or "").splitlines()])
    fixtures, quantities, mr_signals, mr_quantities, instructions = [], [], [], [], []
    for i, ln in enumerate(lines):
        if not ln:
            continue
        is_mr = bool(MODEL_ROOM_RE.search(ln))
        if is_mr:
            mr_signals.append(ln)
        # --- code: qty pairs ("500: 200 / 501: 100")
        pairs = []
        for code, qty in PAIR_RE.findall(ln):
            if code.isdigit() and len(code) <= 2 and int(code) <= 24:  # looks like a time
                continue
            pairs.append((code.upper(), int(qty)))
        for code, qty in CODE_QTY_RE.findall(ln):
            if (code.upper(), int(qty)) not in pairs and not (code.isdigit() and len(code) <= 2):
                pairs.append((code.upper(), int(qty)))
        for code, qty in pairs:
            entry = {"code": code, "qty": qty, "source": source, "text": ln[:200]}
            (mr_quantities if is_mr else quantities).append(entry)
        # --- "Desk lamp: 607" / "556 table lamp": a count for a named fixture
        nq = NOUN_QTY_RE.match(ln) if not pairs else None
        if not nq and not pairs:
            named = NAMED_QTY_RE.match(ln)
            if (named and not NAMED_QTY_EXCLUDE.match(named.group(1)) and not DIM_RE.search(ln)
                    and not (1900 <= int(named.group(2)) <= 2100)
                    and any(QTY_CONTEXT_RE.search(p or "") for p in lines[max(0, i - 6):i])):
                (mr_quantities if is_mr else quantities).append(
                    {"code": None, "qty": int(named.group(2)), "source": source, "text": ln[:200],
                     "fixture": named.group(1).strip().lower()})
                continue
        if nq and not DIM_RE.search(ln):
            fixture_name = (nq.group(1) or nq.group(4) or "").strip().lower()
            qty_val = int(nq.group(2) or nq.group(3))
            if not (1900 <= qty_val <= 2100 and nq.group(3)):  # "2026 lamps" is a year, not a count
                (mr_quantities if is_mr else quantities).append(
                    {"code": None, "qty": qty_val, "source": source, "text": ln[:200], "fixture": fixture_name})
                continue
        # --- fixture lines
        noun = NOUN_RE.search(ln)
        has_dim, has_fin = bool(DIM_RE.search(ln)), bool(FINISH_RE.search(ln))
        qty = _qty_in(ln)
        if noun and (has_dim + has_fin + (qty is not None)) >= 2 and not pairs:
            fixtures.append({"text": ln[:300], "noun": noun.group(0).lower(), "dimensions": has_dim,
                             "finish": has_fin, "qty": qty, "source": source, "kind": "line"})
            if qty is not None:
                (mr_quantities if is_mr else quantities).append(
                    {"code": None, "qty": qty, "source": source, "text": ln[:200], "fixture": noun.group(0).lower()})
        elif qty is not None and not pairs:
            # A plain quantity statement ("sconce, qty 40 pcs"): recorded, not a fixture description.
            (mr_quantities if is_mr else quantities).append(
                {"code": None, "qty": qty, "source": source, "text": ln[:200],
                 "fixture": noun.group(0).lower() if noun else None})
        elif is_mr and not pairs:
            m = re.search(r"\b(\d{1,4})\s+(?:for|in)\s+(?:the\s+)?model", ln, re.I) or \
                re.search(r"model\s*(?:room|unit)s?\s*[:=\-]\s*(\d{1,4})\b", ln, re.I)
            if m:
                mr_quantities.append({"code": None, "qty": int(m.group(1)), "source": source, "text": ln[:200]})
        if source == "salesperson_note" and INSTRUCTION_RE.search(ln) and not pairs and not is_mr:
            instructions.append(ln[:200])
    # --- key: value blocks ("Item: table lamp / Finish: brass / Qty: 1000")
    body_lines = _strip_signature(lines)
    i = 0
    while i < len(body_lines):
        starts_block = SPEC_KEY_RE.match(body_lines[i]) or (
            SPEC_HEADER_RE.match(body_lines[i]) and i + 1 < len(body_lines)
            and SPEC_KEY_RE.match(next((x for x in body_lines[i + 1:i + 5] if x), "")))
        if starts_block:
            j = i
            # A title line just above the block ("Finishes for the new desk lamp (GR-LT-05):") names the fixture.
            title = next((x for x in reversed(body_lines[max(0, i - 3):i]) if x), "")
            title = title if title.endswith(":") and (NOUN_RE.search(title) or re.search(CODE_PART, title)) \
                and not SPEC_KEY_RE.match(title) else ""
            block = []
            def _continues(k: int) -> bool:
                """A key line, a section header followed by a key line, or a blank line before either."""
                if k >= len(body_lines):
                    return False
                ln_k = body_lines[k]
                if SPEC_KEY_RE.match(ln_k):
                    return True
                nxt = next((x for x in body_lines[k + 1:k + 5] if x), "")  # tolerate up to 3 blank lines
                if SPEC_HEADER_RE.match(ln_k) and (SPEC_KEY_RE.match(nxt) or SPEC_HEADER_RE.match(nxt)):
                    return True
                return not ln_k and bool(nxt) and (SPEC_KEY_RE.match(nxt) or SPEC_HEADER_RE.match(nxt))
            while _continues(j):
                if body_lines[j] and not SPEC_HEADER_RE.match(body_lines[j]):
                    block.append(body_lines[j])
                elif body_lines[j]:
                    block.append(body_lines[j].rstrip(":") + ":")
                j += 1
            if title:
                block.insert(0, title)
            if len(block) >= 3:
                joined = " / ".join(block)
                noun = NOUN_RE.search(joined)
                qty = None
                for b in block:
                    if re.match(r"^\s*(?:qty|quantity)", b, re.I):
                        m = re.search(r"(\d{1,6})", b)
                        qty = int(m.group(1)) if m else None
                already = any(f["text"] in joined for f in fixtures)
                fixtures = [f for f in fixtures if f["text"] not in joined]
                from .bodyspec import parse_block

                fixtures.append({"text": joined[:600], "noun": noun.group(0).lower() if noun else "item",
                                 "dimensions": bool(DIM_RE.search(joined)), "finish": bool(FINISH_RE.search(joined)),
                                 "qty": qty, "source": source, "kind": "block", "fields": parse_block(joined)})
                if qty is not None and not already and not any(q["qty"] == qty and q["text"] in joined for q in quantities):
                    quantities.append({"code": None, "qty": qty, "source": source, "text": joined[:200],
                                       "fixture": noun.group(0).lower() if noun else None})
            i = max(j, i + 1)
        else:
            i += 1
    return {"fixtures": fixtures, "quantities": quantities, "model_room_signals": mr_signals,
            "model_room_quantities": mr_quantities, "instructions": instructions,
            "room_multipliers": room_multipliers(lines)}


ROOMS_RE = re.compile(r"(?<![\w.])(\d{1,5}(?:,\d{3})?)\s*(?:guest\s*)?(?:rooms?|guestrooms?|keys|units|suites)\b", re.I)


def room_multipliers(lines: list[str]) -> list[dict]:
    """"100 rooms" + the items named on the same line (or the line right after, for a "100 rooms:" heading).
    A room count that names no item is ignored (decision 27 Sep)."""
    from .classify import find_codes

    out = []
    for i, ln in enumerate(lines):
        m = ROOMS_RE.search(ln or "")
        if not m or re.search(r"model\s*$", ln[:m.start()], re.I):
            continue
        rooms = int(m.group(1).replace(",", ""))
        if rooms < 2:
            continue
        scope = ln + (" " + lines[i + 1] if ln.rstrip().endswith(":") and i + 1 < len(lines) and lines[i + 1] else "")
        rest = scope[:m.start()] + " " + scope[m.end():]
        items = [c for c in find_codes(rest) if "-" in c or any(ch.isdigit() for ch in c)]
        items += [n.group(0).lower() for n in NOUN_RE.finditer(rest)]
        if items:
            out.append({"rooms": rooms, "items": list(dict.fromkeys(items))[:30], "text": scope[:200],
                        "source": "heuristic"})
    return out


BODY_SYSTEM = """You read an email that a lighting salesperson forwarded to an RFQ (request for quote) inbox.
It has two parts: SALESPERSON NOTE (the forwarder's own words) and CLIENT THREAD (the client's emails).
Return ONLY a JSON object:
{"fixtures": [{"description": str, "dimensions": str|null, "finish": str|null, "material": str|null, "shade": str|null, "quantity": int|null, "code": str|null, "options": [str], "source": "salesperson_note"|"client_text"}],
 "quantities": [{"code": str|null, "qty": int, "source": "salesperson_note"|"client_text", "text": "short quote"}],
 "model_room": {"requested": bool, "quantities": [{"code": str|null, "qty": int, "text": "short quote"}]},
 "room_multipliers": [{"rooms": int, "items": [str], "text": "short quote"}],
 "changes": [{"code": str|null, "item": str|null, "field": "cct"|"finish"|"material"|"lamping"|"dimensions"|"shade"|"mounting"|"other", "value": str, "text": "short quote"}],
 "instructions_ignored": ["short quote of salesperson instructions about freight, pricing, competitors, who to send the quote to"]}
Rules: options = alternatives the client wants quoted for the SAME fixture (e.g. "acrylic shade" and "linen shade"); keep them on one fixture. fixtures = only fixture-level RFQ detail written in the text (a described light fitting with dimensions/finish/quantity), not references to attachments. quantities: include per-code quantities like "500: 200" (code "500", qty 200). Never treat freight, pricing or competitor instructions as fixture data. Use [] / false when absent.
Reading real emails:
- Specs are often written as bullets, headings ("Overall", "Base", "Shade") or "Chandelier (4 qty): 5' Dia x 5' OAH" with the dimensions on the next line: merge a named fixture and the lines under it into ONE fixture.
- Fixtures described only in the email text count, even when the email also mentions attachments that are not attached.
- When a quantity is revised later in the thread ("Revised quantities: Desk lamp: 607"), use the most recent statement (the one nearest the top of the thread) and do not also list the superseded one.
- model_room.requested is true when the email asks for model-room or mock-up pricing, or gives model-room quantities ("(1) for model room").
- room_multipliers: when the email gives a number of rooms / keys / units AND says which items that count applies to ("100 guestrooms: desk lamp and bedside sconce, quantities are per room", "GR-LT-05 x 100 rooms"), list the room count and those items (codes or names exactly as written). The sheet quantity of each such item becomes its per-room quantity x rooms. If the email gives a room count without saying which items it applies to, return [] for it. A room count is never a quantity: do not also list it under quantities.
- changes: the client asks to change an item that is already in the attached documents, named by its code ("For DF-02, -03 and -04, can the color temperature be increased to 3000k?", "DF-06 metal finish bronze instead of the satin brass"). One entry per item code and per field: field "cct" with value like "3000K", "finish" with the new finish ("bronze"), etc.; anything else is field "other" with the request as value. Use the most recent request in the thread. A quantity change goes ONLY in quantities, never in changes. An item removed from scope is not a change. Such items are NOT fixtures: fixtures are only items described in the text itself, so a code with nothing but a change request must not be listed under fixtures."""


CHANGE_FIELDS = {"cct", "finish", "material", "lamping", "dimensions", "shade", "mounting", "other"}


def llm_extract(ctx: RunContext, note: str, client: str) -> dict:
    prompt = f"SALESPERSON NOTE:\n-----\n{note[:6000]}\n-----\nCLIENT THREAD:\n-----\n{client[:14000]}\n-----"
    data = ask_json(ctx.settings, BODY_SYSTEM, prompt, max_tokens=2500)
    fixtures, quantities = [], []
    for f in data.get("fixtures") or []:
        if not isinstance(f, dict) or not f.get("description"):
            continue
        src = f.get("source") if f.get("source") in ("salesperson_note", "client_text") else "client_text"
        q = f.get("quantity")
        text = " — ".join(str(x) for x in (f.get("code"), f.get("description"), f.get("dimensions"), f.get("finish")) if x)
        fields = {k: str(f[k])[:300] for k in ("description", "dimensions", "finish", "material", "shade")
                  if f.get(k)}
        opts = [str(o)[:200] for o in (f.get("options") or []) if o]
        if opts:
            fields["options"] = opts
        fixtures.append({"text": text[:400], "noun": str(f.get("description"))[:40].lower(),
                         "dimensions": bool(f.get("dimensions")), "finish": bool(f.get("finish")),
                         "qty": int(q) if isinstance(q, (int, float)) else None, "source": src, "kind": "llm",
                         "code": f.get("code"), "fields": fields})
    for q in data.get("quantities") or []:
        if isinstance(q, dict) and isinstance(q.get("qty"), (int, float)):
            src = q.get("source") if q.get("source") in ("salesperson_note", "client_text") else "client_text"
            quantities.append({"code": (str(q["code"]).upper() if q.get("code") else None), "qty": int(q["qty"]),
                               "source": src, "text": str(q.get("text", ""))[:200]})
    mr = data.get("model_room") or {}
    mrq = [{"code": (str(x["code"]).upper() if x.get("code") else None), "qty": int(x["qty"]),
            "source": "llm", "text": str(x.get("text", ""))[:200]}
           for x in (mr.get("quantities") or []) if isinstance(x, dict) and isinstance(x.get("qty"), (int, float))]
    rooms = []
    for x in data.get("room_multipliers") or []:
        if isinstance(x, dict) and isinstance(x.get("rooms"), (int, float)) and x["rooms"] > 1 and x.get("items"):
            rooms.append({"rooms": int(x["rooms"]), "items": [str(i)[:80] for i in x["items"] if i][:30],
                          "text": str(x.get("text", ""))[:200], "source": "llm"})
    changes = []
    for x in data.get("changes") or []:
        if not isinstance(x, dict) or not x.get("value") or not (x.get("code") or x.get("item")):
            continue
        field = str(x.get("field") or "other").lower()
        changes.append({"code": str(x["code"]).upper()[:30] if x.get("code") else None,
                        "item": str(x.get("item") or "")[:80] or None,
                        "field": field if field in CHANGE_FIELDS else "other",
                        "value": str(x["value"])[:120], "text": str(x.get("text", ""))[:200], "source": "client_text"})
    return {"fixtures": fixtures, "quantities": quantities, "room_multipliers": rooms, "changes": changes[:60],
            "model_room_requested": bool(mr.get("requested")), "model_room_quantities": mrq,
            "instructions": [str(x)[:200] for x in (data.get("instructions_ignored") or [])][:10]}


def fixture_detail_sufficient(fixtures: list[dict]) -> bool:
    for f in fixtures:
        signals = int(bool(f.get("dimensions"))) + int(bool(f.get("finish"))) + int(f.get("qty") is not None)
        if f.get("kind") == "block" and signals >= 1:
            return True
        if signals >= 2:
            return True
        # Decision 3 Oct 2026: a named item with a quantity is enough for a body-only RFQ
        # (e.g. "17 floor lamp shades, 2 table lamp shades" with reference photos).
        named = f.get("code") or f.get("noun") or (f.get("fields") or {}).get("description")
        if f.get("qty") is not None and named:
            return True
    return False



# --------------------------------------------------------------- body images
IMAGE_SPEC_WORDS = ("manf", "manufacturer", "finish", "lamping", "mounting",
                    "remarks", "quantity", "qty", "dimension", "overall",
                    "voltage", "wattage", "model", "fixture", "chandelier",
                    "pendant", "sconce", "reference number", "shade", "socket",
                    "color temp", "dimmable", "material")
MAX_BODY_IMAGES = 8
MAX_IMAGE_CHARS = 3000
MAX_IMAGE_TOTAL = 12000


def image_body_text(ctx) -> tuple[str, list[str]]:
    """Text printed inside the email's images, as part of the body.

    11 Oct 2026 (River District): the body text carried no fixture lines and
    two photos were attached, so the run was SKIPPED as 'photos_only' -- but
    the fixture table (two chandeliers with manufacturer, finish, lamping,
    mounting height and remarks) was printed INSIDE one of those images. It
    was never read. A whole RFQ was lost to a decision made from metadata.

    An image in an email body is part of that body. Read it first, decide
    after. Logos are excluded on evidence (few words, no specification
    vocabulary) rather than on pixel size, which is what binned a real spec
    table on 30 InGold.
    """
    from .redact import ocr_image_text          # deferred: avoids an import cycle
    out, notes, seen, used = [], [], set(), 0
    try:
        files = ctx.db.run_files(ctx.run_id)
    except Exception:                            # noqa: BLE001 - never break the run
        return "", notes
    for f in files:
        if used >= MAX_BODY_IMAGES:
            break
        if f["held"] or not f["rel_path"] or not str(f["mime"] or "").startswith("image/"):
            continue
        w, h, size = f["width"] or 0, f["height"] or 0, f["size"] or 0
        if size < 3000 or (w and h and min(w, h) < 60):
            continue                             # true icons: too small to hold a table
        sha = f["sha256"] or "id{}".format(f["id"])
        if sha in seen:
            continue                             # the same signature in every quoted reply
        seen.add(sha)
        used += 1
        try:
            txt = ocr_image_text(ctx, ctx.run_dir / f["rel_path"]) or ""
        except Exception as exc:                 # noqa: BLE001
            ctx.log("Could not read image {!r} ({}); continuing".format(f["name"], exc),
                    stage="analyze_body", level="warn")
            continue
        words = txt.split()
        hits = sum(1 for k in IMAGE_SPEC_WORDS if k in txt.lower())
        if len(words) < 8 and hits < 2:
            notes.append("{}: {} word(s), no specification wording - treated as a logo"
                         .format(f["name"], len(words)))
            continue
        snippet = txt[:MAX_IMAGE_CHARS]
        out.append("[text printed in image {}]\n{}".format(f["name"], snippet))
        ctx.log("Read {} word(s) of text inside image {!r} ({} specification term(s)); "
                "treated as part of the email body".format(len(words), f["name"], hits),
                stage="analyze_body")
        if sum(len(o) for o in out) > MAX_IMAGE_TOTAL:
            break
    return "\n\n".join(out), notes


def run(ctx: RunContext) -> dict:
    s = ctx.settings
    un = ctx.load_output("unpack") or {}
    top = un.get("top", {})
    text = top.get("text", "")
    note, thread, marker = split_note(text)
    from_addr = (top.get("from") or "").lower()
    sender_is_sales = any(d in from_addr for d in s.sales_domains)
    if marker is None and not sender_is_sales:
        # A client writing directly: the whole body is client text.
        note, thread = "", text
    nested_texts = [(n.get("subject", ""), n.get("text", "")) for n in un.get("nested", [])]
    client_text = "\n\n".join([thread] + [t for _, t in nested_texts])

    # 11 Oct 2026: an image in the body IS the body. Read it before deciding
    # the body says nothing -- River District's entire fixture table lived in
    # one, and the run was skipped as "photos only".
    _img_text, _img_notes = image_body_text(ctx)
    if _img_text:
        client_text = (client_text + "\n\n" + _img_text).strip()

    sections = [("salesperson_note", note), ("client_text", client_text)]
    extra = [("client_text", "\n".join(top.get("html_links", [])))]
    for n in un.get("nested", []):
        extra.append(("client_text", "\n".join(n.get("html_links", []))))
    links = find_links(sections, extra)

    h_note = extract_from_section(note, "salesperson_note")
    h_client = extract_from_section(client_text, "client_text")
    heur = {
        "fixtures": h_note["fixtures"] + h_client["fixtures"],
        "quantities": h_note["quantities"] + h_client["quantities"],
        "model_room_signals": h_note["model_room_signals"] + h_client["model_room_signals"],
        "model_room_quantities": h_note["model_room_quantities"] + h_client["model_room_quantities"],
        "instructions": h_note["instructions"],
        "room_multipliers": h_note["room_multipliers"] + h_client["room_multipliers"],
        "changes": [],
    }
    method = "heuristic"
    llm_note = None
    result = dict(heur)
    if s.llm_enabled and (note.strip() or client_text.strip()):
        try:
            llm = llm_extract(ctx, note, client_text)
            result.update({"fixtures": llm["fixtures"], "quantities": llm["quantities"],
                           "room_multipliers": llm["room_multipliers"], "changes": llm.get("changes") or [],
                           "model_room_quantities": llm["model_room_quantities"] or heur["model_room_quantities"],
                           "instructions": llm["instructions"] or heur["instructions"]})
            if llm["model_room_requested"] and not result["model_room_signals"]:
                result["model_room_signals"] = ["(Claude) model-room pricing requested"]
            method = f"claude ({s.classifier_model})"
        except LLMError as exc:
            llm_note = f"Claude body extraction failed ({exc}); used the heuristic instead."
            ctx.log(llm_note, stage="analyze_body", level="warn")

    mr_signals = result["model_room_signals"]
    model_room = {
        "requested": bool(mr_signals),
        "pricing_requested": any(re.search(r"pric|quote|cost", x, re.I) for x in mr_signals),
        "signals": mr_signals[:10],
        "quantities": result["model_room_quantities"],
    }
    project = derive_project_name(top.get("subject"))
    out = {
        "note": note,
        "client_thread": thread,
        "split_marker": marker,
        "sender_is_sales": sender_is_sales,
        "salesperson": top.get("from"),
        "links": links,
        "file_share_links": [l for l in links if l["file_share"]],
        "fixtures": result["fixtures"],
        "quantities": result["quantities"],
        "model_room": model_room,
        "room_multipliers": result["room_multipliers"],
        "changes": result["changes"],
        "instructions_ignored": result["instructions"],
        "body_has_fixture_detail": fixture_detail_sufficient(result["fixtures"]),
        "method": method,
        "llm_note": llm_note,
        "project": project,
    }
    ctx.log(f"Body: {len(links)} link(s) ({len(out['file_share_links'])} file-share), "
            f"{len(out['fixtures'])} fixture line(s), {len(out['quantities'])} quantity statement(s)"
            + (f", {len(out['changes'])} change request(s)" if out["changes"] else "")
            + (", model room mentioned" if model_room["requested"] else "") + f" [{method}]", stage="analyze_body")
    return out


def summary_line(out: dict) -> str:
    parts = [f"{len(out.get('links', []))} link(s)", f"{len(out.get('fixtures', []))} fixture line(s)",
             f"{len(out.get('quantities', []))} quantity statement(s)"]
    if out.get("model_room", {}).get("requested"):
        parts.append("model room")
    return ", ".join(parts)
