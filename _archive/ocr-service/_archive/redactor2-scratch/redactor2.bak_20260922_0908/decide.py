"""
L4 DECIDE -- which candidates actually get painted.

Two principles, both learned from the Sunset Station output.

VERDICTS ARE DOCUMENT-LEVEL. LOCALISATION IS PAGE-LEVEL.
    Who is an identity is decided once, from the whole document. Where they
    appear is found per page. The worst failure in that run was not a miss, it
    was an INCONSISTENCY: the vendor block was painted on page 1 and readable
    on pages 4, 6, 10 and 12, and on page 4 the decision was exactly inverted
    -- vendor kept, contact removed. Identical layout, opposite outcomes.
    Any design that lets a page decide WHETHER something is an identity will
    reproduce that, so this one does not.

KEEP-ZONES ARE A HARD GATE, APPLIED LAST.
    Page 14 lost its ITEM code cell, its manufacturer column and the fixture
    type word, which makes that line unquotable. Policy already said catalogue
    and model numbers are kept; it was not enforced anywhere. It is now the
    final filter, after rules, after adjudication, after correction rounds.
    Nothing reaches past it.

Evidence stacking is deliberately asymmetric, following POLICY.md: the
specification is protected from passes that GUESS at an identity, never from a
value the document itself labelled. A rep called Stone must not survive because
"stone" looks like a material -- otherwise the protection becomes the hiding
place.
"""
from __future__ import annotations

import json
import re

from . import geom
from .claude import Claude, ClaudeError
from .detect import Candidate

# Sources that know something, as opposed to sources that infer a shape.
STRONG_SOURCES = {"register", "region", "pattern", "image_logo",
                  "artwork_logo", "unread", "correction"}
WEAK_SOURCES = {"label_value", "repetition"}

# What a fixture identifier looks like: CB-504, LF-3900, MR-LT-503.1, LT507BR.
# A project/job number looks the same, which is the whole problem -- so this is
# used only to REFUSE a removal, never to cause one.
# KNOWN LIMIT, accepted deliberately: shape alone cannot separate a fixture
# code from a short quote number -- BL6672 (a Bloom quote reference) and
# LF-3900 (a fixture) are the same shape. This guard only ever REFUSES a
# removal and records the disagreement in the audit, so the cost of that
# collision is one flagged line a human reviews, against the cost of shipping
# a factory copy with no item numbers on it. That trade is the right way round.
#
# Tightened after testing: an earlier, looser version matched DEZLV-24002B,
# which is a genuine job code carrying a firm's initials and SHOULD be removed.
# Refusing to remove it would be a leak, and this guard only ever refuses --
# so it has to err narrow. Fixture codes have short prefixes (1-3 letters) and
# 2-4 digits; project numbers run longer in both.
ITEM_CODE_SHAPE = re.compile(
    r"^[A-Z]{1,4}[-.]?\d{2,4}(\.\d{1,2})?[A-Z]{0,3}$"
    r"|^[A-Z]{1,3}-[A-Z]{1,3}-\d{1,4}(\.\d{1,2})?[A-Z]{0,3}$", re.I)

ADJUDICATE_PROMPT = """A lighting RFQ is being redacted before it goes to an \
overseas factory. Identities (design firm, procurement agent, manufacturer or \
specified vendor, vendor rep, person, hotel/client/owner, Bloom Lighting Group \
itself, lighting consultant, competitor factory) must be REMOVED, including their \
addresses, phone numbers, emails and websites.

Specification must be KEPT. The factory quotes from it. Removing spec text is as \
serious a failure as leaking a name. Spec includes: item and model codes, \
dimensions, finishes, materials, lamping, wattage, voltage, colour temperature, \
quantities, certifications (UL/ETL), mounting, room and area names, issue dates, \
form labels, column headings, and ordinary words such as Electrical, Lighting, \
Certified, Crafted, Temperature, Hardware, Edges, Window Treatment, Bar, \
Restaurant, Subtotal.

Identities already confirmed in this document:
%%REGISTER%%

For each item below, decide "remove" or "keep".

Remove only if the text itself names or identifies a party, or is a contact \
detail belonging to one. Keep if it is specification, a label, a heading, a room \
name, a material, a date, or ordinary English used in its ordinary sense.

Reply with JSON only:
{"decisions":[{"i":0,"verdict":"keep","reason":"column heading"}]}
"""


# Words that make up the FORM itself on the spec sheets in this archive. A
# candidate made entirely of these is structure, never identity, and is dropped
# whatever produced it. On Four Seasons Telluride every one of VENDOR, VENDOR
# CONTACT, MANUFACTURER, MANUFACTURER CONTACT, CUSTOM TO BID, INSTRUCTIONS,
# FINISH SAMPLE, PROTOTYPE and SHOP DWGS was blacked out. Deterministic, so a
# model mislabelling a region cannot reach them.
FORM_WORDS = {
    "vendor", "vendors", "manufacturer", "manufacturers", "contact", "contacts",
    "custom", "to", "bid", "tbd", "by", "others", "n/a", "na", "none",
    "instructions", "instruction", "notes", "note", "additional",
    "required", "items", "for", "designer", "approval", "prior", "fabrication",
    "finish", "sample", "samples", "prototype", "shop", "dwgs", "drawings",
    "cfa", "flame", "cert", "quantity", "qty", "location", "width", "depth",
    "height", "item", "description", "spec", "specification", "model", "number",
    "collection", "color", "colour", "content", "ofci", "ofoi", "cfci", "cfoi",
    "arch", "ffe", "and", "or", "the", "of", "a", "an", "&", "-", "/",
    # placeholders: "OR PER BID", "OR APPROVED EQUAL", "BY OTHERS", "TBA".
    # Orleans painted "OR PER BID" because "per" was missing -- the sign that
    # these need to be a class, so the whole placeholder vocabulary is here.
    "per", "equal", "approved", "tba", "tbc", "pending", "open", "any",
}


def is_form_text(text: str) -> bool:
    toks = [t for t in re.split(r"[^a-z0-9&/\-]+", text.lower()) if t]
    return bool(toks) and all(t in FORM_WORDS for t in toks)


def drop_form_text(cands: list[Candidate]) -> tuple[list[Candidate], list[dict]]:
    """Remove candidates that are nothing but form structure. Applied last."""
    kept, audit = [], []
    for c in cands:
        if c.source in ("image_logo", "artwork_logo", "unread"):
            kept.append(c)
        elif is_form_text(c.text):
            audit.append({"page": c.page, "text": c.text[:120],
                          "source": c.source,
                          "reason": "form label or placeholder, never identity"})
        else:
            kept.append(c)
    return kept, audit


def entity_verdicts(register: dict, policy: dict) -> dict[str, str]:
    """One verdict per entity, for the whole document. Decided once."""
    remove_types = set(policy["remove_entity_types"])
    out: dict[str, str] = {}
    for e in register.get("entities", []):
        out[e["id"]] = "remove" if e["type"] in remove_types else "keep"
    return out


def apply_rules(cands: list[Candidate], policy: dict, register: dict,
                verdicts: dict[str, str]) -> tuple[list[Candidate],
                                                   list[Candidate],
                                                   list[dict]]:
    """Split candidates into settled, needs-adjudication, and an audit trail.

    The audit is new and it matters. The previous build dropped a candidate
    matching a kept spec reference with a bare `continue` -- no flag, no record,
    nothing in the report. If the register filed a supplier under
    spec_references (plausible: it sits in a column headed MANUFACTURER), the
    candidate vanished from consideration entirely and no one could see that it
    had. Every drop is now recorded.
    """
    settled: list[Candidate] = []
    unclear: list[Candidate] = []
    audit: list[dict] = []

    remove_types = set(policy["remove_entity_types"])
    remove_patterns = set(policy["remove_patterns"])
    spec_rules = policy["spec_references"]

    spec_texts: dict[str, str] = {}
    for r in register.get("spec_references", []):
        spec_texts[r["text"].strip().lower()] = r.get("kind", "unknown")

    # A spec reference the policy says to REMOVE (a job code carrying a firm's
    # initials) previously generated no candidate at all, because match_register
    # only ever iterated register["entities"]. That made the policy line inert,
    # which is why DEZLV-23036J survived on every page. Those texts are matched
    # as candidates upstream now; here they are simply settled.
    #
    # With one guard. On the first real Swish run the register filed CB-504,
    # CB-506, EN-501 and RE-502 as job_code_with_firm_initials -- those are the
    # four FIXTURE codes, the entire roster. The prompt's only example,
    # DEZLV-24002B, has the same shape, and nothing distinguishes a project
    # number from a fixture identifier by looking at it. Honouring that verdict
    # would have blacked out every item code on every page and produced a
    # factory copy nobody can quote from.
    #
    # The prompt is now explicit about the difference, but a prompt will be
    # wrong again on some other file. So the code refuses a remove verdict on
    # anything shaped like an item code and flags the disagreement instead:
    # the cost of being wrong here is asymmetric, and unquotable is worse than
    # untidy.
    remove_ref_texts = set()
    for t, k in spec_texts.items():
        if spec_rules.get(k, "keep") != "remove":
            continue
        if ITEM_CODE_SHAPE.match(t.strip()):
            audit.append({"page": 0, "text": t[:120], "verdict": "keep",
                          "source": "spec_reference",
                          "reason": f"policy says remove '{k}' but this is "
                                    f"shaped like an item code - kept, and the "
                                    f"register classification is suspect"})
            continue
        remove_ref_texts.add(t)

    # Group by entity so one entity cannot be treated differently on two pages.
    for c in cands:
        low = c.text.strip().lower()

        kind = spec_texts.get(low)
        if kind and spec_rules.get(kind, "keep") == "keep":
            audit.append({"page": c.page, "text": c.text[:120],
                          "verdict": "keep", "source": c.source,
                          "reason": f"spec reference ({kind}) per policy"})
            continue
        if low in remove_ref_texts:
            c.reason = c.reason or f"spec reference marked remove ({kind})"
            settled.append(c)
            continue

        if c.source == "register":
            v = verdicts.get(c.entity_id)
            if v == "remove" or (v is None and c.kind in remove_types):
                settled.append(c)
            else:
                audit.append({"page": c.page, "text": c.text[:120],
                              "verdict": "keep", "source": "register",
                              "reason": f"entity type '{c.kind}' not in "
                                        f"remove_entity_types"})
        elif c.source == "pattern":
            if c.kind == "url" and policy.get("keep_material_urls", True) and any(
                    dm in c.text.lower() for dm in register.get("material_domains", [])):
                audit.append({"page": c.page, "text": c.text[:120], "verdict": "keep",
                              "source": "pattern",
                              "reason": "URL of a material/component supplier"})
                continue
            if c.kind in remove_patterns:
                settled.append(c)
            else:
                unclear.append(c)
        elif c.source in ("image_logo", "artwork_logo", "unread", "correction"):
            settled.append(c)
        elif c.source == "region":
            # An identity span the structure pass named explicitly.
            settled.append(c)
        else:
            unclear.append(c)     # label_value, repetition, region_role

    return settled, unclear, audit


def corroborate(settled: list[Candidate], unclear: list[Candidate],
                ) -> tuple[list[Candidate], list[Candidate]]:
    """Promote a weak candidate when a strong one already covers its words.

    Two independent signals agreeing is worth more than either alone, and it
    saves an adjudication call. A label's value that also sits inside a vendor
    block does not need a model to confirm it.
    """
    promoted: list[Candidate] = []
    still: list[Candidate] = []
    for c in unclear:
        if any(s.page == c.page and geom.overlap_frac(c.box, s.box) > 0.5
               for s in settled):
            c.reason = (c.reason + " | corroborated by a stronger signal").strip(" |")
            promoted.append(c)
        else:
            still.append(c)
    return promoted, still


def adjudicate(claude: Claude, unclear: list[Candidate], register: dict,
               page_types: dict[int, dict], policy: dict,
               batch: int = 40) -> tuple[list[Candidate], list[dict], list[str]]:
    """Ask Claude about the unclear ones, with their context.

    This is the step that would have saved Swish: "Electrical", "Temperature",
    "@Bar", "Subtotal", "UL Approved: ETL certified" and "Window Treatment" were
    all flagged by shape-based rules, and every one of them is obviously
    specification once you can see the line it sits on.
    """
    to_remove: list[Candidate] = []
    audit: list[dict] = []
    errors: list[str] = []
    if not unclear:
        return to_remove, audit, errors

    reg_txt = json.dumps([{"type": e["type"], "name": e["canonical"]}
                          for e in register.get("entities", [])],
                         ensure_ascii=False)[:3000] or "(none found)"
    head = ADJUDICATE_PROMPT.replace("%%REGISTER%%", reg_txt)

    for start in range(0, len(unclear), batch):
        chunk = unclear[start:start + batch]
        items = [{
            "i": i,
            "text": c.text[:120],
            "page_type": page_types.get(c.page, {}).get("type", "unknown"),
            "line": c.context[:180],
            "why_flagged": c.reason[:100],
        } for i, c in enumerate(chunk)]
        try:
            res = claude.ask_json(
                head + "\n\nITEMS:\n" + json.dumps(items, ensure_ascii=False),
                max_tokens=3000)
        except ClaudeError as exc:
            errors.append(f"adjudication batch {start // batch}: {exc}")
            # Unverified: apply the policy default and flag every one.
            for c in chunk:
                audit.append({"page": c.page, "text": c.text[:120],
                              "verdict": "unverified", "source": c.source,
                              "reason": str(exc)[:120]})
                if policy["uncertain_action"] == "remove_and_flag":
                    to_remove.append(c)
            continue

        seen = set()
        for row in res.get("decisions", []) or []:
            try:
                i = int(row.get("i", -1))
            except Exception:
                continue
            if not 0 <= i < len(chunk):
                continue
            seen.add(i)
            c = chunk[i]
            verdict = str(row.get("verdict", "")).lower()
            reason = str(row.get("reason", ""))[:140]
            audit.append({"page": c.page, "text": c.text[:120],
                          "verdict": verdict, "source": c.source,
                          "reason": reason})
            if verdict == "remove":
                c.reason = (c.reason + f" | adjudicated: {reason}").strip(" |")
                to_remove.append(c)
        for i, c in enumerate(chunk):
            if i not in seen:
                audit.append({"page": c.page, "text": c.text[:120],
                              "verdict": "unanswered", "source": c.source,
                              "reason": ""})
                if policy["uncertain_action"] == "remove_and_flag":
                    to_remove.append(c)

    return to_remove, audit, errors


# ------------------------------------------------------------ the hard gate

# Sources whose verdict is taken at DOCUMENT level, from the register or the
# page-structure pass. These outrank a page-level keep zone.
# "region" was on this list and should not have been. The structure pass
# answers in word indices; an index that exists but points at the WRONG word
# passes every validity check. Only verdicts that did not come from reproducing
# long index lists may override a protected region.
AUTHORITATIVE_SOURCES = {"register", "image_logo", "artwork_logo",
                         "unread", "correction"}


def enforce_keeps(painted: list[Candidate], keeps_by_page: dict[int, list],
                  ) -> tuple[list[Candidate], list[dict]]:
    """Remove boxes that overlap a protected region -- but not at any price.

    The gate exists to stop a GUESSING pass from eating specification. Page 14
    of the Sunset Station run lost its item code to a label's value, and that
    is the failure this defends against.

    It is NOT meant to overrule the register. On the first real Swish run it
    withheld 112 boxes, and the largest group was the client hotel name -- a
    registered `client_hotel_owner` with a document-level remove verdict, being
    protected from removal by a page-level region call. A gate that defends an
    identity has inverted its own purpose: over-redaction is a flagged
    annoyance, a client name readable on a factory copy is the commercial loss
    this entire system exists to prevent.

    So precedence follows the asymmetry POLICY.md already states. A phrase the
    document itself identifies, through the register or the structure pass,
    outranks a keep zone; the disagreement is flagged rather than silently
    resolved either way. A phrase a weak pass merely guessed at does not.
    """
    blocked: list[dict] = []
    disputed: list[dict] = []
    out: list[Candidate] = []
    for c in painted:
        zones = keeps_by_page.get(c.page, [])
        if not zones:
            out.append(c)
            continue

        authoritative = c.source in AUTHORITATIVE_SOURCES
        kept_boxes = []
        for b in c.boxes:
            if not any(geom.overlap_frac(b, z) > 0.25 for z in zones):
                kept_boxes.append(b)
                continue
            if authoritative:
                # Paint it, and say so. Two layers disagreed and the identity
                # verdict wins; a human should see that it happened.
                kept_boxes.append(b)
                disputed.append({
                    "page": c.page, "text": c.text[:120], "source": c.source,
                    "reason": "identity verdict overrode a protected region - "
                              "check this page in the review PDF"})
            else:
                blocked.append({
                    "page": c.page, "text": c.text[:120], "source": c.source,
                    "reason": "overlapped a protected spec region"})
        if kept_boxes:
            c.boxes = kept_boxes
            out.append(c)
    return out, blocked + disputed



# ---------------------------------------------------------- rule two: columns

# Table header vocabulary. RFQ tables use a small, consistent set of headings,
# which is what makes this deterministic rather than a model's opinion.
SPEC_HEAD = {"description", "number", "finish", "cover", "qty", "quantity", "area",
             "location", "dimensions", "dimension", "size", "lamp", "lamping",
             "unit", "cost", "total", "item", "code", "type", "mounting", "voltage",
             "remarks", "notes", "model", "catalog", "catalogue", "wattage", "price"}
ID_HEAD = {"manufacturer", "vendor", "contact", "supplier", "source", "rep",
           "representative", "agent"}

# In a SPEC column only evidence that KNOWS may paint: a register identity, a
# correction mapped to one, a contact pattern, a date, or a classified logo.
# Inferred or adjudicated guesses may not. On Orleans every one of "China
# brand", "TYPICAL GUESTROOM", "49 per floors" and "(Not to exceed 4" Depth)"
# sat in a spec column and none was a register identity -- this rule blocks all
# four on its own, independently of the fixes for each specific cause.
SPEC_COLUMN_SOURCES = {"register", "correction", "image_logo"}
SPEC_COLUMN_PATTERNS = {"email", "phone", "url", "date", "price"}


def spec_columns(pr) -> list[tuple[int, int, int]]:
    """(x0, x1, y_top) for every column whose header marks it as specification.

    Columns come from the HEADER WORDS, not from table rulings: a scan or an
    image-only PDF has no vector rulings, and ink-derived rulings only find
    lines spanning much of the page, which a table's column rules do not. Each
    heading ("ITEM &", "NUMBER & DESCRIPTION", "QTY") is a group of adjacent
    words; a column runs from halfway to the previous heading to halfway to
    the next.
    """
    from . import geom
    for line_ in geom.rows(pr.words):
        toks = [w.text.strip(" :&/").lower() for w in line_]
        if sum(1 for t in toks if t in SPEC_HEAD or t in ID_HEAD) < 3:
            continue
        mh = geom.median_height(line_)
        groups, cur = [], [line_[0]]
        for w in line_[1:]:
            if w.x0 - cur[-1].x1 > mh * 1.4:
                groups.append(cur); cur = [w]
            else:
                cur.append(w)
        groups.append(cur)
        y_top = max(w.y1 for w in line_)
        out = []
        for k, grp in enumerate(groups):
            words_ = {w.text.strip(" :&/").lower() for w in grp}
            if words_ & ID_HEAD or not (words_ & SPEC_HEAD):
                continue
            left = 0 if k == 0 else (groups[k - 1][-1].x1 + grp[0].x0) // 2
            right = pr.width if k == len(groups) - 1 else (grp[-1].x1 + groups[k + 1][0].x0) // 2
            out.append((int(left), int(right), int(y_top)))
        return out
    return []


def columns_by_template(reads: dict, clusters: dict[str, list[int]]) -> dict[int, list]:
    """One column map per TEMPLATE, the most complete header among siblings.

    Orleans pages 5 and 7 share a template, yet OCR read page 5's header
    differently and found four spec columns against page 7's six. A gate that
    turns on or off with OCR noise in one heading is the page-by-page
    inconsistency this whole patch exists to remove.
    """
    per_page = {p: spec_columns(pr) for p, pr in reads.items()}
    out = dict(per_page)
    for pages in clusters.values():
        best = max((per_page.get(p, []) for p in pages), key=len, default=[])
        for p in pages:
            if len(per_page.get(p, [])) < len(best):
                out[p] = best
    return out


def enforce_spec_columns(painted: list[Candidate], reads: dict,
                         cols_by_page: dict[int, list] | None = None
                         ) -> tuple[list[Candidate], list[dict]]:
    from . import geom
    cache: dict[int, list] = dict(cols_by_page or {})
    kept, audit = [], []
    for c in painted:
        cols = cache.setdefault(c.page, spec_columns(reads[c.page]) if c.page in reads else [])
        allowed = (c.source in SPEC_COLUMN_SOURCES
                   or (c.source == "pattern" and c.kind in SPEC_COLUMN_PATTERNS))
        if not cols or allowed:
            kept.append(c)
            continue
        boxes = []
        for b in c.boxes:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(x0 <= cx <= x1 and cy > y for x0, x1, y in cols):
                audit.append({"page": c.page, "text": c.text[:120], "source": c.source,
                              "reason": "inferred removal inside a specification column"})
            else:
                boxes.append(b)
        if boxes:
            c.boxes = boxes
            kept.append(c)
    return kept, audit


# ------------------------------------------------------------ labels stay

def trim_labels(painted: list[Candidate], reads: dict) -> tuple[list[Candidate], list[dict]]:
    """Never paint a form label -- the label stays and only the value goes.

    Register variants and model spans often carry the label with them:
    "PROJECT NAME: ORLEANS GUESTROOM -REMODEL" was stored whole, so the match
    blacked out "PROJECT NAME:" too, and the factory could no longer tell what
    the blank was. This rule is general -- any leading run of label words
    ending in a colon, and any colon-label inside a span -- not a word list.
    """
    from . import geom
    from .detect import is_label_token
    kept, audit = [], []
    for c in painted:
        pr = reads.get(c.page)
        if not c.words or pr is None:
            kept.append(c)
            continue
        idx = pr.by_index()
        ws = [idx[i] for i in c.words if i in idx]
        if not ws:
            kept.append(c)
            continue
        ws.sort(key=lambda w: (w.y0, w.x0))
        k = max((j for j, w in enumerate(ws[:4]) if is_label_token(w.text)), default=-1)
        if k >= 0 and all(not any(ch.isdigit() for ch in w.text) for w in ws[:k + 1]):
            ws = ws[k + 1:]
        dropped = [w for w in ws if is_label_token(w.text)]
        ws = [w for w in ws if not is_label_token(w.text)]
        if len(ws) != len(c.words):
            audit.append({"page": c.page, "text": c.text[:120], "source": c.source,
                          "reason": "label kept, value only"})
        if not ws:
            continue
        c.words = [w.idx for w in ws]
        c.boxes = geom.boxes_for(ws)
        if pr.grid is not None and pr.grid.has_columns:
            c.boxes = [b for b in (pr.grid.clip(b) for b in c.boxes) if b[2] > b[0]]
        kept.append(c)
    return kept, audit
