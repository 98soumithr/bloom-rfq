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

from . import geom
from .claude import Claude, ClaudeError
from .detect import Candidate

# Sources that know something, as opposed to sources that infer a shape.
STRONG_SOURCES = {"register", "region", "pattern", "image_logo",
                  "artwork_logo", "unread", "correction"}
WEAK_SOURCES = {"label_value", "repetition"}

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
    remove_ref_texts = {t for t, k in spec_texts.items()
                        if spec_rules.get(k, "keep") == "remove"}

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
            if c.kind in remove_patterns:
                settled.append(c)
            else:
                unclear.append(c)
        elif c.source in ("image_logo", "artwork_logo", "unread", "correction"):
            settled.append(c)
        elif c.source == "region":
            # Identity named by the structure pass, or a word sitting inside a
            # title block / letterhead / footer / vendor block. Both are strong:
            # a factory's data does not live in a letterhead.
            settled.append(c)
        else:
            unclear.append(c)     # label_value, repetition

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

def enforce_keeps(painted: list[Candidate], keeps_by_page: dict[int, list],
                  ) -> tuple[list[Candidate], list[dict]]:
    """Remove any box overlapping a protected region. Applied LAST, always.

    Not a preference and not a policy setting: the final filter between a
    decision and the paint. A box that would cover an item code, a dimension
    callout or a model number is dropped and reported, no matter which layer
    produced it or how confident that layer was.
    """
    blocked: list[dict] = []
    out: list[Candidate] = []
    for c in painted:
        zones = keeps_by_page.get(c.page, [])
        if not zones:
            out.append(c)
            continue
        kept_boxes = []
        for b in c.boxes:
            if any(geom.overlap_frac(b, z) > 0.25 for z in zones):
                blocked.append({"page": c.page, "text": c.text[:120],
                                "source": c.source,
                                "reason": "overlapped a protected spec region"})
                continue
            kept_boxes.append(b)
        if kept_boxes:
            c.boxes = kept_boxes
            out.append(c)
    return out, blocked
