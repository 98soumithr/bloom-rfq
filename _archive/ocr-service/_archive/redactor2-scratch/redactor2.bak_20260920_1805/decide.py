"""
L4 DECIDE -- which candidates actually get painted.

Rules settle the unambiguous ones. Everything else goes to Claude WITH ITS
CONTEXT, which is the step that would have saved Swish: "Electrical",
"Temperature", "@Bar", "Subtotal", "UL Approved: ETL certified" and "Window
Treatment" were all flagged by shape-based rules, and every one of them is
obviously specification once you can see the line it sits on.

The asymmetry is deliberate and follows POLICY.md: the specification is
protected from passes that GUESS at an identity, never from a value the document
itself labelled. A rep called Stone must not survive because "stone" looks like
a material.
"""
from __future__ import annotations

import json

from .claude import Claude, ClaudeError
from .detect import Candidate

ADJUDICATE_PROMPT = """A lighting RFQ is being redacted before it goes to an \
overseas factory. Identities (design firm, procurement agent, manufacturer, \
vendor rep, person, hotel/client/owner, Bloom Lighting Group itself, lighting \
consultant, competitor factory) must be REMOVED.

Specification must be KEPT. The factory quotes from it. Removing spec text is as \
serious a failure as leaking a name. Spec includes: item and model codes, \
dimensions, finishes, materials, lamping, wattage, voltage, colour temperature, \
quantities, certifications (UL/ETL), mounting, room and area names, form labels, \
column headings, and ordinary words such as Electrical, Lighting, Certified, \
Crafted, Temperature, Hardware, Window Treatment, Bar, Restaurant, Subtotal.

Identities already confirmed in this document:
%%REGISTER%%

For each item below, decide "remove" or "keep".

Remove only if the text itself names or identifies a party. Keep if it is \
specification, a label, a heading, a room name, a material, or ordinary English \
used in its ordinary sense.

Reply with JSON only:
{"decisions":[{"i":0,"verdict":"keep","reason":"column heading"}]}
"""


def apply_rules(cands: list[Candidate], policy: dict,
                register: dict) -> tuple[list[Candidate], list[Candidate]]:
    """Split candidates into settled and needs-adjudication."""
    settled: list[Candidate] = []
    unclear: list[Candidate] = []

    remove_types = set(policy["remove_entity_types"])
    remove_patterns = set(policy["remove_patterns"])
    spec_rules = policy["spec_references"]
    spec_texts = {}
    for r in register.get("spec_references", []):
        spec_texts[r["text"].lower()] = r.get("kind", "unknown")

    for c in cands:
        low = c.text.strip().lower()

        # A spec reference the policy says to keep wins outright.
        kind = spec_texts.get(low)
        if kind and spec_rules.get(kind, "keep") == "keep":
            continue

        if c.source == "pattern":
            (settled if c.kind in remove_patterns else unclear).append(c)
        elif c.source == "register":
            (settled if c.kind in remove_types else unclear).append(c)
        elif c.source in ("image_logo", "vision_logo"):
            settled.append(c)
        else:                                     # label_value and anything else
            unclear.append(c)

    return settled, unclear


def adjudicate(claude: Claude, unclear: list[Candidate], register: dict,
               page_types: dict[int, dict], policy: dict,
               batch: int = 40) -> tuple[list[Candidate], list[dict], list[str]]:
    """Ask Claude about the unclear ones. Returns (to_remove, audit, errors)."""
    to_remove: list[Candidate] = []
    audit: list[dict] = []
    errors: list[str] = []
    if not unclear:
        return to_remove, audit, errors

    reg_txt = json.dumps([{"type": e["type"], "name": e["canonical"]}
                          for e in register.get("entities", [])],
                         ensure_ascii=False)[:3000] or "(none found)"
    prompt_head = ADJUDICATE_PROMPT.replace("%%REGISTER%%", reg_txt)

    for start in range(0, len(unclear), batch):
        chunk = unclear[start:start + batch]
        items = [{
            "i": i,
            "text": c.text[:120],
            "page_type": page_types.get(c.page, {}).get("type", "unknown"),
            "line": c.context[:180],
        } for i, c in enumerate(chunk)]
        try:
            res = claude.ask_json(
                prompt_head + "\n\nITEMS:\n" + json.dumps(items, ensure_ascii=False),
                max_tokens=3000)
        except ClaudeError as exc:
            errors.append(f"adjudication batch {start // batch}: {exc}")
            # Unverified: apply the policy default and flag every one.
            for c in chunk:
                audit.append({"text": c.text, "page": c.page,
                              "verdict": "unverified", "reason": str(exc)[:120]})
                if policy["uncertain_action"] == "remove_and_flag":
                    to_remove.append(c)
            continue

        seen = set()
        for row in res.get("decisions", []):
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
            audit.append({"text": c.text, "page": c.page, "verdict": verdict,
                          "reason": reason})
            if verdict == "remove":
                c.context = (c.context + f" | {reason}")[:220]
                to_remove.append(c)
        for i, c in enumerate(chunk):
            if i not in seen:
                audit.append({"text": c.text, "page": c.page,
                              "verdict": "unanswered", "reason": ""})
                if policy["uncertain_action"] == "remove_and_flag":
                    to_remove.append(c)

    return to_remove, audit, errors
