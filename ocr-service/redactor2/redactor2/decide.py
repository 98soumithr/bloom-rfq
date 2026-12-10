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


# Domains a document prints as the TOOL that produced it, not as a component
# to source. "Powered by DesignSpec.com" in a cut-sheet footer is the
# platform's own advertising: it identifies the specifier's toolchain, and no
# factory ever quotes against it. 10 Oct 2026 (Milwaukee Guestrooms): the
# footer credit survived on all 8 pages because the material-supplier
# exemption below matched it, so the URL was kept by rule and no later gate
# ever saw it. These may not take that exemption.
PLATFORM_DOMAINS = frozenset({
    "designspec.com", "specsources.com", "spexx.com", "materialbank.com",
    "swatchbox.com", "canoa.com", "fohlio.com", "programa.design",
    "mydoma.com", "ivyhome.com", "studiodesigner.com", "houzz.com",
    "issuu.com", "docusign.com", "acrobat.com", "wordpress.com",
    "wixsite.com", "squarespace.com", "godaddy.com", "wix.com",
})

_POWERED_BY = re.compile(
    r"\b(powered|generated|created|produced|made|built)\s+(by|with|using)\b", re.I)


def _url_host(s: str) -> str:
    """The bare host of a URL-ish token, lowercased."""
    t = (s or "").strip().lower().strip(".,;:")
    for p in ("https://", "http://"):
        if t.startswith(p):
            t = t[len(p):]
    if t.startswith("www."):
        t = t[4:]
    return t.split("/")[0].strip(".")


def _is_platform_url(c: Candidate) -> bool:
    """A platform credit in the page furniture, never a supplier to source."""
    host = _url_host(c.text)
    if host and (host in PLATFORM_DOMAINS
                 or host.split(".")[0] in {d.split(".")[0]
                                           for d in PLATFORM_DOMAINS}):
        return True
    # "Powered by <anything>.com" on the same line is a tool credit whatever
    # the domain is -- the phrase is the signal, not the name.
    return bool(_POWERED_BY.search(c.context or ""))


def _is_material_url(c: Candidate, register: dict) -> bool:
    """Does this URL belong to a supplier the register decided to keep?

    The old test was `dm in c.text.lower()` -- a bare substring, with no
    length floor and no boundary. Any URL merely CONTAINING a registered
    domain, or sharing a stem with one, took the exemption. The host must now
    equal the registered domain or be a subdomain of it. Tightening this can
    only redact more, which is the safe direction: POLICY.md's asymmetry says
    an unredacted identity on a factory copy is the loss, over-redaction is a
    flagged annoyance.
    """
    host = _url_host(c.text)
    if not host:
        return False
    for dm in register.get("material_domains", []) or []:
        d = _url_host(dm)
        if d and (host == d or host.endswith("." + d)):
            return True
    return False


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
        # One exception, and it is the whole reason this guard exists. The
        # understanding pass files a bare domain it does not recognise under
        # whatever heading fits the page: on the Milwaukee Guestrooms run it
        # filed the footer's own platform credit, "DesignSpec.com", as a
        # technical_standard. That keep verdict runs before every pattern
        # rule, so the URL was kept by rule on all 8 pages and no gate ever
        # saw it -- the leak check flagged it eight times and nothing acted.
        # A document-platform domain is branding wherever the register filed
        # it, so the spec-reference keep may not shield one.
        _platform = (c.source == "pattern" and c.kind == "url"
                     and _is_platform_url(c))
        if kind and spec_rules.get(kind, "keep") == "keep" and not _platform:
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
            if c.kind == "url" and _is_platform_url(c):
                # Settled, and corroborated so no later gate can veto it: a
                # footer credit sits inside the page furniture that every
                # geometric gate treats as protected specification.
                c.corroborated = True
                c.reason = (c.reason + " | document-platform branding"
                            ).strip(" |")
                settled.append(c)
                audit.append({"page": c.page, "text": c.text[:120],
                              "verdict": "remove", "source": "pattern",
                              "rule": "R-PLATFORM-URL",
                              "reason": "document-platform branding, not a "
                                        "supplier URL"})
                continue
            if c.kind == "url" and policy.get("keep_material_urls", True) and (
                    _is_material_url(c, register)
                    or _url_continuation(c, cands, register)):
                audit.append({"page": c.page, "text": c.text[:120], "verdict": "keep",
                              "source": "pattern", "rule": "R-MATERIAL-URL",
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
                max_tokens=3000, task="adjudicate")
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

        # A contact pattern is not a guess: an email, a phone number, a URL, a
        # date, a postal address or a job number matched its own explicit
        # shape. Letting a page-level keep zone veto one is how "Issue Date:
        # 26 MAY 2026" survived on the Rockwell title block while the same
        # rule removed dates elsewhere. Two independent sources agreeing
        # counts for the same reason.
        authoritative = (c.source in AUTHORITATIVE_SOURCES
                         or getattr(c, "corroborated", False)
                         or (c.source == "pattern"
                             and c.kind in SPEC_COLUMN_PATTERNS
                             # 11 Oct 2026 (BL686 pp5, 12): only while the
                             # shape is really there -- see credible_contact.
                             and credible_contact(c)))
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
                rule, why = "R-KEEP-ZONE", "overlapped a protected spec region"
                if c.source == "pattern" and c.kind in SPEC_COLUMN_PATTERNS:
                    # 11 Oct 2026 (BL686 pp5, 12): the pattern fired on
                    # garbled specification ("30000 bours", "@108mm"), so it
                    # does not outrank the protection on that specification.
                    rule, why = ("R-GARBLED-CONTACT",
                                 "a contact pattern with no contact "
                                 "affordance: garbled specification, kept")
                blocked.append({
                    "page": c.page, "text": c.text[:120], "source": c.source,
                    "rule": rule, "reason": why})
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
SPEC_COLUMN_PATTERNS = {"email", "phone", "url", "date", "price",
                        "postal_address", "address", "job_number", "locality"}


def credible_contact(c: Candidate) -> bool:
    """Does this contact pattern carry the evidence its authority assumes?

    A pattern outranks a keep zone, a specification column and the inventory
    because "a contact unit matched its own explicit shape". That reasoning
    holds only while the shape is really there. 11 Oct 2026 (BL686): an
    OCR-garbled lamp-life rating, "30,000 hours" read as "30000 30808 bours",
    matched both the phone and the postal-address pattern, and "O108mm" read
    as "@108mm" matched the email pattern -- and each then overrode the
    protection on the specification it actually was. The audit says so in
    plain words: "identity verdict overrode a protected region ... 30000
    bours".

    So the override is earned per candidate instead of granted per kind. The
    text must hold a contact affordance, and a line that reads as a
    measurement with none at all does not get one. Nothing is removed: a
    pattern that fails this still paints wherever no protection objects.
    """
    from .detect import (EMAIL, PHONE_LABEL, STRONG_SUFFIX, URL,
                         email_evidence, spec_measurement_line)
    text = (c.text or "").strip()
    line = (c.context or "") or text
    if c.kind == "email":
        return bool(EMAIL.search(text) or email_evidence(text))
    if c.kind == "phone":
        labelled = any(PHONE_LABEL.match(t)
                       for t in re.split(r"\s+", line) if t)
        if spec_measurement_line(line) and not labelled:
            return False
        groups = re.findall(r"\d+", text)
        grouped = (bool(groups) and all(len(g) <= 4 for g in groups)) or (
            len(groups) == 1 and 10 <= len(groups[0]) <= 11)
        return bool(sum(ch.isdigit() for ch in text) >= 7
                    and (grouped or labelled))
    if c.kind in ("postal_address", "address", "locality"):
        if spec_measurement_line(line):
            return False
        return bool(STRONG_SUFFIX.search(text) or STRONG_SUFFIX.search(line)
                    or re.search(r"[A-Za-z]{3}", text))
    if c.kind == "url":
        return bool(URL.search(text) or "@" in text or "." in text)
    return True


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
            out.append((int(left), int(right), int(y_top),
                        int(_column_bottom(pr, left, right, y_top))))
        return out
    return []


def _column_bottom(pr, x0: float, x1: float, y_top: float) -> float:
    """Where a column's table actually ends.

    A column used to run from its header to the BOTTOM OF THE PAGE, so every
    footer beneath a spec table counted as specification and the gate blocked
    removals there. That one line is why the Rockwell office address and the
    WAC address were each found five ways and shipped readable.

    The table ends at the first wide horizontal gap below the header: rows of
    a table sit a line apart, and the space before a footer or a note block is
    several lines. Nothing below that is protected by this rule.
    """
    from . import geom
    ys = sorted((w.y0, w.y1) for w in pr.words
                if w.y0 > y_top and x0 <= (w.x0 + w.x1) / 2 <= x1)
    if not ys:
        return y_top
    mh = max(1.0, geom.median_height(pr.words))
    bottom = ys[0][1]
    for a, b in ys[1:]:
        if a - bottom > mh * 3.0:
            break
        bottom = max(bottom, b)
    return bottom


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
                   # 11 Oct 2026 (BL686 pp5, 12): a contact pattern keeps its
                   # run of a spec column only while it reads as a contact.
                   or (c.source == "pattern" and c.kind in SPEC_COLUMN_PATTERNS
                       and credible_contact(c))
                   or getattr(c, "corroborated", False))
        if not cols or allowed:
            kept.append(c)
            continue
        boxes = []
        for b in c.boxes:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(x0 <= cx <= x1 and y < cy <= bot
                   for x0, x1, y, bot in cols):
                audit.append({"page": c.page, "text": c.text[:120], "source": c.source,
                              "rule": "R-COLUMN",
                              "reason": "inferred removal inside a specification "
                                        "column, and no second source agrees"})
            else:
                boxes.append(b)
        if boxes:
            c.boxes = boxes
            kept.append(c)
    return kept, audit


# ------------------------------------------------- protection, worked by rule

# Which sources know something independently of each other. Two hits from
# DIFFERENT groups covering the same words is agreement, and agreement is what
# lets a finding outrank a gate that only guessed.
EVIDENCE_GROUP = {
    "register": "register", "correction": "register",
    "pattern": "pattern",
    "region": "page_model", "region_role": "page_model",
    "label_value": "layout", "repetition": "layout",
    "image_logo": "artwork", "artwork_logo": "artwork", "unread": "artwork",
}


def mark_agreement(cands: list[Candidate]) -> int:
    """Flag candidates two independent groups agree on.

    The gates are geometric guesses: a keep zone comes from the same model
    call that names identities, and a specification column is inferred from
    header words. When the register AND a contact pattern (or a logo, or the
    page model) both cover the same words, that agreement outranks the guess.
    Without this rule one inference can veto a leak three checks agree on,
    which is what happened to the Rockwell footer address.
    """
    from . import geom
    by_page: dict[int, list] = {}
    for c in cands:
        by_page.setdefault(c.page, []).append(c)
    n = 0
    for page_cands in by_page.values():
        for c in page_cands:
            grp = EVIDENCE_GROUP.get(c.source, c.source)
            for o in page_cands:
                if o is c or EVIDENCE_GROUP.get(o.source, o.source) == grp:
                    continue
                if geom.overlap_frac(c.box, o.box) > 0.4:
                    c.corroborated = True
                    n += 1
                    break
    return n


def _url_continuation(c: Candidate, cands: list, register: dict) -> bool:
    """Is this the tail of a kept supplier's URL, wrapped onto the next line?

    "https://architecturalglass.com/product" and
    "/winterlake-extra-long-4mm/" are one address printed across two lines.
    Only the first carries the domain, so the second was painted while the
    first was kept -- a black bar in the middle of a sourcing link.
    """
    doms = [dm for dm in register.get("material_domains", [])]
    if not doms or "." in c.text:
        return False
    for o in cands:
        if o is c or o.page != c.page or o.kind != "url":
            continue
        if not any(dm in o.text.lower() for dm in doms):
            continue
        gap = c.box[1] - o.box[3]
        if -4 <= gap <= (o.box[3] - o.box[1]) * 1.8 and abs(c.box[0] - o.box[0]) < 120:
            return True
    return False


def _clip_out(box, blocked: list, max_pieces: int = 12) -> list:
    """What is left of `box` once every protected rectangle is cut out of it.

    A true rectangle subtraction, in both axes. Cutting whole horizontal bands
    was wrong: a protected word sitting on the same line as an identity would
    take the identity's box with it, turning a protection rule into a leak.
    Here only the ink actually protected is spared, and the rest of the line
    is still painted.
    """
    pieces = [tuple(float(v) for v in box)]
    for b in blocked:
        nxt = []
        for p in pieces:
            x0, y0, x1, y1 = p
            bx0, by0, bx1, by1 = b
            if bx1 <= x0 or bx0 >= x1 or by1 <= y0 or by0 >= y1:
                nxt.append(p)
                continue
            if by0 > y0:
                nxt.append((x0, y0, x1, by0))          # above
            if by1 < y1:
                nxt.append((x0, by1, x1, y1))          # below
            top, bot = max(y0, by0), min(y1, by1)
            if bx0 > x0:
                nxt.append((x0, top, bx0, bot))        # left
            if bx1 < x1:
                nxt.append((bx1, top, x1, bot))        # right
        # Integers, not floats. Everything downstream indexes a pixel array
        # with these, and a float slice is a TypeError that fails the job at
        # the very end -- after every expensive stage has run.
        pieces = [(float(int(q[0])), float(int(q[1])),
                   float(int(q[2] + 0.999)), float(int(q[3] + 0.999)))
                  for q in nxt if q[2] - q[0] > 4 and q[3] - q[1] > 4]
        if len(pieces) > max_pieces:
            pieces = pieces[:max_pieces]
    return pieces


ARTWORK_SOURCES = {"artwork_logo", "unread", "image_logo"}


def looks_like_a_drawing(pr, kind: str) -> bool:
    """A drawing sheet, whether or not the model called it one.

    The page type comes from a model call, and on an elevation with a dozen
    labels it can come back as something else. Two structural signs settle it
    without asking anyone: very little text for the size of the page, and most
    of that text being dimensions and short call-outs rather than sentences.
    """
    if kind in ("drawing", "large_format"):
        return True
    words = getattr(pr, "words", []) or []
    if not words:
        return False
    area_in2 = (getattr(pr, "width", 2550) * getattr(pr, "height", 3300)) / (300.0 * 300.0)
    # Anything bigger than letter or A4 is a plot sheet, and a plot sheet is a
    # drawing whatever else is on it. Both packages checked here set their
    # drawings on 17 x 11 and their specifications on 8.5 x 11.
    if area_in2 > 130:
        return True
    # Deliberately nothing else. A "sparse text" rule looked reasonable and
    # was dangerous: a procurement spec page with only a few lines scored as a
    # drawing, and that page carries the agent's logo -- which must be
    # painted. Page size is the only signal reliable enough to hold back a
    # logo on, and a letter-sized page is never a plot sheet.
    return False


def _names_an_identity(c: Candidate, pr, register: dict | None) -> bool:
    """The mark's own description, or a word read inside it, is a register identity ("Parker Torres Design")."""
    names = set()
    for e in (register or {}).get("entities", []) or []:
        for v in [e.get("name") or ""] + list(e.get("variants") or []):
            v = str(v).strip().lower()
            if len(v) >= 5 and "@" not in v and "." not in v:
                names.add(v)
    text = (c.text or "").lower()
    if any(n in text for n in names):
        return True
    if pr is None:
        return False
    x0, y0, x1, y1 = c.box
    inside = " ".join(w.text.lower() for w in pr.words
                      if w.x0 >= x0 - 4 and w.x1 <= x1 + 4 and w.y0 >= y0 - 4 and w.y1 <= y1 + 4)
    toks = {t for n in names for t in n.split() if len(t) >= 5}
    return any(t in inside for t in toks)


def _in_title_block(c: Candidate, pr) -> bool:
    """An edge band of the sheet: where title blocks and firm logos live.

    11 Oct 2026 (Hotel Vin GR-503 and LT-25): this knew the bottom, the right
    and the left edge, because that is where a title block sits on a sheet
    laid out the usual way round. These sheets are drawn sideways on a
    portrait page, so their title block runs along the TOP of the raster and
    the firm's logo sits in the top-left corner -- outside every band. The
    MARKZEFF logo was detected and described by name on both sheets and then
    held as drawing ink, because the 4 Oct Houston exemption needs this to be
    true. The top is now a band like the others.

    Widening this cannot paint anonymous drawing ink: the only caller also
    requires the mark to name an identity the register holds.
    """
    if pr is None:
        return False
    x0, y0, x1, y1 = c.box
    return (y0 > 0.75 * pr.height or y1 < 0.15 * pr.height
            or x0 > 0.75 * pr.width or x1 < 0.15 * pr.width)


def hold_artwork_on_drawings(painted: list[Candidate], page_types: dict,
                             reads: dict | None = None, register: dict | None = None,
                             ) -> tuple[list[Candidate], list[dict]]:
    """On a drawing sheet, a mark in the ink is the drawing, not a logo.

    The artwork and unread-ink passes paint whatever the model judges
    identifying in ink that no OCR pass could read. On a specification page
    that is a flattened logo, which is exactly what we want. On an elevation
    it is hatching, a leader, a section marker or an equals sign -- and a
    factory builds from those. A drawing keeps its ink unless the register
    puts a name there; anything else becomes a flag for a person to look at.
    """
    kept, audit = [], []
    for c in painted:
        kind = (page_types.get(c.page) or {}).get("type", "")
        pr = (reads or {}).get(c.page)
        drawing = looks_like_a_drawing(pr, kind) if pr is not None else kind in (
            "drawing", "large_format")
        # 4 Oct 2026 (Houston Grand Hotel): the design firm's logo in a drawing's title block was detected
        # ("Parker Torres Design wordmark") and then held as "drawing ink". A mark that names a register identity
        # AND sits in the title-block band is the firm's logo, not the drawing -- it is painted.
        if (c.source in ARTWORK_SOURCES and drawing and _in_title_block(c, pr)
                and _names_an_identity(c, pr, register)):
            kept.append(c)
            continue
        if (c.source in ARTWORK_SOURCES and drawing
                and not getattr(c, "corroborated", False)):
            audit.append({"page": c.page, "text": (c.text or "")[:80],
                          "source": c.source, "rule": "R-DRAWING-INK",
                          "reason": "ink on a drawing sheet: flagged rather "
                                    "than painted"})
            continue
        kept.append(c)
    return kept, audit


# What may paint on its own, and what may only advise.
#
# EVIDENCE is a match against something the document states: a name the
# register holds, a contact unit that matched its own shape, the value of a
# label the page itself printed, an image whose shape says wordmark.
#
# A GUESS is an inference: a span the page-structure call named by word index,
# a role it assigned to a region, a mark repeated across sheets, ink nobody
# could read. Each has been right often enough to keep and wrong often enough
# to cost us: identity spans inside instruction paragraphs, indices off by one
# landing on "L" and "H", tick boxes read as logos, hatching read as artwork.
#
# So a guess now needs a second, independent source covering the same words
# before it paints. It still reaches the report either way, so nothing is
# hidden -- it simply stops being enough on its own.
EVIDENCE_SOURCES = {"register", "pattern", "label_value", "correction",
                    "image_logo", "artwork_logo"}
GUESS_SOURCES = {"region", "region_role", "repetition", "unread"}


_TLD_WORDS = ("com", "net", "org", "www", "mail", "email")


def garbled_contact_like(text: str) -> bool:
    """Does this read as an email or a web address that OCR has wrecked?

    11 Oct 2026 (BL686 p5): "www.vakkerlight.com" and "info@vakkerlight.com"
    sat in the footer of a spec page and shipped readable. OCR read that
    footer as "wore cam" -- the dots are gone and every character is a guess
    -- so no shape rule could fire on it, and the only pass that did see it,
    the page-structure call, was dropped for having nothing to agree with it.
    A contact detail OCR has destroyed is exactly the case where no second
    source CAN agree.

    What survives such a read is the shape of the TAIL: a short final token
    one edit from a top-level domain, after a word. Deliberately a weak
    signal -- the only caller also requires that a pass already called the
    span an identity and that it sits in the page's margin furniture.
    """
    from .detect import _levenshtein_le1, _ocr_fold, email_evidence, norm
    toks = [t for t in re.split(r"[^A-Za-z0-9@.]+", (text or "").strip()) if t]
    # An email that OCR left intact enough to recognise counts however many
    # tokens it is: the token-count gate below is there only for the TAIL
    # test, which needs a word in front of the domain.
    if any(email_evidence(t) for t in toks):
        return True
    if not 2 <= len(toks) <= 6:
        return False
    last, prev = _ocr_fold(norm(toks[-1])), _ocr_fold(norm(toks[-2]))
    if len(prev) < 3 or not last:
        return False
    return any(last == w or _levenshtein_le1(last, w) for w in _TLD_WORDS)


def _in_margin_band(c: Candidate, pr) -> bool:
    """The outer edge of a sheet: letterhead, footer, side stamp."""
    if pr is None or not c.boxes:
        return False
    x0, y0, x1, y1 = c.box
    H, W = getattr(pr, "height", 0) or 0, getattr(pr, "width", 0) or 0
    if not H or not W:
        return False
    return (y1 < H * 0.14 or y0 > H * 0.86
            or x1 < W * 0.12 or x0 > W * 0.88)


def require_second_source(painted: list[Candidate], page_types: dict,
                          reads: dict | None = None,
                          ) -> tuple[list[Candidate], list[dict]]:
    """A guess paints only where a second, independent source agrees."""
    kept, audit = [], []
    for c in painted:
        if c.source not in GUESS_SOURCES or getattr(c, "corroborated", False):
            kept.append(c)
            continue
        kind = (page_types.get(c.page) or {}).get("type", "")
        pr = (reads or {}).get(c.page)
        # 11 Oct 2026 (BL686 p5): the footer's "info@vakkerlight.com" and
        # "www.vore.com" shipped readable. OCR read them as "wore cam", so no
        # contact pattern could fire and this rule dropped the one pass that
        # saw them. An unredacted email on a factory copy is the loss this
        # system exists to prevent, and the cost of being wrong here is a
        # painted scrap of page furniture -- so a guess that reads as a
        # contact detail OCR could not resolve paints, and is flagged.
        if garbled_contact_like(c.text) and _in_margin_band(c, pr):
            c.reason = (c.reason + " | reads as a contact detail OCR could "
                                   "not resolve, in the page furniture"
                        ).strip(" |")
            audit.append({"page": c.page, "text": (c.text or "")[:80],
                          "source": c.source, "rule": "R-GARBLED-CONTACT-INK",
                          "reason": "painted: reads as a contact detail OCR "
                                    "could not resolve, in the page furniture"})
            kept.append(c)
            continue
        # A cover or an index page is almost entirely identity and carries
        # little to damage, so a guess still stands there on its own.
        if kind in ("cover", "index", "title"):
            kept.append(c)
            continue
        audit.append({"page": c.page, "text": (c.text or "")[:80],
                      "source": c.source, "rule": "R-NEEDS-SECOND-SOURCE",
                      "reason": "an inference with nothing else agreeing; "
                                "reported, not painted"})
    return kept, audit


def drop_prose_guesses(painted: list[Candidate], reads: dict, register: dict,
                       ) -> tuple[list[Candidate], list[dict]]:
    """A guess inside a sentence needs corroboration to stand.

    The per-page structure pass names identity spans by word index. Inside a
    block of instructions that goes wrong in two ways at once: the model can
    mistake ordinary nouns ("PURCHASING AGENT", "FABRICATOR") for parties, and
    an index that is off by one lands anywhere in the paragraph. The result is
    a line of instructions chopped into black bars, which tells a factory
    nothing and costs it the instruction.

    The distinction that matters: "Refer to Rockwell Group drawings" IS an
    identity in prose, and it stays, because the register holds that name.
    What goes is a guess in prose that matches no known party and that no
    second source supports.
    """
    from . import locate
    variants = []
    for e in register.get("entities", []) or []:
        variants += [v for v in e.get("variants", []) if len(locate.fold(v)) >= 4]
    folded = [locate.fold(v) for v in variants]

    kept, audit = [], []
    for c in painted:
        if c.source not in ("region", "region_role") or getattr(c, "corroborated", False):
            kept.append(c)
            continue
        pr = reads.get(c.page)
        if pr is None or not c.words:
            kept.append(c)
            continue
        line = _line_of(pr, c.words)
        if len(line) <= 8:                     # a title block, not a sentence
            kept.append(c)
            continue
        ft = locate.fold(c.text)
        if any(ft and (ft in v or v in ft) for v in folded):
            kept.append(c)                     # a known party, named in prose
            continue
        audit.append({"page": c.page, "text": (c.text or "")[:80],
                      "source": c.source, "rule": "R-PROSE-GUESS",
                      "reason": "a guessed identity inside a sentence, "
                                "matching no party in the register"})
    return kept, audit


def _line_of(pr, word_idx: list) -> list:
    """The line the candidate sits on."""
    from . import geom
    want = set(word_idx)
    for row in geom.rows(pr.words):
        if want & {w.idx for w in row}:
            return row
    return []


# What the image classifier calls a company's mark, as opposed to an icon.
# Its own prompt offers "a company logo, wordmark, brand emblem or studio
# signature", so these are the words it echoes back. "icon", "symbol",
# "pictogram" and the like are deliberately absent: an icon is not a logo,
# which is the distinction this whole rule was written to keep.
_COMPANY_MARK = re.compile(
    r"\bwordmark\b|\bcompany\s+logo\b|\bbrand\s+(?:emblem|mark|logo)\b"
    r"|\bstudio\s+signature\b|\blettermark\b|\blogotype\b", re.I)


def _describes_a_company_mark(text: str) -> bool:
    """The classifier's own description says this is a company's mark."""
    return bool(_COMPANY_MARK.search(text or ""))


def drop_tiny_artwork(painted: list[Candidate], reads: dict,
                      register: dict | None = None,
                      ) -> tuple[list[Candidate], list[dict]]:
    """A mark the size of a glyph identifies nobody.

    The artwork and unread-ink passes report any ink no OCR pass could read.
    On a specification page that includes the form's own furniture: a tick
    box beside "SHOP DWGS", a bullet, an equals sign, a rule end. Painting one
    leaves a black square in the middle of a form and tells the factory
    nothing it should not see. A logo is at least a couple of lines tall and
    wider than it is tall; anything smaller is dropped unless a second source
    agrees it is a name.
    """
    from . import geom
    kept, audit = [], []
    for c in painted:
        pr = reads.get(c.page)
        if (c.source not in ARTWORK_SOURCES or pr is None
                or getattr(c, "corroborated", False)):
            kept.append(c)
            continue
        # 11 Oct 2026 (355 LEX p1 and p6): the verifier called the Mazzarini
        # & Co wordmark a leak on both pages and this rule dropped it as form
        # furniture, because at that size it is the size of form furniture.
        # Size answers "is this a mark"; it cannot answer "does this mark
        # identify anyone". When the mark's own description names a party the
        # register holds, that question is already answered.
        if _names_an_identity(c, pr, register):
            c.reason = (getattr(c, "reason", "") + " | small, but names a "
                        "register identity").strip(" |")
            kept.append(c)
            continue
        # 11 Oct 2026 (355 LEX p1, p6): both pages are scans, so the register
        # -- built from text -- never learned "Mazzarini & Co", and the rule
        # above could not fire. The image classifier had already named the
        # firm: "[image logo: Mazzarini & Co company wordmark...]". A verdict
        # from a model that was shown the picture and asked whether it is a
        # logo is not the kind of guess this rule exists to catch.
        if c.source == "image_logo" and _describes_a_company_mark(c.text):
            c.reason = (getattr(c, "reason", "") + " | small, but classified "
                        "as a company wordmark").strip(" |")
            kept.append(c)
            continue
        mh = max(8.0, geom.median_height(pr.words) if pr.words else 30.0)
        # Shape, not just size. A logo is a WORDMARK: several times wider than
        # a line is tall. A tick box beside "FLAME CERT", a bullet, an icon in
        # a "Performance ACT Symbols" row -- all are roughly square and only a
        # line or two across, and a 1.6-line threshold let every one of them
        # through. An embedded image gets a little more latitude than a mark
        # traced out of the ink, but not much: an icon is not a logo either.
        wide = mh * (3.2 if c.source == "image_logo" else 4.0)
        big = []
        for b in c.boxes:
            w_, h_ = b[2] - b[0], b[3] - b[1]
            if h_ < mh * 1.4:
                continue                       # thinner than a line of text
            if w_ >= wide or (w_ >= mh * 2.2 and h_ >= mh * 3.0):
                big.append(b)                  # a wordmark, or a tall emblem
        if not big:
            audit.append({"page": c.page, "text": (c.text or "")[:60],
                          "source": c.source, "rule": "R-TINY-ARTWORK",
                          "reason": "a mark this small is form furniture, "
                                    "not a logo"})
            continue
        if len(big) != len(c.boxes):
            c.boxes = big
        kept.append(c)
    return kept, audit


PERSON_ROLE = re.compile(r"^(prepared|drawn|checked|designed|approved|reviewed|detailed|drafted)\s*by\s*[:#]?$", re.I)
INITIALS = re.compile(r"^[A-Z]{2,3}$")


def _initials_after_role_label(c: Candidate, reads: dict | None) -> bool:
    """Is this short box a person's initials printed after "Prepared By:" / "DRAWN BY:"?

    5 Oct 2026 (Houston): "Prepared By: JP" and the drawings' "DRAWN BY: PB / AC / EH" stayed readable --
    the page-structure pass found them, and this gate dropped them as two-character noise.
    """
    t = (c.text or "").strip()
    if not INITIALS.match(t) or not reads:
        return False
    pr = reads.get(c.page)
    if pr is None:
        return False
    first = pr.by_index().get(c.words[0]) if c.words else None
    if first is None and c.boxes:
        # page-structure guesses carry boxes, not word indices: find the word under the box
        b = c.boxes[0]
        under = [w for w in pr.words if w.text.strip() == t and geom.overlap_frac(w.box(), tuple(b)) > 0.5]
        first = under[0] if under else None
    if first is None:
        return False
    for row in geom.rows(pr.words):
        pos = next((k for k, v in enumerate(row) if v is first), None)
        if pos is None:
            continue
        for n in (2, 3):
            if pos - n >= 0 and PERSON_ROLE.match(" ".join(v.text.strip() for v in row[pos - n:pos])):
                return True
        return False
    return False


def mark_role_initials(painted: list[Candidate], reads: dict) -> tuple[list[Candidate], list[dict]]:
    """Initials right after "Prepared By:" / "DRAWN BY:" are a person, whatever pass found them.

    Marked as corroborated BEFORE the gates, so neither a page-structure keep zone over the title block
    (Houston p10) nor the one-or-two-character rule (pp25, 31) can drop them.
    """
    for c in painted:
        if not getattr(c, "corroborated", False) and _initials_after_role_label(c, reads):
            c.corroborated = True
    return painted, []


def drop_stray_fragments(painted: list[Candidate], reads: dict | None = None) -> tuple[list[Candidate], list[dict]]:
    """A guessed box over one or two characters is never an identity.

    The page-structure pass answers in word indices, and a drifted index lands
    on whatever is next to the real thing: the "L" in a dimension, the "T" in
    a lamp type, the "in" in a sentence. Nobody is identified by two
    characters, so a box that small from a guessing source is dropped. Boxes
    from the register, a contact pattern or a logo are untouched -- initials
    and short marks do identify people.
    """
    GUESSY = {"region", "region_role", "repetition", "label_value", "unread"}
    kept, audit = [], []
    for c in painted:
        t = (c.text or "").strip()
        if c.source in GUESSY and len(t) <= 2 and not getattr(c, "corroborated", False):
            if _initials_after_role_label(c, reads):
                c.corroborated = True        # the label itself says this is a person
                kept.append(c)
                continue
            audit.append({"page": c.page, "text": t, "source": c.source,
                          "rule": "R-FRAGMENT",
                          "reason": "a guessed box over one or two characters "
                                    "identifies nobody"})
            continue
        kept.append(c)
    return kept, audit


def enforce_inventory(painted: list[Candidate], inv_by_page: dict, reads: dict,
                      ) -> tuple[list[Candidate], list[dict]]:
    """Nothing paints over hard-protected specification.

    Protection used to exist only where the page-structure call listed a keep
    span, so one model call decided both what to remove and what to shield.
    This gate is deterministic: item codes, the values of specification
    labels, electrical and lamping values, dimensions and placeholders are
    safe whether or not anything flagged them.

    The one exception, from POLICY.md: a value the document ITSELF labels as
    an identity -- "MANUFACTURER: BOII Lighting" -- is not protected, or the
    protection becomes the hiding place. A GUESS never overrides it.
    """
    from . import geom, inventory as inv_mod
    kept, audit = [], []
    for c in painted:
        inv = inv_by_page.get(c.page) or {}
        pr = reads.get(c.page)
        if not inv or pr is None:
            kept.append(c)
            continue

        # 10 Oct 2026 (Cleveland Clinic): contact patterns (addresses, URLs,
        # etc.) are never specification -- let them override inventory
        # protection, same as they already override keep zones and spec columns.
        # 11 Oct 2026 (BL686 pp5, 12): and only while the contact shape is
        # really there. "30000 bours" and "@108mm" took this exemption over
        # the inventory that had both correctly marked as specification.
        if (c.source == "pattern" and c.kind in SPEC_COLUMN_PATTERNS
                and credible_contact(c)) or getattr(c, "corroborated", False):
            kept.append(c)
            continue

        if c.words:
            hard = {i for i in c.words
                    if inv.get(i, ("", ""))[0] == inv_mod.HARD}
            if hard and inv_mod.identity_labelled(pr, set(c.words), pr.grid):
                c.reason = (c.reason + " | kept: the document labels this an "
                                       "identity").strip(" |")
                kept.append(c)
                continue
            if hard:
                why = inv[sorted(hard)[0]][1]
                idx = pr.by_index()
                left = [idx[i] for i in c.words if i not in hard and i in idx]
                audit.append({"page": c.page, "text": c.text[:120],
                              "source": c.source, "rule": "R-PROTECT",
                              "reason": f"protected specification: {why}"})
                if not left:
                    continue
                c.words = [w.idx for w in left]
                c.boxes = geom.boxes_for(left)
            # Fall through: the box itself is still checked below. A
            # candidate's word list and its box can disagree -- the page
            # structure pass answers in word INDICES, and an index that is
            # off by one points at a real word while the box covers a
            # different one. That is how "@", "#", "9" and "01" were painted
            # on a specification sheet whose inventory protected all four.

        # Whatever the word list says, no box may cover protected ink.
        idx = pr.by_index()
        own = set(c.words or [])
        prot = [(idx[i].x0, idx[i].y0, idx[i].x1, idx[i].y1) for i in inv
                if inv[i][0] == inv_mod.HARD and i in idx and i not in own]
        boxes = []
        for b in c.boxes:
            pieces = _clip_out(b, prot)
            if len(pieces) != 1 or pieces[0] != tuple(b):
                audit.append({"page": c.page, "text": c.text[:120],
                              "source": c.source, "rule": "R-PROTECT-TRIM",
                              "reason": "trimmed clear of protected "
                                        "specification underneath"})
            boxes += [p for p in pieces
                      if (p[2] - p[0]) > 6 and (p[3] - p[1]) > 6]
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
        # 5 Oct 2026 (Houston p2): reading order, not raw pixel order. Sorting by (y0, x0) let one word on
        # the same printed line that sits a few pixels higher -- a "=" read by the rotated OCR pass -- reorder
        # the whole line, so "SUDBURY," landed in the "leading label run" before "PHONE:" and was uncovered.
        ws = [w for row in geom.rows(ws) for w in row]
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
        # 4 Oct 2026 (Houston Grand Hotel): a located match can skip a word in the middle of its run --
        # "3400 SUDBURY, MA 01776" came back as 3400 / MA / 01776, the box was rebuilt from those words and the
        # designer's town stayed readable on every page. Fill the gaps: any word on the same line lying between
        # two of the candidate's words joins it (labels excepted; the inventory gate still protects spec).
        if c.source in ("register", "pattern", "correction") and len(ws) >= 2:
            own = {w.idx for w in ws}
            extra = []
            for w in pr.words:
                if w.idx in own or is_label_token(w.text) or w.source not in ("ocr", "text_layer", "ocr_faint",
                                                                               "ocr_invert"):
                    continue
                cy = (w.y0 + w.y1) / 2
                left = [o for o in ws if o.y0 <= cy <= o.y1 and o.x1 <= w.x0 + 2]
                right = [o for o in ws if o.y0 <= cy <= o.y1 and o.x0 >= w.x1 - 2]
                if left and right and w.x0 - max(o.x1 for o in left) < 6 * (w.y1 - w.y0) \
                        and min(o.x0 for o in right) - w.x1 < 6 * (w.y1 - w.y0):
                    extra.append(w)
            if extra:
                ws = sorted(ws + extra, key=lambda w: (w.y0, w.x0))
        c.words = [w.idx for w in ws]
        c.boxes = geom.boxes_for(ws)
        if pr.grid is not None and pr.grid.has_columns:
            clipped = [b for b in (pr.grid.clip(b) for b in c.boxes) if b[2] > b[0]]
            # 4 Oct 2026 (MonteCedro): a table's column rule is extended across the whole page, so the
            # footer "BLOOM LIGHTING GROUP" (starting left of the table) was clipped at the rule and "BL"
            # stayed readable. The clip may keep a box off a rule; it may never uncover the box's own words.
            def _covered(w):
                return any(b[0] <= w.x0 + 1 and b[2] >= w.x1 - 1 and b[1] <= w.y0 + 1 and b[3] >= w.y1 - 1
                           for b in clipped)
            if all(_covered(w) for w in ws):
                c.boxes = clipped
        kept.append(c)
    return kept, audit
