"""Which redaction leak findings deserve a human.

See patch 64 for the measurement behind the rules. The short version: the
redactor flags a leak on nearly every run and most are its own bad guesses,
so the raw flag is useless as a signal. These four tests keep the ones that
name a real company in full.
"""
from __future__ import annotations

import re

# 27 Oct 2026: nothing is exempt. This briefly held "material_supplier" on
# the belief that suppliers were meant to stay visible. They are not -- the
# redactor has removed them since 17 Oct, and Bloom confirmed the factory
# never needs a supplier name. A supplier left readable is a real leak.
KEEP_TYPES: set[str] = set()

# The vocabulary a lighting specification is written in. A "leak" made only of
# these is the redactor having mistaken a common word for a company.
ORDINARY = set("""floor floors wall walls ceiling ceilings suite suites room rooms lobby
area areas federal general public private main entry entrance corridor north south east west
upper lower level levels finish finishes metal metals brass bronze nickel chrome glass acrylic
linen silk shade shades socket sockets lamp lamps lamping mount mounted mounting hardwired
switch switches cord canopy diffuser diffusers restaurant restaurants bar bars kitchen dining
guest guests ballroom restroom restrooms bathroom pool spa gym lounge
specification specifications spec specs drawing drawings detail details item items type types
project number numbers date dates page pages total quantity qty each unit units overall
diameter height width depth length custom standard required listed approved sample samples
design designs group groups studio studios collection collections pipeline
lighting light lights fixture fixtures product products vendor vendors supplier suppliers
manufacturer manufacturers stone stones mirror mirrors image images wood woods fabric
convention center centre plaza tower house inn resort resorts hotel hotels club
the and for with from this that must shall may not all any one two three four five
bid bids quote quotes quotation purchase order orders contract revision revisions issued
produced provided install installed installation typical similar equal existing new""".split())

_PAIR = re.compile(r"^\s*([a-z_]+)\s*:\s*(.+?)\s*$")
_SPLIT = re.compile(r"[\s/,&-]+")


def _tokens(text: str) -> list[str]:
    return [t for t in _SPLIT.split(str(text or "").strip()) if t]


def _norm(text: str) -> str:
    return " ".join(_tokens(text)).lower().strip(" .,:;'\"()")


def strong_leaks(result: dict, project: str = "") -> list[dict]:
    """The leak findings worth showing a person, worst case first.

    Everything else in `flags` stays where it is: recorded, not raised.
    """
    if not isinstance(result, dict):
        return []
    canon = {}
    for e in (result.get("entities") or []):
        if isinstance(e, dict) and e.get("name"):
            canon[_norm(e["name"])] = str(e.get("type") or "")

    proj = _norm(project or result.get("project") or "")
    proj_words = set(proj.split())

    out: list[dict] = []
    for f in (result.get("flags") or []):
        if not isinstance(f, dict) or f.get("severity") != "leak":
            continue
        m = _PAIR.match(str(f.get("detail", "")))
        if not m:
            continue
        kind, text = m.group(1), m.group(2)
        if kind in KEEP_TYPES:
            continue
        low = _norm(text)
        if not low or low not in canon:
            continue                                  # not a company it named
        toks = _tokens(text)
        if all(t.lower().strip(".,:;'\"()") in ORDINARY for t in toks):
            continue                                  # ordinary words only
        if len(toks) < 2 and len(low) < 8:
            continue                                  # a fragment
        # the factory is told the project name on the sheet we build them
        if low == proj or (proj_words and set(low.split()) <= proj_words):
            continue
        out.append({"kind": kind, "text": text.strip()[:120], "page": f.get("page")})

    out.sort(key=lambda r: (r.get("page") or 0))
    return out


def leaked_pages(leaks: list[dict]) -> list[int]:
    seen = []
    for r in leaks or []:
        p = r.get("page")
        if isinstance(p, int) and p not in seen:
            seen.append(p)
    return sorted(seen)


def describe(leaks: list[dict]) -> str:
    """One sentence a person can act on."""
    if not leaks:
        return ""
    names = []
    for r in leaks:
        t = r.get("text")
        if t and t not in names:
            names.append(t)
    pages = leaked_pages(leaks)
    who = ", ".join('"%s"' % n for n in names[:3]) + ("..." if len(names) > 3 else "")
    return ("%s is still readable on the copy meant for the factory, on %d page(s): %s."
            % (who, len(pages), ", ".join("p%d" % p for p in pages[:10])
               + ("..." if len(pages) > 10 else "")))
