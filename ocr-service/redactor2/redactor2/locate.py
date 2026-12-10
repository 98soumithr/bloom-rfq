"""
L3b LOCATE -- one place that answers "where is this text on this page?"

Everything that needs to find text uses this: register matching, correction
from a verification finding, propagation to other pages, and the leak scan.
Fixing locating once fixes it for all of them. The old code had that job
spread across three implementations, and the weakest of them -- a per-line
matcher -- was the one correction used, which is why a leak that three checks
agreed on produced `correct: 0 candidate boxes`.

Every rule here comes from a page that shipped with a name still readable:

  two lines          "WESTIN INDIANAPOLIS" over "AIRPORT", centred in a title
                     block. The matcher wanted the variant as a run of words
                     on ONE line, so it matched nothing on 3 pages of 9.

  scrambled order    the same title block, read back by OCR as
                     "WESTIN INDIANAPOLIS, INDIANAPOLIS INDIANA AIRPORT" --
                     two lines interleaved into one because a rule runs
                     between them. No sequence matcher can find the name in
                     that; the words are all present and all adjacent, so a
                     GROUP test can.

  letter-spaced      "P A R T S  A N D  L A B O R  D E S I G N" on the Elene
                     title block: every letter is its own OCR token.

  rotated            "THE ELENE / NAPA VALLEY, CA" running up the page edge.
                     Rotated words never form a horizontal row, so a
                     row-based matcher cannot see them at all.

  nine words         "5 Union Square West, 8th Floor, New York NY 10003" --
                     longer than the 7-word window the old matcher tried.

  OCR slips          "BOII Lighting" came back as "boll110glightingde".

Two things this deliberately does NOT do:

  it never returns a box                geometry comes from the words it
                                        matched, never from a guess, and a
                                        match that straddles a column gap
                                        yields one run per side.

  it never matches a bare common word   a single token only matches when the
                                        caller marks it distinctive AND asks
                                        for corroboration. "Parts" and
                                        "Airport" are spec vocabulary; painting
                                        them would destroy the spec.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from . import geom

# OCR confusions folded before comparing. Same table the leak scan uses: at
# 300 dpi through a JPEG ladder these are the same ink.
_FOLD = str.maketrans({"l": "i", "1": "i", "|": "i", "0": "o", "5": "s",
                       "8": "b", "9": "g", "q": "g", "2": "z"})

_PUNCT = re.compile(r"[^\w]+", re.UNICODE)


def fold(s: str) -> str:
    """Normalise for comparison: lowercase, no punctuation, OCR pairs folded."""
    s = _PUNCT.sub("", str(s).lower())
    return s.translate(_FOLD).replace("rn", "m")


def tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[^\w]+", str(s)) if t]


@dataclass
class Hit:
    """One occurrence: the words it covers and how sure we are."""
    words: list                     # read.Word, in reading order
    score: float                    # 0..1
    how: str                        # sequence | group | token
    text: str                       # what was actually on the page


# --------------------------------------------------------------- blocks

def blocks(words: list, grid=None) -> list[list]:
    """Group words into visual blocks: a title-block stack, a footer line, a
    centred header, a rotated caption.

    Proximity in BOTH axes, so a vertical stack of rotated words is a block
    exactly as a horizontal line is. `geom.lines` cannot do this -- it starts
    from horizontal rows, which rotated text never forms.

    A vertical table rule still splits a block, so a match can never join two
    columns.
    """
    if not words:
        return []
    mh = max(1.0, geom.median_height(words))
    # A fixed multiple of text height is wrong on tracked or centred text: the
    # Westin title block sets its words far enough apart that a 3x rule splits
    # the hotel name into separate blocks, which is the failure this module
    # exists to fix. Take the page's own typical word gap instead, and cap it
    # so a whitespace column gap still separates two columns.
    gaps = []
    ws_sorted = sorted(words, key=lambda w: (w.y0, w.x0))
    for a, b in zip(ws_sorted, ws_sorted[1:]):
        if min(a.y1, b.y1) - max(a.y0, b.y0) > 0 and b.x0 >= a.x1:
            gaps.append(b.x0 - a.x1)
    gaps.sort()
    typical = gaps[len(gaps) // 2] if gaps else mh
    near_x = min(mh * 6.0, max(mh * 3.0, typical * 3.0))
    near_y = mh * 1.6

    ws = sorted(words, key=lambda w: (w.y0, w.x0))
    parent = list(range(len(ws)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    for i, w in enumerate(ws):
        for j in range(i + 1, len(ws)):
            v = ws[j]
            if v.y0 - w.y1 > near_y * 2:
                break                      # sorted by y: nothing else is near
            dx = max(0.0, max(w.x0, v.x0) - min(w.x1, v.x1))
            dy = max(0.0, max(w.y0, v.y0) - min(w.y1, v.y1))
            if dx > near_x or dy > near_y:
                continue
            if grid is not None and getattr(grid, "has_columns", False):
                lo, hi = min(w.x1, v.x1), max(w.x0, v.x0)
                if any(lo - 2 <= x <= hi + 2 for x in grid.xs[1:-1]):
                    continue               # a table rule runs between them
            union(i, j)

    groups: dict[int, list] = {}
    for i, w in enumerate(ws):
        groups.setdefault(find(i), []).append(w)
    result = []
    for g in groups.values():
        # A block of predominantly text_rot words reads in the order
        # _rotated_words() created them (encoded in idx), NOT top-to-bottom.
        # Upward-rotated text reads bottom-to-top, so y0-sorting reverses it
        # and the sequence matcher sees "CA VALLEY NAPA" instead of
        # "NAPA VALLEY CA".
        rot_count = sum(1 for w in g if getattr(w, 'source', '') == 'text_rot')
        if rot_count > len(g) / 2:
            result.append(sorted(g, key=lambda w: w.idx))
        else:
            result.append(sorted(g, key=lambda w: (round(w.y0 / max(1.0, mh)), w.x0)))
    return result


def _collapse_spacing(ws: list) -> list:
    """Letter-spaced text: "P A R T S" is five tokens of one character.

    A run of 3+ single-character tokens sitting close together is one word for
    matching purposes. The words themselves are kept, so the boxes stay exact.
    """
    out, i = [], 0
    while i < len(ws):
        j = i
        while j < len(ws) and len(ws[j].text.strip()) == 1:
            j += 1
        if j - i >= 3:
            out.append(("".join(w.text.strip() for w in ws[i:j]), ws[i:j]))
            i = j
        else:
            out.append((ws[i].text, [ws[i]]))
            i += 1
    return out


# --------------------------------------------------------------- matching

class Index:
    """A page prepared once, searched many times.

    Building blocks is the expensive part, and a register holds hundreds of
    variants: doing it per variant would be minutes per page. The pipeline
    builds one Index per page and asks it for every target.
    """

    __slots__ = ("units", "folded", "first_tok")

    def __init__(self, words: list, grid=None):
        self.units: list[list] = []      # per block: [(text, [Word, ...]), ...]
        self.folded: list[list[str]] = []
        self.first_tok: list[set] = []   # per block: folded tokens, for a cheap skip
        for blk in blocks(words, grid):
            u = _collapse_spacing(blk)
            if not u:
                continue
            f = [fold(x[0]) for x in u]
            self.units.append(u)
            self.folded.append(f)
            self.first_tok.append({x for x in f if x})

    def find(self, target: str, *, min_score: float = 0.86,
             allow_single: bool = False,
             first_in_block: bool = False) -> list[Hit]:
        return _find_in(self, target, min_score=min_score,
                        allow_single=allow_single,
                        first_in_block=first_in_block)


def find(target: str, words: list, grid=None, *,
         min_score: float = 0.86, allow_single: bool = False) -> list[Hit]:
    """Every occurrence of `target` among `words`. Convenience wrapper."""
    return Index(words, grid).find(target, min_score=min_score,
                                   allow_single=allow_single)


def _find_in(index: "Index", target: str, *,
             min_score: float = 0.86, allow_single: bool = False,
             first_in_block: bool = False) -> list[Hit]:
    """Three passes, strongest first. A later pass never re-reports words an
    earlier one already claimed.
    """
    t_tokens = tokens(target)
    if not t_tokens:
        return []
    t_fold = fold(target)
    if len(t_fold) < 3:
        return []

    # A one-word target is only ever matched by the token pass, and only when
    # the caller says it is distinctive AND has corroboration. Otherwise
    # "Parts" from "Parts and Labor" would match "ALL METAL PARTS TO MATCH".
    single = len([t for t in t_tokens if len(fold(t)) >= 3]) < 2
    if single and not allow_single:
        return []

    hits: list[Hit] = []
    claimed: set[int] = set()
    probe_all = [fold(t) for t in t_tokens if len(fold(t)) >= 3]

    for bi, units in enumerate(index.units):
        folded = index.folded[bi]
        # Cheap skip: unless some word in this block shares a prefix with one
        # of the target's tokens, no pass below can match. On a page of spec
        # text this rejects nearly every block before any string work.
        if not _plausible(index.first_tok[bi], probe_all, t_fold):
            continue
        n = len(units)
        if single:
            n = 0                      # token pass only
        span_max = min(n, max(2, len(t_tokens) + 3))
        i = 0
        while i < n:
            best = None
            for j in range(min(i + span_max, n), i, -1):
                cand = "".join(folded[i:j])
                if not cand:
                    continue
                # Tight length agreement. At 35% slack a span could start a
                # word early and still pass: "LIGHTING Dimmable Remote Power
                # Supply" scored 0.86 against "Dimmable Remote Power Supply",
                # which would have protected part of the WAC wordmark.
                if abs(len(cand) - len(t_fold)) > max(2, len(t_fold) * 0.2):
                    continue
                r = SequenceMatcher(None, cand, t_fold).ratio()
                if r >= min_score and (best is None or r > best[0]):
                    best = (r, i, j)
            if best:
                best = _trim_edges(best, folded, t_fold)
                _, a, b = best
                ws = [w for u in units[a:b] for w in u[1]]
                if not any(id(w) in claimed for w in ws):
                    claimed |= {id(w) for w in ws}
                    hits.append(Hit(ws, best[0], "sequence",
                                    " ".join(w.text for w in ws)[:120]))
                i = b
            else:
                i += 1

        # ---- 2. group: every token present in this block, any order -------
        # This is the one that finds a name OCR scrambled or wrapped oddly.
        # Strict on purpose: every token of 3+ characters must be matched by
        # its own word, and short names need the whole block to be small.
        probe = probe_all
        if len(probe) >= 2:
            used, matched = set(), []
            for p in probe:
                for k, (txt, ws) in enumerate(units):
                    if k in used or any(id(w) in claimed for w in ws):
                        continue
                    f = folded[k]
                    # Containment only counts when the two words are close in
                    # length. "ALL" folds to "aii", which is contained in
                    # "instaiiation" -- and that is how a paragraph of
                    # instructions got three words blacked out for a firm name
                    # that was never on the page.
                    contained = (len(p) >= 5 and len(f) >= 5
                                 and (p in f or f in p)
                                 and min(len(p), len(f)) / max(len(p), len(f)) >= 0.7)
                    if f == p or contained or (
                            len(f) >= 4 and SequenceMatcher(None, f, p).ratio() >= 0.9):
                        used.add(k)
                        matched.append((k, ws))
                        break
            if len(matched) == len(probe):
                ws = [w for _, g in sorted(matched) for w in g]
                # A name occupies one spot on the page. Matched words that are
                # spread across a paragraph are coincidence, not a name: the
                # run must be tight in both axes and unbroken in reading order.
                if _tight(matched, units, ws):
                    claimed |= {id(w) for w in ws}
                    hits.append(Hit(ws, 0.9, "group",
                                    " ".join(w.text for w in ws)[:120]))

        # ---- 3. single distinctive token, only when asked -----------------
        # `first_in_block` is what keeps this honest. A company name leads its
        # block: "WESTIN Indianapolis Airport", "FLICK MARS". An ordinary word
        # that happens to be somebody's name sits mid-sentence: "ALL METAL
        # PARTS TO MATCH". Without this the head pass paints spec text, which
        # is the failure it must never cause.
        if allow_single and len(probe) == 1:
            for k, (txt, ws) in enumerate(units):
                if first_in_block and k != 0:
                    continue
                if any(id(w) in claimed for w in ws):
                    continue
                f = folded[k]
                if f == probe[0] or (len(probe[0]) >= 6 and probe[0] in f):
                    claimed |= {id(w) for w in ws}
                    hits.append(Hit(ws, 0.8, "token",
                                    " ".join(w.text for w in ws)[:120]))
    return hits


def _trim_edges(best: tuple, folded: list[str], t_fold: str) -> tuple:
    """Drop a stray word at either end of a sequence match when the name matches better without it.

    5 Oct 2026 (Houston): the scan takes the FIRST start position with an acceptable score, and the length
    slack lets one short neighbour ride along. The word printed just before a name in reading order was
    painted with it: the page number in "Page 3 | PARKER-TORRES DESIGN INC." and the drawing scale
    '3"= 1'-0"' above "HOUSTON GRAND HOTEL - RIVER OAKS" in a title block. A neighbour that is really part of
    the name never scores better when removed, so only true strays go.
    """
    r, a, b = best
    changed = True
    while changed and b - a > 1:
        changed = False
        for a2, b2 in ((a + 1, b), (a, b - 1)):
            cand = "".join(folded[a2:b2])
            if not cand:
                continue
            r2 = SequenceMatcher(None, cand, t_fold).ratio()
            if r2 > r:
                r, a, b, changed = r2, a2, b2, True
                break
    return (r, a, b)


def runs_of(hit: Hit) -> list[list]:
    """A hit's words split into contiguous runs, so boxes never span a gap."""
    return geom.runs(hit.words)


def _plausible(block_tokens: set, probe: list[str], t_fold: str) -> bool:
    """Could this block possibly hold the target? Cheap, and never a false no.

    A block qualifies if any of its words starts like one of the target's
    tokens (first three characters), or if a target token is contained in one
    of its words, or if the block is letter-spaced (single characters, where
    per-word comparison means nothing).
    """
    if not probe:
        return True
    heads = {p[:3] for p in probe}
    for w in block_tokens:
        if len(w) <= 1:
            return True
        if w[:3] in heads:
            return True
        for p in probe:
            if len(p) >= 4 and (p in w or w in p):
                return True
    return False


def _tight(matched: list, units: list, ws: list) -> bool:
    """Do these matched words sit together, the way a printed name does?

    A name is a compact mark on the page. Words scattered through a paragraph
    are coincidence -- "ALL ... HARDWARE ... DESIGNER" is not a firm. But
    compact takes two shapes here, and both are real:

      horizontal   a centred title block, which OCR may interleave with the
                   line beneath it, so a few foreign words in between are
                   allowed;
      vertical     a rotated name running up a page edge, which is TALL and
                   narrow rather than wide and short.
    """
    ks = sorted(k for k, _ in matched)
    if any(b - a > 4 for a, b in zip(ks, ks[1:])):
        return False                      # too far apart in reading order
    xs0 = min(w.x0 for w in ws); xs1 = max(w.x1 for w in ws)
    ys0 = min(w.y0 for w in ws); ys1 = max(w.y1 for w in ws)
    w_span, h_span = xs1 - xs0, ys1 - ys0
    line_h = max(1.0, sum(w.y1 - w.y0 for w in ws) / len(ws))
    ink = sum(w.x1 - w.x0 for w in ws)
    widest = max(w.x1 - w.x0 for w in ws)
    horizontal = h_span <= line_h * 3.2 and w_span <= ink * 2.4 + line_h * 4
    vertical = w_span <= widest * 1.8 and h_span <= line_h * (len(ws) + 2) * 1.6
    return horizontal or vertical
