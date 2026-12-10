"""
Geometry primitives. Everything that turns word boxes into rows, runs and cells.

This module exists because one constant caused most of both failure directions in
the Sunset Station run. `detect._lines` bucketed words into rows with

    key = round((w.y0 + w.y1) / 2 / 14)

a FIXED 14-pixel grid, at 300 dpi. Two consequences, in opposite directions:

  too fine   two words on the same printed line whose centres differ by more
             than 7px land in different rows. The phrase splits, so the phone
             span, the address match and the multi-word register match all fail.
             Silently, and differently on every page.

  too coarse there is no horizontal constraint at all, so words from three
             different table columns at the same height join one "row", and a
             merged bounding box over them spans every column between them.
             That is the full-width bar through page 1's table.

So rows are now built by vertical OVERLAP, scaled to the page's own median word
height, and a matched phrase is painted as a list of CONTIGUOUS RUNS rather than
one merged rectangle. A match that straddles a column gap paints two small boxes.

The cell grid comes from the PDF's own rulings where they exist and from ink
projection where they do not; every box is clipped to the cell it started in, so
no box can cross a column boundary even if a detector wants it to.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Box = tuple[int, int, int, int]


# ----------------------------------------------------------------- basic ops

def area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersect(a: Box, b: Box) -> Box | None:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def overlap_frac(inner: Box, outer: Box) -> float:
    """How much of `inner` lies inside `outer`."""
    hit = intersect(inner, outer)
    return 0.0 if hit is None else area(hit) / max(1, area(inner))


def union(boxes: Sequence[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def pad(b: Box, px: int, w: int, h: int) -> Box:
    return (max(0, b[0] - px), max(0, b[1] - px),
            min(w, b[2] + px), min(h, b[3] + px))


# ---------------------------------------------------------------------- rows

def median_height(words) -> float:
    if not words:
        return 14.0
    hs = sorted(max(1, w.y1 - w.y0) for w in words)
    return float(hs[len(hs) // 2])


def rows(words, tol: float = 0.45) -> list[list]:
    """Group words into visual rows by vertical overlap, not by a fixed grid.

    Two words share a row when their vertical extents overlap by more than
    `tol` of the shorter one, or when their centres are within `tol` of the
    page's median word height. Scale-free, so it behaves the same at 200 dpi
    and 300 dpi and on a page mixing 6pt notes with 24pt titles.

    Rows are returned top to bottom, words left to right.
    """
    if not words:
        return []
    mh = median_height(words)
    ordered = sorted(words, key=lambda w: ((w.y0 + w.y1) / 2, w.x0))
    out: list[list] = []
    current: list = [ordered[0]]
    cy = (ordered[0].y0 + ordered[0].y1) / 2

    for w in ordered[1:]:
        wcy = (w.y0 + w.y1) / 2
        # vertical overlap with the row's running band
        band0 = min(x.y0 for x in current)
        band1 = max(x.y1 for x in current)
        ov = min(band1, w.y1) - max(band0, w.y0)
        short = max(1, min(band1 - band0, w.y1 - w.y0))
        if ov / short >= tol or abs(wcy - cy) <= mh * tol:
            current.append(w)
            cy = sum((x.y0 + x.y1) / 2 for x in current) / len(current)
        else:
            out.append(sorted(current, key=lambda x: x.x0))
            current = [w]
            cy = wcy
    out.append(sorted(current, key=lambda x: x.x0))
    return out


def lines(words, grid: "CellGrid | None" = None, gap_mult: float = 2.6) -> list[list]:
    """Visual rows split into CELL LINES -- one line of text inside one cell.

    `rows()` returns a line that runs the full width of the page, straight
    through a table's columns. Every line-based rule used to run on those, and
    on Orleans that one fact produced four different failures:

      - "49 per floors" in QTY joined to "on each floor" in AREA, and the
        joined text looked like a street address -> a bar across two columns
      - an email in the MANUFACTURER cell glued to "to exceed 4\" Depth)" in
        the DESCRIPTION cell, so a register match blacked out a dimension
      - the split-email rule fires when the head is the LAST word on the line;
        in a table the last word on a full-width row is in another column, so
        "tyson@" never matched and shipped readable
      - "Consultant" took "Job #:" as its value, label and all

    A line ends at a vertical table rule, or at a gap wider than a few word
    heights where there is no rule (a table drawn with whitespace, or a scan).
    """
    out: list[list] = []
    for row in rows(words):
        mh = max(1.0, median_height(row))
        cur = [row[0]]
        for w in row[1:]:
            prev = cur[-1]
            ruled = grid is not None and grid.has_columns and any(
                prev.x1 - 2 <= x <= w.x0 + 2 for x in grid.xs[1:-1])
            if ruled or (w.x0 - prev.x1) > mh * gap_mult:
                out.append(cur)
                cur = [w]
            else:
                cur.append(w)
        out.append(cur)
    return out


def same_cell_below(line: list, all_lines: list[list], max_down: int = 3) -> list[list]:
    """The next few lines that sit in the same column as `line`."""
    x0 = min(w.x0 for w in line); x1 = max(w.x1 for w in line)
    y1 = max(w.y1 for w in line)
    mh = median_height(line)
    # Same column means LEFT-ALIGNED with this line, not merely somewhere to
    # the right of it: a contact column sitting beside an address column must
    # not be mistaken for the address's next line.
    below = [l for l in all_lines
             if min(w.y0 for w in l) > y1 - mh * 0.3
             and min(w.y0 for w in l) - y1 < mh * 5.5 * max_down
             and abs(min(w.x0 for w in l) - x0) < mh * 2.5]
    below.sort(key=lambda l: min(w.y0 for w in l))
    return below[:max_down]


def adjacent(a, b, mh: float | None = None) -> bool:
    """Are two words neighbours on the same printed line?

    Used to decide where a phrase may be joined. The gap allowance scales with
    word height so it is the same rule at any DPI.
    """
    h = mh or max(1, (a.y1 - a.y0))
    if abs((a.y0 + a.y1) / 2 - (b.y0 + b.y1) / 2) > h * 0.7:
        return False
    gap = b.x0 - a.x1
    return -0.3 * h <= gap <= h * 1.8


def v_adjacent(a, b) -> bool:
    """Are two text_rot words neighbours in a vertical column?

    text_rot words are stacked vertically with overlapping x-extents. They
    are near if their x-ranges overlap and they are close in y. The vertical
    gap tolerance is generous because rotated title-block text can be spaced
    out.
    """
    h = max(1, (a.y1 - a.y0 + b.y1 - b.y0) / 2)
    # x ranges must overlap
    if max(a.x0, b.x0) > min(a.x1, b.x1) + h * 0.5:
        return False
    # y gap must be reasonable -- allow up to 4x word height for spacing
    y_gap = abs(min(a.y0, b.y0) - max(a.y1, b.y1))
    if min(a.y1, b.y1) >= max(a.y0, b.y0):
        y_gap = 0  # overlapping
    return y_gap <= h * 4.0


def runs(words: Sequence, mh: float | None = None) -> list[list]:
    """Split a matched word span into contiguous runs.

    This is the replacement for a single merged bounding box. A span whose words
    sit either side of a column gap becomes two runs, so it paints two small
    boxes instead of one rectangle spanning the gap and everything in it.

    For vertical text_rot words, adjacency is checked with v_adjacent instead
    of adjacent, because text_rot words are stacked vertically and adjacent()
    assumes horizontal layout. Without this, a locality match like
    "NAPA VALLEY, CA" running vertically is split into individual word runs
    that are each too small to paint.
    """
    if not words:
        return []
    # Detect vertical text: if all words are text_rot, use vertical adjacency
    vertical = all(getattr(w, 'source', '') == 'text_rot' for w in words)
    if vertical:
        # Sort by idx to preserve reading order (bottom-to-top in the column)
        ordered = sorted(words, key=lambda w: w.idx)
    else:
        ordered = sorted(words, key=lambda w: (w.y0, w.x0))
    mh = mh or median_height(ordered)
    out: list[list] = [[ordered[0]]]
    for w in ordered[1:]:
        if vertical:
            if v_adjacent(out[-1][-1], w):
                out[-1].append(w)
            else:
                out.append([w])
        else:
            if adjacent(out[-1][-1], w, mh):
                out[-1].append(w)
            else:
                out.append([w])
    return out


def boxes_for(words: Sequence, mh: float | None = None) -> list[Box]:
    """The boxes a matched span should paint: one per contiguous run."""
    return [union([(w.x0, w.y0, w.x1, w.y1) for w in r]) for r in runs(words, mh)]


def vertical_lines(words, tol_x: float | None = None) -> list[list]:
    """Group text_rot words into vertical columns, ordered for matching.

    text_rot words are vertically arranged (each in its own horizontal row),
    so row-based matchers in match_register and match_units can never see
    multi-word sequences like "NAPA VALLEY, CA" or "PARTS AND LABOR".

    This groups them by x-proximity into vertical columns, then splits each
    column at large y-gaps so that visually separate text blocks (e.g. a
    project name at y~800 vs copyright text at y~1500) become independent
    lines. Without this split, find_localities sees a 40-word line and
    demands a postcode after the state code, rejecting "NAPA VALLEY, CA".

    Each sub-group is sorted by spatial reading order: column-first
    (ascending x), then bottom-to-top (descending y), which is the
    natural direction for 90° CCW-rotated text. This is stable across
    reindex(), which reassigns idx to horizontal scan order.
    """
    rot = [w for w in words if getattr(w, 'source', '') == 'text_rot']
    if not rot:
        return []
    mh = median_height(rot)
    tol = tol_x if tol_x is not None else max(mh * 2.0, 30.0)

    # Sort by x-centre, then group by x-proximity
    rot_sorted = sorted(rot, key=lambda w: (w.x0 + w.x1) / 2)
    groups: list[list] = [[rot_sorted[0]]]
    for w in rot_sorted[1:]:
        prev_cx = sum((v.x0 + v.x1) / 2 for v in groups[-1]) / len(groups[-1])
        cx = (w.x0 + w.x1) / 2
        if abs(cx - prev_cx) <= tol:
            groups[-1].append(w)
        else:
            groups.append([w])

    # Within each x-group, split at large y-gaps. A project name at y~800
    # and copyright text at y~1500 are visually separate blocks even though
    # they share the same x column. Use v_adjacent to decide: if two
    # consecutive words (by y) aren't vertically adjacent, they belong to
    # separate text blocks.
    result = []
    for g in groups:
        if len(g) < 2:
            continue
        by_y = sorted(g, key=lambda w: w.y0)
        sub: list[list] = [[by_y[0]]]
        for w in by_y[1:]:
            if v_adjacent(sub[-1][-1], w):
                sub[-1].append(w)
            else:
                sub.append([w])
        for s in sub:
            if len(s) >= 2:
                # Sort by vertical reading order: column-first (ascending x),
                # then bottom-to-top (descending y). This is the natural
                # reading direction for 90° CCW-rotated text and is stable
                # across reindex(), unlike idx which gets reassigned to
                # horizontal scan order by reindex().
                result.append(sorted(s, key=lambda w: (
                    (w.x0 + w.x1) / 2, -(w.y0 + w.y1) / 2)))
    return result


# ---------------------------------------------------------------- cell grid

class CellGrid:
    """Column and row rulings for a page, used to stop a box crossing a cell.

    Built from the PDF's own vector rulings when the page is native (pdfplumber
    hands them over for free), and from ink projection when it is a scan. Either
    way the result is two sorted lists of coordinates; `clip` snaps a box back
    inside whichever cell its centre falls in.
    """

    def __init__(self, xs: Sequence[int], ys: Sequence[int], w: int, h: int):
        self.xs = sorted({0, *(int(x) for x in xs if 0 < x < w), w})
        self.ys = sorted({0, *(int(y) for y in ys if 0 < y < h), h})
        self.w, self.h = w, h

    @property
    def has_columns(self) -> bool:
        return len(self.xs) > 2

    def cell(self, b: Box) -> Box:
        """The cell containing the box's centre."""
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        x0 = max([x for x in self.xs if x <= cx], default=0)
        x1 = min([x for x in self.xs if x > cx], default=self.w)
        y0 = max([y for y in self.ys if y <= cy], default=0)
        y1 = min([y for y in self.ys if y > cy], default=self.h)
        return (x0, y0, x1, y1)

    def clip(self, b: Box, margin: int = 2) -> Box:
        """Shrink a box so it cannot leave its own cell.

        Margin pulls the box a couple of pixels off the ruling so the table
        border itself survives; a black box sitting exactly on a rule looks
        like the table is broken.
        """
        if not self.has_columns:
            return b
        c = self.cell(b)
        out = (max(b[0], c[0] + margin), max(b[1], c[1] + margin),
               min(b[2], c[2] - margin), min(b[3], c[3] - margin))
        # Defence in depth. Clipping exists to stop a box spilling a few
        # pixels over a table rule. If it would remove more than a third of a
        # box, the "rule" is almost certainly not one -- and the result is
        # half a word left readable. Leave the box alone instead.
        if area(out) < 0.66 * area(b):
            return b
        return out

    def column_of(self, b: Box) -> tuple[int, int]:
        c = self.cell(b)
        return (c[0], c[2])


def grid_from_rulings(vlines: Sequence[float], hlines: Sequence[float],
                      w: int, h: int, scale: float) -> CellGrid:
    return CellGrid([v * scale for v in vlines], [y * scale for y in hlines], w, h)


def grid_from_ink(gray: np.ndarray, min_frac: float = 0.55) -> CellGrid:
    """Derive rulings from a rendered page when the PDF has no vector lines.

    A table rule is a run of dark pixels spanning most of the page in one axis.
    Scans lose the vector geometry, and scans are exactly where column-crossing
    boxes do the most damage, so this is not an optional path.
    """
    h, w = gray.shape
    dark = gray < 128
    col = dark.mean(axis=0)
    row = dark.mean(axis=1)
    xs = _peaks(col, min_frac, w)
    ys = _peaks(row, min_frac, h)
    return CellGrid(xs, ys, w, h)


def _peaks(profile: np.ndarray, min_frac: float, span: int) -> list[int]:
    idx = np.where(profile > min_frac)[0]
    if idx.size == 0:
        return []
    out, start, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > 3:
            out.append((start + prev) // 2)
            start = i
        prev = i
    out.append((start + prev) // 2)
    return out


# --------------------------------------------------------------- unread ink

def unread_ink(gray: np.ndarray, words, cell: int = 48) -> list[dict]:
    """Ink on the page that no OCR word accounts for.

    This is the detector for the failure mode that has bitten this project at
    every generation: the engine reports PASS because it can only report what it
    could READ. A flattened logo, a photographed sketch, a stamped mark, signage
    inside a product render -- none of them are words, so none of them appear in
    the word list, so neither detection nor the leak scan can see them.

    Measuring ink not covered by any word box turns that invisible gap into an
    explicit, deterministic signal that costs milliseconds and no model call.
    Regions it returns are sent to vision; anything still unresolved is flagged.
    """
    h, w = gray.shape
    ink = gray < 200
    if not ink.any():
        return []
    covered = np.zeros_like(ink, dtype=bool)
    for wd in words:
        x0, y0 = max(0, wd.x0 - 2), max(0, wd.y0 - 2)
        x1, y1 = min(w, wd.x1 + 2), min(h, wd.y1 + 2)
        if x1 > x0 and y1 > y0:
            covered[y0:y1, x0:x1] = True

    residual = ink & ~covered
    gh, gw = h // cell + 1, w // cell + 1
    dens = np.zeros((gh, gw), dtype=float)
    for gy in range(gh):
        for gx in range(gw):
            blk = residual[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell]
            if blk.size:
                dens[gy, gx] = float(blk.mean())

    hot = dens > 0.06
    return _blobs(hot, cell, w, h, dens)


def _blobs(hot: np.ndarray, cell: int, w: int, h: int,
           dens: np.ndarray) -> list[dict]:
    """Connect hot grid cells into regions, largest first."""
    gh, gw = hot.shape
    seen = np.zeros_like(hot, dtype=bool)
    out: list[dict] = []
    for sy in range(gh):
        for sx in range(gw):
            if not hot[sy, sx] or seen[sy, sx]:
                continue
            stack, cells = [(sy, sx)], []
            seen[sy, sx] = True
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < gh and 0 <= nx < gw and hot[ny, nx] \
                            and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            ys = [c[0] for c in cells]
            xs = [c[1] for c in cells]
            box = (max(0, min(xs) * cell), max(0, min(ys) * cell),
                   min(w, (max(xs) + 1) * cell), min(h, (max(ys) + 1) * cell))
            if area(box) < (cell * cell):
                continue
            out.append({
                "box": box,
                "cells": len(cells),
                "density": round(float(np.mean([dens[y, x] for y, x in cells])), 3),
                "area_frac": round(area(box) / max(1, w * h), 4),
            })
    out.sort(key=lambda d: -d["cells"])
    return out[:12]


# ------------------------------------------------------------ ink snapping

def snap_to_ink(gray: np.ndarray, box: Box, padding: int = 4) -> Box | None:
    """Shrink a coordinate-guessed box to the marked pixels inside it.

    Only needed for the one remaining case where a box cannot come from word
    geometry: artwork with no text. Everywhere else the model returns word
    indices and the geometry is exact, which is what removes box drift as a
    category of failure rather than tuning it down.
    """
    h, w = gray.shape
    x0, y0 = max(0, box[0]), max(0, box[1])
    x1, y1 = min(w, box[2]), min(h, box[3])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    region = gray[y0:y1, x0:x1] < 235
    if region.mean() < 0.01:
        return None
    r = np.where(region.any(axis=1))[0]
    c = np.where(region.any(axis=0))[0]
    if r.size == 0 or c.size == 0:
        return None
    return (max(0, x0 + int(c[0]) - padding), max(0, y0 + int(r[0]) - padding),
            min(w, x0 + int(c[-1]) + padding), min(h, y0 + int(r[-1]) + padding))


# ------------------------------------------------------- layout fingerprint

def fingerprint(grid: CellGrid, words, w: int, h: int) -> str:
    """A content-free signature of the page's LAYOUT, for template clustering.

    Sunset Station is fifteen pages of two templates. If fourteen pages in a
    cluster carry a vendor block in the same region and one does not, that page
    is a detection MISS, not a difference -- and the system can say so itself
    instead of us noticing by reading the output. Content is deliberately
    excluded so the same template matches across projects.
    """
    # Ruling positions are quantised to a twentieth of the page and bucketed by
    # count, not listed exactly. The first smoke test put three pages of two
    # real templates into three separate clusters because ink-derived rulings
    # differ by a few pixels between pages; a fingerprint that precise clusters
    # nothing and the consistency check never fires.
    def _q(vals, span):
        return sorted({round(v / max(1, span) * 20) for v in vals})

    cols = len(_q(grid.xs, w))
    col_bucket = 0 if cols <= 2 else (1 if cols <= 4 else (2 if cols <= 8 else 3))
    row_bucket = min(3, len(_q(grid.ys, h)) // 6)
    occ = np.zeros((8, 6), dtype=int)
    for wd in words:
        gy = min(7, int(((wd.y0 + wd.y1) / 2) / max(1, h) * 8))
        gx = min(5, int(((wd.x0 + wd.x1) / 2) / max(1, w) * 6))
        occ[gy, gx] += 1
    dense = "".join("1" if occ[y, x] > 3 else "0"
                    for y in range(8) for x in range(6))
    return f"c{col_bucket}r{row_bucket}|{dense}"


def cluster(fingerprints: dict[int, str], max_diff: int = 10) -> dict[str, list[int]]:
    """Group pages by layout similarity, not by an identical signature.

    Exact matching clusters nothing: three pages of the same spec-sheet
    template differed in five of forty-eight occupancy bits purely because
    their content differs. Pages join a cluster when they share the ruling
    buckets and their occupancy grids are within `max_diff` bits, which is what
    lets the consistency check say "this page of the template has far fewer
    boxes than its siblings".
    """
    reps: list[tuple[str, str, list[int]]] = []     # (buckets, bits, pages)
    for page in sorted(fingerprints):
        buckets, _, bits = fingerprints[page].partition("|")
        for b, rbits, pages in reps:
            if b == buckets and _hamming(rbits, bits) <= max_diff:
                pages.append(page)
                break
        else:
            reps.append((buckets, bits, [page]))
    return {f"{b}|{bits}": sorted(pages) for b, bits, pages in reps}


def _hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        return 10 ** 6
    return sum(x != y for x, y in zip(a, b))
