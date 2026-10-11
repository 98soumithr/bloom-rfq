"""Server-rendered SVG charts (CSP allows no chart library). Specs: <=24px columns, 4px rounded data end,
square at the baseline, 2px surface gap between stacked segments, hairline recessive grid, legend + tooltip
(<title>) + a table view so no outcome is carried by colour alone. Outcome colours are the status palette."""
from __future__ import annotations

import math
from html import escape

from markupsafe import Markup

from .stats import OUTCOME_TITLES, OUTCOMES

COLORS = {"delivered": "#0ca30c", "review": "#fab219", "skipped": "#a8a69c", "failed": "#d03b3b", "active": "#2a78d6"}


def nice_max(v: int) -> tuple[int, int]:
    """Axis top and step: clean numbers (1, 2, 5 x 10^k), 3-5 gridlines."""
    if v <= 4:
        return 4, 1
    raw = v / 4
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    return int(math.ceil(v / step) * step), int(step)


def _col_path(x: float, y: float, w: float, h: float, round_top: bool) -> str:
    if h <= 0:
        return ""
    r = min(4.0, w / 2, h) if round_top else 0
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} "
            f"Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def daily_columns(series: list[dict], *, href=None, height: int = 220) -> Markup:
    """Stacked columns, one per day. `href(date) -> url` makes each day a link."""
    n = max(1, len(series))
    W, left, right, top, bottom = 1000, 34, 8, 14, 34
    H = height
    ph, pw = H - top - bottom, W - left - right
    ymax, step = nice_max(max((d["total"] for d in series), default=0))
    slot = pw / n
    bw = min(24.0, slot * 0.62)
    label_every = 1 if n <= 14 else (2 if n <= 21 else 3)
    out = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Emails per day by outcome" '
           f'preserveAspectRatio="xMidYMid meet">']
    for v in range(0, ymax + 1, step):  # hairline grid + clean ticks
        y = top + ph - ph * v / ymax
        out.append(f'<line class="grid{" base" if v == 0 else ""}" x1="{left}" x2="{W - right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{v:,}</text>')
    for i, d in enumerate(series):
        cx = left + slot * i + slot / 2
        x = cx - bw / 2
        parts = [(o, d[o]) for o in OUTCOMES if d[o]]
        tip = f'{d["date"].strftime("%a %d %b")}: {d["total"]} email{"s" if d["total"] != 1 else ""}'
        if parts:
            tip += " — " + ", ".join(f"{OUTCOME_TITLES[o]} {c}" for o, c in parts)
        g = [f'<g class="col"><title>{escape(tip)}</title>',
             f'<rect class="hit" x="{left + slot * i:.1f}" y="{top}" width="{slot:.1f}" height="{ph + bottom}"/>']
        y_cursor = top + ph
        for j, (o, c) in enumerate(parts):
            h = ph * c / ymax
            seg_h = h - (2 if j < len(parts) - 1 else 0)  # 2px surface gap above every segment but the top one
            y_cursor -= h
            g.append(f'<path d="{_col_path(x, y_cursor + (h - seg_h), bw, seg_h, j == len(parts) - 1)}" '
                     f'fill="{COLORS[o]}"/>')
        if d["total"]:
            g.append(f'<text class="val" x="{cx:.1f}" y="{y_cursor - 5:.1f}" text-anchor="middle">{d["total"]}</text>')
        if i % label_every == 0 or i == n - 1:
            g.append(f'<text class="xl" x="{cx:.1f}" y="{H - bottom + 15}" text-anchor="middle">{d["date"].strftime("%d")}</text>')
            g.append(f'<text class="xl2" x="{cx:.1f}" y="{H - bottom + 28}" text-anchor="middle">{d["date"].strftime("%a")}</text>')
        g.append("</g>")
        block = "".join(g)
        if href:
            block = f'<a href="{escape(href(d["date"]))}" aria-label="{escape(tip)}">{block}</a>'
        out.append(block)
    out.append("</svg>")
    return Markup("".join(out))


def legend() -> Markup:
    items = "".join(f'<li><span class="sw" style="background:{COLORS[o]}"></span>{OUTCOME_TITLES[o]}</li>' for o in OUTCOMES)
    return Markup(f'<ul class="legend" aria-label="Legend">{items}</ul>')


def mini_stack(d: dict) -> Markup:
    """A thin horizontal stacked bar for a day card (proportions of that day's outcomes)."""
    if not d["total"]:
        return Markup('<div class="ministack empty" aria-hidden="true"></div>')
    segs = "".join(f'<span style="flex:{d[o]};background:{COLORS[o]}" title="{OUTCOME_TITLES[o]}: {d[o]}"></span>'
                   for o in OUTCOMES if d[o])
    return Markup(f'<div class="ministack" role="img" aria-label="{d["total"]} emails">{segs}</div>')
