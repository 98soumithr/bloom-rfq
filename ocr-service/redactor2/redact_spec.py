#!/usr/bin/env python3
"""
redact_spec.py — Bloom Lighting Group RFQ redaction (pytesseract + Pillow).

Replaces the PyMuPDF implementation. PyMuPDF is AGPL and excluded under the
full-source-delivery obligation to the client.

Licences of everything used here:
    pytesseract  Apache 2.0
    Pillow       MIT-CMU
    pdf2image    MIT
    poppler      GPL-2.0  (separate binary, invoked as a subprocess — not linked,
                           so no source obligation on our code. Flag to Jordan.)

Mechanism, and why the result is permanent:
    Each page is rasterised to a pixel grid. There is no text layer left in the
    output, so a covered region cannot be selected, copied or extracted — the
    original pixel values are overwritten in memory before the page is saved.
    This is a different mechanism to apply_redactions() but the same guarantee.

Fail-loud, per the client position: every page carries a confidence signal and
anything uncertain is surfaced in the run report by page number. A flagged
uncertainty is acceptable; a silent miss is not.

Usage:
    python3 redact_spec.py input.pdf --out-dir ./out [--config redact_config.json]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pytesseract
from pytesseract import Output
from PIL import Image, ImageDraw
from pdf2image import convert_from_path

import claude_detect
from claude_detect import ClaudeUnavailable

# --------------------------------------------------------------------------
# Detectors for structured data. These are the only regex rules in the module;
# item codes are deliberately NOT regex-matched, they are read positionally.
# --------------------------------------------------------------------------

RE_EMAIL = re.compile(r"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", re.I)

RE_PHONE = re.compile(
    r"""(?x)
    (?:\+?\d{1,2}[\s.\-]?)?      # optional country code
    (?:\(\d{3}\)|\d{3})          # area code, bracketed or bare
    [\s.\-]?\d{3}[\s.\-]?\d{4}   # local
    """
)

# Street suffixes and unit markers. Deliberately broad: an address anywhere on
# the page is removed regardless of whose it is, so a missed suffix is a leak.
_STREET_SUFFIX = (
    r"ST|STREET|AVE|AVENUE|BLVD|BOULEVARD|RD|ROAD|DR|DRIVE|LN|LANE|WAY|CT|COURT|"
    r"PL|PLACE|PKWY|PARKWAY|HWY|HIGHWAY|TER|TERRACE|CIR|CIRCLE|SQ|SQUARE|"
    r"TRL|TRAIL|LOOP|LOOP|LN|ALLEY|LNDG|CRES|CRESCENT|RUE|CHEMIN|AV"
)

# "950 W Mesquite Blvd", "329 West 18th Street Suite 600", "1030 EDGEBROOK LANE"
RE_STREET = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?|NORTH|SOUTH|EAST|WEST)?\s*"
    r"[A-Z0-9'\-\.]+(?:\s+[A-Z0-9'\-\.]+){0,4}\s+"
    r"(?:" + _STREET_SUFFIX + r")\b\.?"
    r"(?:\s*,?\s*(?:STE|SUITE|UNIT|APT|FL|FLOOR|#)\s*[A-Z0-9\-]+)?",
    re.I,
)

# "Mesquite, NV 89027" / "GLENCOE, IL 60022" / "Chicago, IL 60616"
#
# Two-letter state codes are ordinary English words - OR, ON, IN, DE, ME, HI,
# OK, LA, PA, MA, MI, MO, CA, VA, WA. Matching a bare code shredded legitimate
# text ("HARDWIRED OR", "PLUG IN", "BY GC - ON"). So BOTH anchors are now
# mandatory: a comma before the code AND a postal code after it.
RE_CITY_STATE_ZIP = re.compile(
    r"\b[A-Z][A-Za-z\-\.' ]{2,28},\s*"
    r"(?:A[LKZR]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHJMVY]|"
    r"O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY]|"
    r"AB|BC|MB|NB|NL|NS|NT|NU|ON|PE|QC|SK|YT)\b"
    r"[\s,]*(?:\d{5}(?:-\d{4})?|[A-Z]\d[A-Z]\s?\d[A-Z]\d)",
    re.I,
)

# Postal codes only when explicitly labelled, or Canadian format which is
# distinctive enough to stand alone. A bare 5-digit run is far more likely to be
# a job number or a quantity than a ZIP.
RE_POSTAL = re.compile(
    r"(?:\b(?:ZIP|POSTAL(?:\s+CODE)?|POST\s*CODE)\b[:\s]*\d{5}(?:-\d{4})?)"
    r"|\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b",
    re.I,
)

RE_URL = re.compile(
    r"(?:https?://|www\.)[A-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+"
    r"|\b[A-Z0-9\-]+\.(?:COM|NET|ORG|CO|IO|BIZ)\b",
    re.I,
)

TERM_KINDS = {
    "design_firms": ("DESIGN_FIRM", "highest"),
    "manufacturers": ("MANUFACTURER", "high"),
    "extra_terms": ("EXTRA_TERM", "high"),
}


# --------------------------------------------------------------------------


@dataclass
class Hit:
    """One region marked for removal."""
    kind: str
    priority: str
    text: str
    bbox: tuple[int, int, int, int]      # left, top, right, bottom
    confidence: float
    page: int
    detector: str

    def as_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


@dataclass
class PageReport:
    page: int
    width: int
    height: int
    word_count: int
    hits: list[Hit] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    mean_confidence: float = 0.0
    claude_ran: bool = False
    claude_entities: list = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)


def _norm(s: str) -> str:
    """Uppercase, strip punctuation that OCR scatters, collapse whitespace."""
    s = s.upper()
    s = re.sub(r"[^A-Z0-9@.&+\-/ ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _fuzzy(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


class SpecRedactor:
    def __init__(self, config: dict[str, Any]):
        self.cfg = config
        self.keep = [_norm(k) for k in config.get("keep_terms", [])]
        self.pad = int(config.get("box_padding_px", 4))
        self.low_conf = float(config.get("low_confidence_threshold", 55))
        self.fuzzy_ratio = float(config.get("fuzzy_ratio", 0.86))

        # Longest phrases first, so "SIMS PATRICK STUDIO" wins over "SIMS PATRICK".
        self.terms: list[tuple[str, str, str]] = []
        for cfg_key, (kind, priority) in TERM_KINDS.items():
            for term in config.get(cfg_key, []):
                self.terms.append((_norm(term), kind, priority))
        self.terms.sort(key=lambda t: -len(t[0]))

        self.rep_labels = [_norm(l) for l in config.get("rep_name_labels", [])]

        self.use_claude = bool(config.get("use_claude", True))
        self.claude_model = config.get("claude_model", claude_detect.DEFAULT_MODEL)
        # Supplied per-request by n8n when the container has no key in env.
        self.claude_api_key = config.get("_api_key") or None

    # ---------------- keep-list guard ----------------

    def _protected(self, text: str) -> bool:
        """
        Keep list protects project and venue NAMES only. Addresses are excluded
        by client instruction - any address is removed regardless of owner - so
        the address passes never consult this guard.
        """
        n = _norm(text)
        if not n:
            return False
        return any(k and k in n for k in self.keep)

    # ---------------- OCR ----------------

    def _ocr(self, img: Image.Image) -> dict[str, list]:
        return pytesseract.image_to_data(img, output_type=Output.DICT)

    @staticmethod
    def _lines(data: dict[str, list]) -> dict[tuple, list[int]]:
        """Group word indices into OCR lines, preserving reading order."""
        lines: dict[tuple, list[int]] = {}
        for i, txt in enumerate(data["text"]):
            if not txt or not txt.strip():
                continue
            key = (
                data["page_num"][i],
                data["block_num"][i],
                data["par_num"][i],
                data["line_num"][i],
            )
            lines.setdefault(key, []).append(i)
        return lines

    @staticmethod
    def _bbox(data: dict[str, list], idxs: list[int]) -> tuple[int, int, int, int]:
        l = min(data["left"][i] for i in idxs)
        t = min(data["top"][i] for i in idxs)
        r = max(data["left"][i] + data["width"][i] for i in idxs)
        b = max(data["top"][i] + data["height"][i] for i in idxs)
        return (l, t, r, b)

    @staticmethod
    def _conf(data: dict[str, list], idxs: list[int]) -> float:
        vals = [float(data["conf"][i]) for i in idxs if float(data["conf"][i]) >= 0]
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    # ---------------- detection passes ----------------

    def _match_phrases(self, data, idxs, page) -> list[Hit]:
        """Sliding window over a line to catch multi-word firm/brand names."""
        hits: list[Hit] = []
        words = [_norm(data["text"][i]) for i in idxs]
        consumed: set[int] = set()

        for term, kind, priority in self.terms:
            base = len(term.split())
            # Flex the window: OCR inserts and merges tokens. A logo wordmark
            # like ANDERSON / MILLER, LTD reads as four tokens because the
            # diagonal rule scans as an 'f', so a fixed-width window never
            # matches the two-word term.
            for span in (base, base + 1, base + 2, max(1, base - 1)):
                for start in range(max(0, len(idxs) - span + 1)):
                    window = list(range(start, min(start + span, len(words))))
                    if not window or consumed & set(window):
                        continue
                    candidate = " ".join(words[j] for j in window).strip()
                    if not candidate:
                        continue
                    if candidate == term or _fuzzy(candidate, term) >= self.fuzzy_ratio:
                        picked = [idxs[j] for j in window]
                        raw = " ".join(data["text"][i] for i in picked)
                        if self._protected(raw):
                            continue
                        hits.append(Hit(
                            kind=kind, priority=priority, text=raw,
                            bbox=self._bbox(data, picked),
                            confidence=self._conf(data, picked),
                            page=page, detector="phrase",
                        ))
                        consumed |= set(window)
        return hits

    def _match_patterns(self, data, idxs, page) -> list[Hit]:
        """Email, phone and website references. Phones can span words."""
        hits: list[Hit] = []
        line_text = " ".join(data["text"][i] for i in idxs)

        for rx, kind, priority in (
            (RE_EMAIL, "EMAIL", "high"),
            (RE_URL, "SOURCE_WEBSITE", "medium"),
        ):
            for m in rx.finditer(line_text):
                picked = [i for i in idxs if _norm(data["text"][i])
                          and _norm(data["text"][i]) in _norm(m.group(0))]
                if not picked:
                    continue
                hits.append(Hit(
                    kind=kind, priority=priority, text=m.group(0),
                    bbox=self._bbox(data, picked),
                    confidence=self._conf(data, picked),
                    page=page, detector="regex",
                ))

        # Phone numbers frequently split across OCR words, so scan windows.
        for span in (1, 2, 3, 4):
            for start in range(len(idxs) - span + 1):
                picked = idxs[start:start + span]
                joined = " ".join(data["text"][i] for i in picked)
                digits = re.sub(r"\D", "", joined)
                if not (10 <= len(digits) <= 13):
                    continue
                if RE_PHONE.search(joined):
                    hits.append(Hit(
                        kind="PHONE", priority="high", text=joined,
                        bbox=self._bbox(data, picked),
                        confidence=self._conf(data, picked),
                        page=page, detector="regex",
                    ))
                    break
        return hits

    def _match_rep_names(self, data, idxs, page) -> list[Hit]:
        """
        A label like REP: or ATTN: - remove the rest of the line.

        The colon is mandatory, for the same reason as _match_label_value: these
        words appear constantly in ordinary prose. "submit finish samples to
        designer for review" is an instruction the factory needs, not a contact
        field, and eating it makes the package useless.
        """
        hits: list[Hit] = []
        words = [_norm(data["text"][i]) for i in idxs]
        for pos, w in enumerate(words):
            stripped = w.rstrip(":.")
            if stripped not in self.rep_labels:
                continue

            raw_tok = data["text"][idxs[pos]]
            has_colon = ":" in raw_tok or (
                pos + 1 < len(idxs) and data["text"][idxs[pos + 1]].strip() == ":"
            )
            if not has_colon:
                continue
            if pos + 1 >= len(idxs):
                continue

            picked = idxs[pos:]
            raw = " ".join(data["text"][i] for i in picked)
            if self._protected(raw):
                continue
            hits.append(Hit(
                kind="REP_NAME", priority="high", text=raw,
                bbox=self._bbox(data, picked),
                confidence=self._conf(data, picked),
                page=page, detector="label_anchor",
            ))
            break
        return hits

    def _match_addresses(self, data, lines, page) -> list[Hit]:
        """
        Client instruction supersedes the original keep list: ANY address is
        removed, whoever it belongs to. So this pass is label-independent and
        the keep-list guard does not apply to it - a project address is still
        an address.
        """
        hits: list[Hit] = []
        for idxs in lines.values():
            line_text = " ".join(data["text"][i] for i in idxs)
            if not line_text.strip():
                continue

            for rx, why in (
                (RE_STREET, "street"),
                (RE_CITY_STATE_ZIP, "city_state_zip"),
                (RE_POSTAL, "postal"),
            ):
                for m in rx.finditer(line_text):
                    frag = _norm(m.group(0))
                    if not frag:
                        continue
                    picked = [
                        i for i in idxs
                        if _norm(data["text"][i]) and _norm(data["text"][i]) in frag
                    ]
                    if not picked:
                        continue
                    hits.append(Hit(
                        kind="ADDRESS", priority="high", text=m.group(0),
                        bbox=self._bbox(data, picked),
                        confidence=self._conf(data, picked),
                        page=page, detector=f"address_{why}",
                    ))
        return hits

    def _match_address_block(self, data, page) -> list[Hit]:
        """
        An ADDRESS: label whose value wraps across rows. Two complications in
        real forms: the label is often bottom-aligned with its LAST value row,
        so the value starts above it; and an adjacent field (PROJECT NAME:) sits
        in the same value column and must not be swallowed.

        Solution: assign each value row to whichever field label is vertically
        nearest, then take only the rows that belong to ADDRESS.
        """
        hits: list[Hit] = []
        n = len(data["text"])

        def is_label(idx: int) -> bool:
            tok = data["text"][idx]
            if ":" in tok:
                return True
            nxt = data["text"][idx + 1].strip() if idx + 1 < n else ""
            return nxt == ":"

        # Every field label on the page, with its vertical centre and right edge.
        labels = []
        for i in range(n):
            if not data["text"][i].strip() or not is_label(i):
                continue
            labels.append({
                "i": i,
                "name": _norm(data["text"][i]).rstrip(":."),
                "mid": data["top"][i] + data["height"][i] / 2,
                "right": data["left"][i] + data["width"][i],
                "h": max(1, data["height"][i]),
            })
        if not labels:
            return hits

        for lab in labels:
            if lab["name"] != "ADDRESS":
                continue

            claimed = []
            for j in range(n):
                if not data["text"][j].strip() or j == lab["i"]:
                    continue
                if data["left"][j] <= lab["right"]:
                    continue
                j_mid = data["top"][j] + data["height"][j] / 2
                if abs(j_mid - lab["mid"]) > lab["h"] * 3.0:
                    continue
                # Nearest-label wins, so PROJECT NAME keeps its own rows.
                nearest = min(labels, key=lambda L: abs(j_mid - L["mid"]))
                if nearest["i"] == lab["i"]:
                    claimed.append(j)

            if not claimed:
                continue
            hits.append(Hit(
                kind="ADDRESS", priority="high",
                text="ADDRESS: " + " ".join(data["text"][j] for j in claimed),
                bbox=self._bbox(data, claimed),
                confidence=self._conf(data, claimed),
                page=page, detector="address_block",
            ))
        return hits

    def _match_rotated(self, img: Image.Image, page: int) -> list[Hit]:
        """
        Tesseract reads horizontally only. CAD title blocks set the firm name and
        address vertically, which is why they survive the normal pass. Rotate the
        page 90 degrees, OCR again, then map coordinates back to the original
        frame. Deterministic, no API call, and it closes the documented
        vertical-text-in-title-block failure mode.
        """
        hits: list[Hit] = []
        W, H = img.size
        rot = img.rotate(-90, expand=True)   # vertical text becomes horizontal
        rdata = self._ocr(rot)
        rlines = self._lines(rdata)

        for idxs in rlines.values():
            found = (self._match_phrases(rdata, idxs, page)
                     + self._match_patterns(rdata, idxs, page))
            for hit in found:
                # rotate(-90, expand) maps (x,y) -> (y, W - x). Invert it.
                l, t, r, b = hit.bbox
                nl, nt = W - b, l
                nr, nb = W - t, r
                hits.append(Hit(
                    kind=hit.kind, priority=hit.priority, text=hit.text,
                    bbox=(int(min(nl, nr)), int(min(nt, nb)),
                          int(max(nl, nr)), int(max(nt, nb))),
                    confidence=hit.confidence, page=page,
                    detector=hit.detector + "_rotated",
                ))
        return hits

    # Fields whose VALUE must be removed when the label is present. Real specs
    # are two-column: the label is right-aligned in one column and the value
    # starts a new OCR line in the next, so same-line matching finds nothing.
    #
    # Every entry requires a trailing colon at match time. Without that,
    # "Manufacturer to provide installation instructions" reads as a field and
    # the factory's own instructions get painted over.
    VALUE_LABELS = {
        "MANUFACTURER": ("MANUFACTURER", "high"),
        "REPRESENTATIVE": ("MANUFACTURER", "high"),
        "REP": ("REP_NAME", "high"),
        "CONTACT": ("REP_NAME", "high"),
        "ATTN": ("REP_NAME", "high"),
        "SPECIFIED BY": ("REP_NAME", "high"),
        "PREPARED BY": ("REP_NAME", "high"),
        "DESIGNER": ("DESIGN_FIRM", "highest"),
        "DESIGN FIRM": ("DESIGN_FIRM", "highest"),
        "EMAIL": ("EMAIL", "high"),
        "E-MAIL": ("EMAIL", "high"),
        "PHONE": ("PHONE", "high"),
        "TEL": ("PHONE", "high"),
        "FAX": ("PHONE", "high"),
        "ADDRESS": ("ADDRESS", "high"),
    }

    def _match_label_value(self, data, page) -> list[Hit]:
        """
        Find a field label anywhere on the page, then remove every word sitting
        to its right within the same horizontal band, regardless of OCR line
        grouping. This is what catches two-column spec layouts.
        """
        hits: list[Hit] = []
        n = len(data["text"])

        for i in range(n):
            raw_tok = data["text"][i]
            w = _norm(raw_tok).rstrip(":.")
            if not w:
                continue

            # A field label carries a colon: "MANUFACTURER: SONNEMAN LIGHTING".
            # Prose does not: "Manufacturer to provide installation instructions".
            # Without this check the rule destroys legitimate factory notes,
            # which is worse than a miss - the package stops being usable.
            def _has_colon(tok: str, idx: int) -> bool:
                if ":" in tok:
                    return True
                # OCR sometimes splits the colon into its own token
                nxt_raw = data["text"][idx + 1] if idx + 1 < n else ""
                return nxt_raw.strip() in {":", ":-"}

            label, meta = None, None
            if w in self.VALUE_LABELS and _has_colon(raw_tok, i):
                label, meta = w, self.VALUE_LABELS[w]
            else:
                # two-word labels, e.g. SPECIFIED BY:
                nxt_raw = data["text"][i + 1] if i + 1 < n else ""
                nxt = _norm(nxt_raw).rstrip(":.")
                combo = f"{w} {nxt}".strip()
                if combo in self.VALUE_LABELS and _has_colon(nxt_raw, i + 1):
                    label, meta = combo, self.VALUE_LABELS[combo]

            if not label:
                continue

            kind, priority = meta
            l_top = data["top"][i]
            l_bot = data["top"][i] + data["height"][i]
            l_right = data["left"][i] + data["width"][i]
            l_h = max(1, data["height"][i])

            # Words on the same visual row: vertical overlap with the label.
            row = []
            for j in range(n):
                if j == i or not data["text"][j].strip():
                    continue
                j_top, j_bot = data["top"][j], data["top"][j] + data["height"][j]
                if min(l_bot, j_bot) - max(l_top, j_top) < l_h * 0.4:
                    continue
                if data["left"][j] <= l_right:
                    continue
                row.append(j)

            if not row:
                continue

            row.sort(key=lambda j: data["left"][j])
            raw = " ".join(data["text"][j] for j in row)

            # Never eat a protected value that happens to follow a label.
            if self._protected(raw):
                continue

            hits.append(Hit(
                kind=kind, priority=priority, text=f"{label}: {raw}",
                bbox=self._bbox(data, row),
                confidence=self._conf(data, row),
                page=page, detector="label_value",
            ))
        return hits

    def _match_footer(self, data, lines, page, height) -> list[Hit]:
        """
        Geometric rule, not a term list: the footer block carries origin details
        and appears in a different place on every spec, so position is the only
        reliable signal. Keep-list terms in the band are spared.
        """
        min_words = int(self.cfg.get("footer_min_words", 2))
        hits: list[Hit] = []

        # Portrait pages carry origin details in a bottom footer. Landscape CAD
        # sheets carry them in a right-hand title block, set vertically. Using a
        # bottom band on a landscape page covers drawing labels and misses the
        # firm entirely, so the band follows the page orientation.
        width = max(self._bbox(data, i)[2] for i in lines.values()) if lines else 0
        landscape = width > height
        if landscape:
            band_left = width * float(self.cfg.get("titleblock_band_pct", 0.88))
            band_top = None
        else:
            band_top = height * float(self.cfg.get("footer_band_pct", 0.90))
            band_left = None

        for idxs in lines.values():
            bbox = self._bbox(data, idxs)
            if landscape:
                if bbox[0] < band_left:
                    continue
            elif bbox[1] < band_top:
                continue
            if len(idxs) < min_words:
                continue
            raw = " ".join(data["text"][i] for i in idxs)
            if self._protected(raw):
                continue
            hits.append(Hit(
                kind="TITLE_BLOCK" if landscape else "FOOTER_BLOCK",
                priority="high", text=raw,
                bbox=bbox, confidence=self._conf(data, idxs),
                page=page, detector="geometric",
            ))
        return hits

    # ---------------- per-page orchestration ----------------

    def process_page(self, img: Image.Image, page_no: int) -> tuple[Image.Image, PageReport]:
        data = self._ocr(img)
        lines = self._lines(data)
        w, h = img.size

        report = PageReport(
            page=page_no, width=w, height=h,
            word_count=sum(1 for t in data["text"] if t and t.strip()),
        )

        all_hits: list[Hit] = []
        for idxs in lines.values():
            all_hits += self._match_phrases(data, idxs, page_no)
            all_hits += self._match_patterns(data, idxs, page_no)
            all_hits += self._match_rep_names(data, idxs, page_no)
        all_hits += self._match_label_value(data, page_no)
        all_hits += self._match_addresses(data, lines, page_no)
        all_hits += self._match_address_block(data, page_no)
        if self.cfg.get("rotated_pass", True) and w > h:
            all_hits += self._match_rotated(img, page_no)
        all_hits += self._match_footer(data, lines, page_no, h)

        # ---- semantic pass: catches entities absent from the config list ----
        if self.use_claude:
            page_text = " ".join(t for t in data["text"] if t and t.strip())
            needs_vision = report.word_count < 12
            try:
                if needs_vision:
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, "PNG")
                    entities = claude_detect.detect_from_image(
                        buf.getvalue(), self.claude_model, self.claude_api_key)
                    report.flags.append(
                        "CLAUDE_VISION_USED — page had little extractable text, so "
                        "the vision path read it instead. Verify the result."
                    )
                else:
                    entities = claude_detect.detect_from_text(
                        page_text, self.claude_model, self.claude_api_key)

                report.claude_ran = True
                report.claude_entities = entities

                # Claude's keep list joins the guard, so it protects project
                # names and hotel addresses it recognises but config does not.
                extra_keep = [_norm(k) for k in claude_detect.to_keep_terms(entities)]
                saved_keep = self.keep
                self.keep = self.keep + [k for k in extra_keep if k]
                try:
                    all_hits += self._match_claude_terms(
                        data, lines, page_no, claude_detect.to_remove_terms(entities)
                    )
                finally:
                    self.keep = saved_keep

            except ClaudeUnavailable as exc:
                report.claude_ran = False
                report.flags.append(
                    f"CLAUDE_PASS_FAILED — {exc} Config-list detection only on this "
                    "page; any design firm not in the list was NOT removed."
                )
        else:
            report.flags.append(
                "CLAUDE_PASS_DISABLED — config-list detection only. Unknown design "
                "firms will pass through undetected."
            )

        # Design firm names appear as LOGO GRAPHICS in page headers. Even when
        # OCR reads the wordmark, a tight box can leave the logo mark visible.
        # If a firm is identified anywhere, cover the whole header band.
        if self.cfg.get("redact_header_band", True) and any(
            x.kind == "DESIGN_FIRM" for x in all_hits
        ):
            band = float(self.cfg.get("header_band_pct", 0.07))
            all_hits.append(Hit(
                kind="HEADER_BAND", priority="highest",
                text="header band (design firm logo region)",
                bbox=(0, 0, w, int(h * band)),
                confidence=100.0, page=page_no, detector="geometric_band",
            ))

        all_hits = self._dedupe(all_hits)
        report.hits = all_hits
        report.mean_confidence = self._page_conf(data)

        # ---- fail-loud signals ----
        if report.word_count == 0:
            report.flags.append(
                "NO_TEXT_FOUND — page is likely a pure drawing or a poor scan. "
                "Route to Claude Vision fallback; nothing was redacted here."
            )
        elif report.word_count < 12:
            report.flags.append(
                f"SPARSE_TEXT ({report.word_count} words) — OCR may have failed "
                "on a drawing-heavy page. Manual check advised."
            )
        if report.mean_confidence and report.mean_confidence < self.low_conf:
            report.flags.append(
                f"LOW_PAGE_CONFIDENCE (mean {report.mean_confidence}) — scan quality "
                "is poor, misses are plausible."
            )
        for hit in all_hits:
            if hit.detector == "claude:UNLOCATABLE":
                report.flags.append(
                    f"UNLOCATABLE_{hit.kind} — Claude identified {hit.text!r} on this "
                    "page but OCR could not place it, so it was NOT covered. "
                    "MANUAL REDACTION REQUIRED."
                )
                continue
            if hit.confidence < self.low_conf:
                report.flags.append(
                    f"LOW_CONFIDENCE_HIT {hit.kind} conf={hit.confidence} "
                    f"text={hit.text!r} — covered, but verify the region."
                )
        if not any(h.kind == "DESIGN_FIRM" for h in all_hits) and report.word_count > 12:
            report.flags.append(
                "NO_DESIGN_FIRM_FOUND — highest-priority item absent. Either this "
                "page genuinely has none, or the name is not in config, or it sits "
                "in vertical text inside a title block. Verify manually."
            )

        redacted = self._composite(img, all_hits)
        return redacted, report

    @staticmethod
    def _page_conf(data) -> float:
        vals = [float(c) for c in data["conf"] if float(c) >= 0]
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    @staticmethod
    def _dedupe(hits: list[Hit]) -> list[Hit]:
        """Drop boxes fully contained in a higher-priority box."""
        order = {"highest": 0, "high": 1, "medium": 2}
        hits = sorted(hits, key=lambda x: (order.get(x.priority, 3),
                                           -(x.bbox[2] - x.bbox[0])))
        kept: list[Hit] = []
        for h in hits:
            l, t, r, b = h.bbox
            if r <= l or b <= t:
                kept.append(h)
                continue
            if any(l >= k.bbox[0] and t >= k.bbox[1]
                   and r <= k.bbox[2] and b <= k.bbox[3] for k in kept):
                continue
            kept.append(h)
        return kept

    def _composite(self, img: Image.Image, hits: list[Hit]) -> Image.Image:
        """
        Pillow does the covering. It knows nothing about what it covers — it is
        handed coordinates and a colour. Because the page is already pixels, the
        original values are overwritten and cannot be recovered.
        """
        out = img.convert("RGB").copy()
        draw = ImageDraw.Draw(out)
        p = self.pad
        for h in hits:
            l, t, r, b = h.bbox
            if r <= l or b <= t:
                continue  # unlocatable Claude hit - reported, cannot be painted
            draw.rectangle(
                [max(0, l - p), max(0, t - p),
                 min(out.width, r + p), min(out.height, b + p)],
                fill=(0, 0, 0),
            )
        return out


# --------------------------------------------------------------------------


def verify_no_text_layer(pdf_path: Path) -> dict[str, Any]:
    """
    Adversarial check. Extract text from the output with an independent tool.
    A rasterised page should yield nothing; any characters mean the page was
    not flattened and the redaction is an overlay only.
    """
    import subprocess
    try:
        res = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True, text=True, timeout=60,
        )
        extracted = (res.stdout or "").strip()
        return {
            "extractable_chars": len(extracted),
            "verdict": "PASS — no recoverable text layer" if len(extracted) == 0
                       else "FAIL — text is still extractable, output is not flattened",
            "sample": extracted[:200],
        }
    except FileNotFoundError:
        return {"verdict": "SKIPPED — pdftotext not installed"}
    except Exception as exc:  # noqa: BLE001
        return {"verdict": f"ERROR — {exc}"}


def run(pdf: Path, out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(cfg.get("render_dpi", 200))

    print(f"Rasterising {pdf.name} at {dpi} dpi …", file=sys.stderr)
    pages = convert_from_path(str(pdf), dpi=dpi)

    redactor = SpecRedactor(cfg)
    out_pages: list[Image.Image] = []
    reports: list[PageReport] = []

    for n, img in enumerate(pages, start=1):
        print(f"  page {n}/{len(pages)} …", file=sys.stderr)
        red, rep = redactor.process_page(img, n)
        out_pages.append(red)
        reports.append(rep)

    # Downscale for the factory email, then save as one PDF.
    out_dpi = int(cfg.get("output_dpi", 150))
    quality = int(cfg.get("jpeg_quality", 72))
    scale = out_dpi / dpi
    if scale < 1.0:
        out_pages = [
            p.resize((max(1, int(p.width * scale)), max(1, int(p.height * scale))),
                     Image.LANCZOS)
            for p in out_pages
        ]

    out_pdf = out_dir / f"{pdf.stem}_REDACTED.pdf"
    out_pages[0].save(
        out_pdf, "PDF", save_all=True, append_images=out_pages[1:],
        resolution=out_dpi, quality=quality, optimize=True,
    )

    for n, p in enumerate(out_pages, start=1):
        p.save(out_dir / f"page_{n:03d}_redacted.png")

    total_hits = sum(len(r.hits) for r in reports)
    by_kind: dict[str, int] = {}
    for r in reports:
        for h in r.hits:
            by_kind[h.kind] = by_kind.get(h.kind, 0) + 1

    summary = {
        "source": pdf.name,
        "output_pdf": str(out_pdf),
        "pages": len(reports),
        "render_dpi": dpi,
        "output_dpi": out_dpi,
        "input_bytes": pdf.stat().st_size,
        "output_bytes": out_pdf.stat().st_size,
        "size_ratio": round(out_pdf.stat().st_size / max(1, pdf.stat().st_size), 2),
        "regions_removed": total_hits,
        "removed_by_kind": by_kind,
        "pages_needing_review": [r.page for r in reports if r.needs_review],
        "permanence_check": verify_no_text_layer(out_pdf),
        "page_reports": [
            {
                "page": r.page,
                "words": r.word_count,
                "mean_confidence": r.mean_confidence,
                "regions_removed": len([h for h in r.hits if h.detector != "claude:UNLOCATABLE"]),
                "claude_ran": r.claude_ran,
                "claude_entity_count": len(r.claude_entities),
                "unlocatable": [h.as_row() for h in r.hits if h.detector == "claude:UNLOCATABLE"],
                "hits": [h.as_row() for h in r.hits],
                "flags": r.flags,
            }
            for r in reports
        ],
    }

    (out_dir / f"{pdf.stem}_run_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Bloom RFQ spec redaction (pytesseract + Pillow)")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("./redacted_out"))
    ap.add_argument("--config", type=Path, default=Path("redact_config.json"))
    args = ap.parse_args()

    if not args.pdf.exists():
        print(f"No such file: {args.pdf}", file=sys.stderr)
        return 2

    cfg = json.loads(args.config.read_text()) if args.config.exists() else {}
    if not args.config.exists():
        print(f"WARNING: {args.config} not found, running with defaults — "
              "no firm or brand terms loaded.", file=sys.stderr)

    summary = run(args.pdf, args.out_dir, cfg)

    print("\n" + "=" * 68)
    print(f"  {summary['source']}  →  {Path(summary['output_pdf']).name}")
    print("=" * 68)
    print(f"  pages                {summary['pages']}")
    print(f"  regions removed      {summary['regions_removed']}  {summary['removed_by_kind']}")
    print(f"  size                 {summary['input_bytes']:,} → "
          f"{summary['output_bytes']:,} bytes  (x{summary['size_ratio']})")
    print(f"  permanence           {summary['permanence_check']['verdict']}")
    review = summary["pages_needing_review"]
    print(f"  pages for review     {review if review else 'none'}")
    if review:
        print("-" * 68)
        for pr in summary["page_reports"]:
            for f in pr["flags"]:
                print(f"  p{pr['page']}: {f}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
