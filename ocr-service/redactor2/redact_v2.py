#!/usr/bin/env python3
"""
redact_v2.py — Bloom RFQ redaction by TEXT REMOVAL.

Replaces the raster + black-box approach. Every failure found in testing was a
coordinate error: boxes landing above, below or beside their target, crossing
table cells, destroying descriptions while the sensitive text survived. This
approach uses no coordinates for text, so that entire class cannot occur.

How it works:
    1. pdfplumber reads the page's own text layer (born-digital specs have one)
    2. Claude classifies the entities on that page - strings, never positions
    3. config terms and regex cover the deterministic cases
    4. pikepdf deletes the matching characters from the content stream
    5. logo images are blanked as whole XObjects
    6. the output is re-read and every target re-checked

Licences: pikepdf MPL-2.0, pdfplumber MIT, pypdf BSD. No AGPL.
pikepdf's MPL is file-level weak copyleft - compatible with a full source
delivery obligation, but clear it with Jordan before shipping.

Usage:
    python3 redact_v2.py input.pdf --out-dir ./out [--config redact_config.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber
import pikepdf
from pikepdf import Name, Page, Stream, String

import claude_detect
from claude_detect import ClaudeUnavailable

SHOW_TEXT = {"Tj", "TJ", "'", '"'}

# --- structured detectors -------------------------------------------------

RE_EMAIL = re.compile(r"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", re.I)

RE_PHONE = re.compile(
    r"(?:\+?\d{1,2}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}"
)

RE_URL = re.compile(
    r"(?:https?://|www\.)[A-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+"
    r"|\b[A-Z0-9\-]{3,}\.(?:COM|NET|ORG|CO|IO|BIZ)\b",
    re.I,
)

_SUFFIX = (r"ST|STREET|AVE|AVENUE|BLVD|BOULEVARD|RD|ROAD|DR|DRIVE|LN|LANE|WAY|"
           r"CT|COURT|PL|PLACE|PKWY|PARKWAY|HWY|HIGHWAY|TER|TERRACE|CIR|CIRCLE|"
           r"SQ|SQUARE|TRL|TRAIL|LOOP|RUE|CHEMIN")

RE_STREET = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?|NORTH|SOUTH|EAST|WEST)?\s*"
    r"[A-Z0-9'\-\.]+(?:\s+[A-Z0-9'\-\.]+){0,4}\s+(?:" + _SUFFIX + r")\b\.?"
    r"(?:\s*,?\s*(?:STE|SUITE|UNIT|APT|FL|FLOOR|#)\s*[A-Z0-9\-]+)?",
    re.I,
)

_STATE = (r"A[LKZR]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|"
          r"N[CDEHJMVY]|O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY]|"
          r"AB|BC|MB|NB|NL|NS|NT|NU|ON|PE|QC|SK|YT")

# City, state, postcode. Case-insensitive, because footers print lowercase
# ("chicago, il 60616"). The postcode anchors it, so ambiguity is not a risk.
RE_CITY_STATE_ZIP = re.compile(
    r"\b[A-Z][A-Za-z\-\.' ]{2,28},\s*(?:" + _STATE + r")\b"
    r"[\s,]*(?:\d{5}(?:-\d{4})?|[A-Z]\d[A-Z]\s?\d[A-Z]\d)",
    re.I,
)

# City + state with NO postcode, e.g. "ORLANDO, FL".
#
# Deliberately case-SENSITIVE on the state code. Two-letter codes are ordinary
# English words - OR, IN, ON, ME, HI, OK, LA, PA, DE, MA, CA, VA, WA - and a
# case-insensitive match here shredded real content ("HARDWIRED OR PLUG-IN",
# "BY GC - ON WALL", "coordinate all details, in writing"). Requiring the code
# in capitals, preceded by a comma and a capitalised place name, keeps the
# genuine cases and rejects prose. Lowercase footers are still caught by the
# postcode pattern above.
RE_CITY_STATE_BARE = re.compile(
    r"\b[A-Z][A-Za-z\-\.']{1,20}(?:[ ][A-Z][A-Za-z\-\.']{1,20}){0,3},\s*"
    r"(?:" + _STATE + r")\b(?![A-Za-z])"
)

REGEX_RULES = [
    (RE_EMAIL, "EMAIL", "high"),
    (RE_PHONE, "PHONE", "high"),
    (RE_URL, "WEBSITE", "medium"),
    (RE_STREET, "ADDRESS", "high"),
    (RE_CITY_STATE_ZIP, "ADDRESS", "high"),
    (RE_CITY_STATE_BARE, "ADDRESS", "high"),
]

# Values removed when their label is present. The colon is mandatory:
# "MANUFACTURER:" is a field, "Manufacturer to provide..." is a sentence.
VALUE_LABELS = {
    "MANUFACTURER": ("MANUFACTURER", "high"),
    "REPRESENTATIVE": ("MANUFACTURER", "high"),
    "VENDOR": ("MANUFACTURER", "high"),
    "REP": ("REP_NAME", "high"),
    "CONTACT": ("REP_NAME", "high"),
    "ATTN": ("REP_NAME", "high"),
    "SPECIFIED BY": ("REP_NAME", "high"),
    "PREPARED BY": ("REP_NAME", "high"),
    "DESIGNER": ("DESIGN_FIRM", "highest"),
    "EMAIL": ("EMAIL", "high"),
    "E-MAIL": ("EMAIL", "high"),
    "PHONE": ("PHONE", "high"),
    "TEL": ("PHONE", "high"),
    "FAX": ("PHONE", "high"),
    "ADDRESS": ("ADDRESS", "high"),
}


@dataclass
class Target:
    """A string to remove from this page."""
    text: str
    kind: str
    priority: str
    source: str          # config | regex | label | claude
    confidence: str = "high"


@dataclass
class PageReport:
    page: int
    chars: int = 0
    targets: list[Target] = field(default_factory=list)
    removed: dict[str, int] = field(default_factory=dict)
    unremoved: list[str] = field(default_factory=list)
    images_blanked: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    claude_ran: bool = False


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.upper()).strip()


def _protected(text: str, keep_terms: list[str]) -> bool:
    n = _norm(text)
    return any(k and k in n for k in keep_terms)


class SpecRedactor:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.keep = [_norm(k) for k in cfg.get("keep_terms", [])]
        self.use_claude = bool(cfg.get("use_claude", True))
        self.claude_model = cfg.get("claude_model", claude_detect.DEFAULT_MODEL)
        self.api_key = cfg.get("_api_key") or None

        self.config_terms: list[tuple[str, str, str]] = []
        for key, (kind, pri) in (("design_firms", ("DESIGN_FIRM", "highest")),
                                 ("manufacturers", ("MANUFACTURER", "high")),
                                 ("extra_terms", ("EXTRA_TERM", "high"))):
            for t in cfg.get(key, []):
                if t.strip():
                    self.config_terms.append((t.strip(), kind, pri))

    # ---------------- target discovery, per page ----------------

    def _from_config(self, text: str) -> list[Target]:
        out = []
        up = text.upper()
        for term, kind, pri in self.config_terms:
            if term.upper() in up:
                out.append(Target(term, kind, pri, "config"))
        return out

    def _trim_keep(self, frag: str) -> str:
        """
        An address match can swallow a protected name in front of it:
        "HYATT REGENCY ORLANDO, FL" is a single regex hit, but HYATT REGENCY is
        the project and must survive. Cut everything up to and including the
        last keep term, leaving only the address itself.
        """
        up = _norm(frag)
        cut = 0
        for k in self.keep:
            if not k:
                continue
            pos = up.rfind(k)
            if pos >= 0:
                cut = max(cut, pos + len(k))
        if cut == 0:
            return frag
        # Map the normalised offset back by counting words consumed.
        consumed = len(up[:cut].split())
        return " ".join(frag.split()[consumed:])

    def _is_own(self, text: str) -> bool:
        """Bloom's own details stay - it is Bloom's package to the factory."""
        n = _norm(text)
        return any(o and o in n for o in
                   [_norm(x) for x in self.cfg.get("own_identity_terms", [])])

    def _from_regex(self, text: str) -> list[Target]:
        out = []
        for rx, kind, pri in REGEX_RULES:
            for m in rx.finditer(text):
                frag = m.group(0).strip()
                if len(frag) < 4:
                    continue
                # Addresses ignore the keep list by instruction - any address
                # goes - EXCEPT Bloom's own, which stays on their own package.
                if kind == "ADDRESS":
                    if self._is_own(frag):
                        continue
                    frag = self._trim_keep(frag)
                    if len(frag) < 4:
                        continue
                elif _protected(frag, self.keep):
                    continue
                out.append(Target(frag, kind, pri, "regex"))
        return out

    def _from_labels(self, page) -> list[Target]:
        """
        Label/value pairs read from the text layer. pdfplumber gives exact word
        positions, so 'same row' is determined from the PDF itself rather than
        from OCR line grouping.
        """
        out: list[Target] = []
        try:
            words = page.extract_words(use_text_flow=False)
        except Exception:  # noqa: BLE001
            return out

        for i, w in enumerate(words):
            token = _norm(w["text"])
            bare = token.rstrip(":.")
            if ":" not in w["text"]:
                nxt = words[i + 1]["text"].strip() if i + 1 < len(words) else ""
                if nxt != ":":
                    continue
            meta = VALUE_LABELS.get(bare)
            if not meta:
                two = _norm(bare + " " + (words[i + 1]["text"] if i + 1 < len(words) else "")).rstrip(":.")
                meta = VALUE_LABELS.get(two)
                if not meta:
                    continue

            kind, pri = meta
            mid = (w["top"] + w["bottom"]) / 2
            h = max(1.0, w["bottom"] - w["top"])
            row = [
                v for v in words
                if v is not w
                and v["x0"] >= w["x1"] - 1
                and abs(((v["top"] + v["bottom"]) / 2) - mid) < h * 0.6
            ]
            if not row:
                continue
            row.sort(key=lambda v: v["x0"])
            value = " ".join(v["text"] for v in row).strip()
            if not value or len(value) < 2:
                continue
            if kind == "ADDRESS":
                if self._is_own(value):
                    continue
            elif _protected(value, self.keep):
                continue
            out.append(Target(value, kind, pri, "label"))
        return out

    def _from_claude(self, text: str, report: PageReport) -> list[Target]:
        if not self.use_claude:
            report.flags.append(
                "CLAUDE_DISABLED — config and rules only. Design firms and "
                "manufacturers not in the config were NOT detected."
            )
            return []
        try:
            entities = claude_detect.detect_from_text(text, self.claude_model, self.api_key)
            report.claude_ran = True
        except ClaudeUnavailable as exc:
            report.flags.append(
                f"CLAUDE_FAILED — {exc} Config and rules only on this page; "
                "unknown design firms were NOT detected."
            )
            return []

        out = []
        for txt, kind, pri, conf in claude_detect.to_remove_terms(entities):
            if kind in ("ADDRESS", "ADDRESS_OF_FIRM"):
                if self._is_own(txt):
                    continue
            elif _protected(txt, self.keep):
                continue
            out.append(Target(txt.strip(), kind, pri, "claude", conf))
        return out

    # ---------------- removal ----------------

    @staticmethod
    def _visible(operands, op) -> str:
        if op == "Tj":
            return str(operands[0])
        if op == "TJ":
            return "".join(str(e) for e in operands[0] if isinstance(e, String))
        if op in ("'", '"'):
            return str(operands[-1])
        return ""

    @staticmethod
    def _rewrite(operands, op, new_text: str):
        if op == "Tj":
            return [String(new_text)]
        if op in ("'", '"'):
            return list(operands[:-1]) + [String(new_text)]
        if op == "TJ":
            arr, pos = [], 0
            for e in operands[0]:
                if isinstance(e, String):
                    n = len(str(e))
                    arr.append(String(new_text[pos:pos + n]))
                    pos += n
                else:
                    arr.append(e)
            return [pikepdf.Array(arr)]
        return operands

    def _blank(self, text: str, targets: list[Target],
               breaks: set[int] | None = None) -> tuple[str, dict[str, int]]:
        """
        Replace target characters with spaces so surrounding layout does not
        reflow. The characters are gone from the file; only their spacing
        footprint remains.

        Two things this has to survive:

        1. Whitespace mismatch. Targets are discovered from extract_text(),
           which normalises spacing, but removal happens against the raw
           content stream, which carries whatever kerning produced. A literal
           find() therefore misses "chicago, il 60616". Each target is compiled
           to a pattern where any whitespace run matches any whitespace run.

        2. Word boundaries. LUMENS is a manufacturer but also appears inside
           4500LUMENS in a lamp spec, and corrupting that spec is a failure.
           Operator boundaries count as word edges, since concatenating
           show-text operators glues words together.
        """
        out = list(text)
        hits: dict[str, int] = {}
        bset = breaks or set()

        for t in sorted(targets, key=lambda x: -len(x.text)):
            needle = t.text.strip()
            if len(needle) < 3:
                continue

            # Whitespace-tolerant pattern, built from the target itself.
            parts = [re.escape(p) for p in needle.split()]
            if not parts:
                continue
            pattern = r"\s+".join(parts)
            alnum_only = needle.replace(" ", "").isalnum()

            for m in re.finditer(pattern, "".join(out), re.IGNORECASE):
                i, j = m.start(), m.end()
                if alnum_only:
                    before_ok = (i == 0 or not out[i - 1].isalnum() or i in bset)
                    after_ok = (j >= len(out) or not out[j].isalnum() or j in bset)
                    if not (before_ok and after_ok):
                        continue
                if all(c == " " for c in out[i:j]):
                    continue          # already blanked by a longer target
                for k in range(i, j):
                    out[k] = " "
                hits[t.kind] = hits.get(t.kind, 0) + 1

        return "".join(out), hits

    def _blank_logo_images(self, pdf, page, pageno: int, report: PageReport) -> None:
        """
        Logos are image XObjects, not text. Selection is a heuristic: header and
        footer band marks are wide and short. Product photos are not. Every
        blanked object is named in the report so a human can check.
        """
        if not self.cfg.get("blank_logo_images", True):
            return
        res = page.get("/Resources")
        xo = res.get("/XObject") if res else None
        if not xo:
            return

        min_ar = float(self.cfg.get("logo_min_aspect", 2.0))
        max_h = int(self.cfg.get("logo_max_height_px", 200))

        for key, obj in list(xo.items()):
            try:
                if str(obj.get("/Subtype", "")) != "/Image":
                    continue
                w, h = int(obj.get("/Width", 0)), int(obj.get("/Height", 0))
                if not w or not h:
                    continue
                if h > max_h or (w / h) < min_ar:
                    continue
                blank = Stream(pdf, zlib.compress(bytes([255]) * (w * h * 3)))
                blank.Type = Name.XObject
                blank.Subtype = Name.Image
                blank.Width, blank.Height = w, h
                blank.ColorSpace = Name.DeviceRGB
                blank.BitsPerComponent = 8
                blank.Filter = Name.FlateDecode
                xo[key] = blank
                report.images_blanked.append(f"{key} ({w}x{h})")
            except Exception as exc:  # noqa: BLE001
                report.flags.append(f"IMAGE_BLANK_FAILED {key}: {exc}")

    # ---------------- orchestration ----------------

    def run(self, src: Path, out_pdf: Path) -> dict[str, Any]:
        page_text: dict[int, str] = {}
        page_targets: dict[int, list[Target]] = {}
        reports: list[PageReport] = []

        with pdfplumber.open(str(src)) as doc:
            for n, page in enumerate(doc.pages, start=1):
                rep = PageReport(page=n)
                text = page.extract_text() or ""
                page_text[n] = text
                rep.chars = len(text)

                if not text.strip():
                    rep.flags.append(
                        "NO_TEXT_LAYER — page is vector art or a scan. Text "
                        "removal cannot apply. Any firm details here were NOT "
                        "removed. MANUAL REVIEW REQUIRED."
                    )
                    reports.append(rep)
                    page_targets[n] = []
                    continue

                targets = (self._from_config(text)
                           + self._from_regex(text)
                           + self._from_labels(page)
                           + self._from_claude(text, rep))

                seen, deduped = set(), []
                for t in targets:
                    k = t.text.upper().strip()
                    if k and k not in seen:
                        seen.add(k)
                        deduped.append(t)

                rep.targets = deduped
                page_targets[n] = deduped
                reports.append(rep)

        # --- rewrite the content streams ---
        pdf = pikepdf.open(str(src))
        for n, page in enumerate(pdf.pages, start=1):
            rep = reports[n - 1]
            targets = page_targets.get(n, [])
            self._blank_logo_images(pdf, page, n, rep)
            if not targets:
                continue

            # Collect every show-text operator into one page-level buffer.
            # A target such as "chicago, il 60616" is split across several
            # operators by kerning, so per-operator matching misses it. Match
            # on the whole page, then write the result back slice by slice.
            tokens, slots, buf = [], [], []
            cursor = 0
            for operands, operator in pikepdf.parse_content_stream(Page(page)):
                op = str(operator)
                idx = len(tokens)
                if op in SHOW_TEXT:
                    shown = self._visible(operands, op)
                    if shown:
                        slots.append((idx, op, cursor, cursor + len(shown)))
                        buf.append(shown)
                        cursor += len(shown)
                tokens.append((operands, operator))

            page_text_joined = "".join(buf)
            breaks = {a for _, _, a, _ in slots} | {b for _, _, _, b in slots}
            blanked, hits_total = self._blank(page_text_joined, targets, breaks)

            for idx, op, a, b in slots:
                piece = blanked[a:b]
                if piece != page_text_joined[a:b]:
                    operands, operator = tokens[idx]
                    tokens[idx] = (self._rewrite(operands, op, piece), operator)

            page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(tokens))
            rep.removed = hits_total

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.save(str(out_pdf))
        pdf.close()

        # --- verification: re-read and confirm every target is gone ---
        with pdfplumber.open(str(out_pdf)) as doc:
            after = {n: (p.extract_text() or "").upper()
                     for n, p in enumerate(doc.pages, start=1)}

        for rep in reports:
            txt = after.get(rep.page, "")
            for t in rep.targets:
                needle = t.text.upper().strip()
                if len(needle) >= 3 and needle in txt:
                    rep.unremoved.append(t.text)
            if rep.unremoved:
                rep.flags.append(
                    f"NOT_REMOVED — {len(rep.unremoved)} target(s) still present "
                    f"after the write: {rep.unremoved[:5]}. MANUAL REVIEW REQUIRED."
                )

        total_targets = sum(len(r.targets) for r in reports)
        total_removed = sum(sum(r.removed.values()) for r in reports)
        by_kind: dict[str, int] = {}
        for r in reports:
            for k, v in r.removed.items():
                by_kind[k] = by_kind.get(k, 0) + v

        return {
            "source": src.name,
            "output_pdf": str(out_pdf),
            "pages": len(reports),
            "targets_identified": total_targets,
            "strings_removed": total_removed,
            "removed_by_kind": by_kind,
            "images_blanked": sum(len(r.images_blanked) for r in reports),
            "pages_needing_review": [r.page for r in reports if r.flags],
            "review_required": any(r.flags for r in reports),
            "input_bytes": src.stat().st_size,
            "output_bytes": out_pdf.stat().st_size,
            "size_ratio": round(out_pdf.stat().st_size / max(1, src.stat().st_size), 2),
            "page_reports": [
                {
                    "page": r.page,
                    "chars": r.chars,
                    "claude_ran": r.claude_ran,
                    "targets": [
                        {"text": t.text[:80], "kind": t.kind,
                         "source": t.source, "confidence": t.confidence}
                        for t in r.targets
                    ],
                    "removed_by_kind": r.removed,
                    "not_removed": r.unremoved,
                    "images_blanked": r.images_blanked,
                    "flags": r.flags,
                }
                for r in reports
            ],
        }


def run(src: Path, out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"{src.stem}_REDACTED.pdf"
    summary = SpecRedactor(cfg).run(src, out_pdf)
    (out_dir / f"{src.stem}_run_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Bloom RFQ redaction by text removal")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("./redacted_out"))
    ap.add_argument("--config", type=Path, default=Path("redact_config.json"))
    args = ap.parse_args()

    if not args.pdf.exists():
        print(f"No such file: {args.pdf}", file=sys.stderr)
        return 2

    cfg = json.loads(args.config.read_text()) if args.config.exists() else {}
    s = run(args.pdf, args.out_dir, cfg)

    print("\n" + "=" * 70)
    print(f"  {s['source']}  ->  {Path(s['output_pdf']).name}")
    print("=" * 70)
    print(f"  pages              {s['pages']}")
    print(f"  targets found      {s['targets_identified']}")
    print(f"  strings removed    {s['strings_removed']}  {s['removed_by_kind']}")
    print(f"  images blanked     {s['images_blanked']}")
    print(f"  size               {s['input_bytes']:,} -> {s['output_bytes']:,} "
          f"(x{s['size_ratio']})")
    review = s["pages_needing_review"]
    print(f"  pages for review   {review if review else 'none'}")
    if review:
        print("-" * 70)
        for pr in s["page_reports"]:
            for f in pr["flags"]:
                print(f"  p{pr['page']}: {f}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
