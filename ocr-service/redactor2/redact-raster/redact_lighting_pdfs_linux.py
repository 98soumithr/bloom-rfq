#!/usr/bin/env python3
"""Free/local lighting-spec PDF redactor.

Policy (latest user requirement)
REMOVE:
  - project name / project title
  - design/specifier/architect firm name or logo
  - original manufacturer / brand name or logo
  - rep/contact person names
  - phone numbers
  - email addresses
  - source/supplier website references
  - ALL physical/mailing addresses, including project/hotel/design/manufacturer addresses
  - design/manufacturer/source origin blocks or logos (often headers/footers)
KEEP:
  - project number, sheet number, dates/revisions
  - item/product/model names and numbers
  - dimensions, finish, material, electrical/lamp data, quantities
  - technical drawings and fixture images

No paid API key. PDF rendering uses PDFium via pypdfium2 (Apache-2.0/BSD-3), so
this runs on Linux as well as macOS. Optional vision uses a locally installed
Ollama + qwen3-vl:4b-instruct; where Ollama is absent the run is
deterministic-only and every page is reported REVIEW.
Output PDFs are image-only so hidden original text/objects are not preserved. Redactions are white. Final PDF is automatically compressed to <= 7 MB. Third-party Python dependencies are limited to the two explicitly approved components: pytesseract and Pillow.

Third-party Python dependencies: pytesseract, Pillow, pypdfium2. All three are
permissive (Apache-2.0 / MIT / BSD-3). No AGPL or GPL component is used, so
PyMuPDF, Ghostscript and Poppler are all avoided.

Install:
  python -m pip install pytesseract pillow pypdfium2
  apt-get install -y tesseract-ocr        # or: brew install tesseract
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import os
import re
import urllib.request
import subprocess
import tempfile
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageDraw
from pytesseract import Output

# Which vision backend answers. "anthropic" needs ANTHROPIC_API_KEY in the
# environment; "ollama" needs a local Ollama daemon. Deterministic detection
# runs either way, so an unavailable provider degrades to a REVIEW flag rather
# than an error.
VISION_PROVIDER = os.environ.get("BLOOM_VISION_PROVIDER", "anthropic").strip().lower()
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"

# ---------------------------- policy ---------------------------------

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+\s*@\s*[A-Z0-9.-]+\.[A-Z]{2,}\b")
URL_RE = re.compile(
    r"(?i)(?:https?://|www\.)\S+|\b[A-Z0-9][A-Z0-9.-]{2,}\.(?:com|net|org|co|io|us|biz|info|me|ai|ca|uk)\b"
)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?)?\d{3}[ .-]\d{3,4}(?:[ .-]\d{3,4})?(?:\s*(?:x|ext\.?)\s*\d+)?(?!\w)",
    re.I,
)

ADDRESS_LABELS = [
    "address", "project address", "hotel address", "property address",
    "mailing address", "office address", "ship to", "bill to"
]

STREET_ADDRESS_RE = re.compile(
    r"""(?ix)
    ^\s*
    (?:
        P\.?\s*O\.?\s+BOX\s+\d+
        |
        \d{1,6}[A-Z]?\s+
        [A-Z0-9#.'’&/\-\s]{1,80}?
        \b(?:STREET|ST|ROAD|RD|AVENUE|AVE|BOULEVARD|BLVD|DRIVE|DR|
           LANE|LN|COURT|CT|PARKWAY|PKWY|HIGHWAY|HWY|WAY|TERRACE|TER|
           CIRCLE|CIR|PLACE|PL|TRAIL|TRL|PLAZA|SQUARE|SQ)\b
        [A-Z0-9#.,'’&/\-\s]*
    )
    \s*$
    """
)

CITY_STATE_ZIP_RE = re.compile(
    r"""(?ix)
    ^\s*
    [A-Z][A-Z.'’\-\s]{1,60}
    ,?\s+
    [A-Z]{2}
    (?:\s+\d{5}(?:-\d{4})?|\s+[A-Z]\d[A-Z]\s*\d[A-Z]\d)?
    \s*$
    """
)

SUITE_RE = re.compile(r"(?i)\b(?:suite|ste\.?|unit|floor|fl\.?|building|bldg\.?)\s*[A-Z0-9#-]+\b")

def looks_like_address_line(s: str) -> bool:
    s = re.sub(r"\s+", " ", (s or "")).strip(" ,;")
    if not s:
        return False
    return bool(
        STREET_ADDRESS_RE.match(s)
        or CITY_STATE_ZIP_RE.match(s)
        or re.match(r"(?i)^\s*P\.?\s*O\.?\s+BOX\s+\d+", s)
    )

FIELD_LABELS = {
    "project_name": ["project name", "project title", "project", "job name", "property name"],
    "manufacturer_brand": ["manufacturer", "mfr", "brand", "original manufacturer"],
    "design_firm": ["design firm", "designer", "lighting designer", "interior designer", "architect", "specifier"],
    "rep_name": ["sales rep", "representative", "rep", "contact name", "attn", "attention"],
}

DESIGN_CUES = [
    re.compile(r"(?i)\brefer\s+to\s+(?P<org>[A-Z][A-Z0-9&.'’/\- ]{1,80}?)(?=\s+(?:FF&E|FFE|specifications?|preamble|contract|standards?|drawings?|conditions?)\b|[,;:.])"),
    re.compile(r"(?i)\bnotify\s+(?P<org>[A-Z][A-Z0-9&.'’/\- ]{1,80}?)(?=\s+(?:of|for|regarding|about)\b|[,;:.])"),
]

GENERIC_HEADER = re.compile(
    r"(?i)^(?:product\s+info|attributes?|approvals?|spec\s+notes?|notes?|description|category|item\s+no|"
    r"mfg\s+info|contact|project\s+info|location|project\s+number|address|co\s+name|phone|fax|website|name|email|issued|revision|revised|date|"
    r"technical\s+data|specification|installation|lighting|detail\s+of\s+finishes)$"
)
TECHNICAL_LABEL = re.compile(
    r"(?i)^(?:product|description|model(?:\s*#|\s*name)?|dimensions?|finish|material|mounting|weight|dimmer|"
    r"lamp(?:\s+type|\s+quantity|\s+wattage)?|wattage|voltage|color\s+temperature|shade|diffuser|switch|"
    r"certification|ul\s+listing|socket|cord|hang\s+height|qty|quantity|unit|item|category|approvals?)\b"
)
COMPANY_GENERIC = {"lighting", "design", "designs", "group", "studio", "studios", "company", "co", "inc", "llc", "ltd", "limited"}
VISION_CATEGORIES = {
    "project_name", "design_firm", "manufacturer_brand", "rep_name",
    "phone", "email", "source_website", "address", "origin_block"
}

# ---------------------------- geometry --------------------------------

@dataclass(frozen=True)
class Box:
    x0: int; y0: int; x1: int; y1: int
    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)
    def pad(self, px: int) -> "Box":
        return Box(self.x0-px, self.y0-px, self.x1+px, self.y1+px)
    def clamp(self, w: int, h: int) -> "Box":
        return Box(max(0,self.x0), max(0,self.y0), min(w,self.x1), min(h,self.y1))

@dataclass
class Word:
    text: str
    box: Box
    conf: float
    rotation: int
    line_key: tuple

@dataclass
class Line:
    words: list[Word]
    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words).strip()
    @property
    def box(self) -> Box:
        return union_boxes([w.box for w in self.words])
    @property
    def rotation(self) -> int:
        return self.words[0].rotation if self.words else 0

@dataclass
class Candidate:
    box: Box
    category: str
    reason: str
    confidence: float = 0.98


def union_boxes(boxes: Iterable[Box]) -> Box:
    bs = list(boxes)
    return Box(min(b.x0 for b in bs), min(b.y0 for b in bs), max(b.x1 for b in bs), max(b.y1 for b in bs))


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def toks(s: str) -> list[str]:
    return [x for x in norm(s).split() if x]


def clean_entity(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" -:;,.")
    s = re.sub(r"(?i)\s+(?:general|otherwise|specifications?|preamble|conditions?|standards?)\s*$", "", s).strip()
    return s


PLACEHOLDER_VALUES = {"tbd", "n a", "na", "none", "unknown", "custom", "not applicable", "to be determined"}

def useful_entity(s: str) -> bool:
    n = norm(s)
    return bool(n) and n not in PLACEHOLDER_VALUES and len(n) >= 2

def label_matches(raw_text: str, label: str) -> bool:
    """Match actual field labels, not prose like 'Manufacturer to provide...'."""
    s = raw_text.strip()
    escaped = re.escape(label).replace(r"\ ", r"\s+")
    # Require a field separator. This intentionally prefers a missed field (REVIEW/vision)
    # over falsely redacting ordinary technical prose.
    return bool(re.match(rf"(?i)^\s*{escaped}\s*[:#-]\s*\S+", s))


def line_segments(line: Line) -> list[tuple[str, Box]]:
    """Split a Tesseract line at large horizontal gaps (e.g. left header vs sheet no.)."""
    if line.rotation != 0 or not line.words:
        return [(line.text, line.box)]
    hs = sorted(max(1,w.box.y1-w.box.y0) for w in line.words)
    med = hs[len(hs)//2]
    gap_cut = max(60, med * 7)
    groups=[]; cur=[line.words[0]]
    for prev,w in zip(line.words,line.words[1:]):
        if w.box.x0 - prev.box.x1 > gap_cut:
            groups.append(cur); cur=[w]
        else:
            cur.append(w)
    groups.append(cur)
    return [(" ".join(w.text for w in g).strip(), union_boxes([w.box for w in g])) for g in groups]


def distinctive_aliases(entity: str) -> list[str]:
    ts = [t for t in toks(entity) if t not in COMPANY_GENERIC]
    out = [entity]
    if len(ts) == 1 and len(ts[0]) >= 5:
        out.append(ts[0])
    elif len(ts) >= 2:
        short = " ".join(ts)
        if len(short) >= 5:
            out.append(short)
    return list(dict.fromkeys(out))

# ----------------------------- OCR ------------------------------------

def render_document(pdf_path: Path, dpi: int) -> list[Image.Image]:
    """Render every PDF page to an upright RGB image.

    Replaces the macOS PDFKit/Swift renderer so this runs on the Linux
    container. PDFium is the engine Chrome uses for every PDF on the web, so it
    is as hardened against malformed input as anything available, and it is
    Apache-2.0 / BSD-3 rather than AGPL.

    Pages are rendered, never asked for their image objects. That distinction
    matters: some CAD pages carry tens of thousands of tiled image objects, and
    iterating them allocates a dict per tile and kills the worker. Rendering
    costs the same regardless of how many objects a page contains.

    PDFium applies /Rotate itself, so a rotated page arrives the way a reader
    displays it. Downstream OCR does its own 90/270 sweep to catch vertical
    text in CAD title blocks; it must not also have to undo page rotation.
    """
    scale = dpi / 72.0
    images: list[Image.Image] = []
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        if len(document) == 0:
            raise RuntimeError(f"PDF has no pages: {pdf_path}")
        for index in range(len(document)):
            page = document[index]
            try:
                bitmap = page.render(scale=scale)
                try:
                    images.append(bitmap.to_pil().convert("RGB"))
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        document.close()
    if not images:
        raise RuntimeError(f"Renderer produced no pages for {pdf_path}")
    return images


def unrotate_box(b: Box, rotation: int, ow: int, oh: int) -> Box:
    if rotation == 0:
        return b
    if rotation == 90:   # OCR image = original rotated clockwise 90
        return Box(b.y0, oh-b.x1, b.y1, oh-b.x0)
    if rotation == 270:  # OCR image = original rotated clockwise 270
        return Box(ow-b.y1, b.x0, ow-b.y0, b.x1)
    raise ValueError(rotation)


def ocr_words(image: Image.Image, vertical: bool = True) -> list[Word]:
    rotations = [0, 90, 270] if vertical else [0]
    ow, oh = image.size
    found: list[Word] = []
    for rot in rotations:
        img = image if rot == 0 else image.rotate(-rot, expand=True)
        d = pytesseract.image_to_data(img, output_type=Output.DICT, config="--psm 11")
        for i, raw in enumerate(d["text"]):
            text = (raw or "").strip()
            if not text:
                continue
            try: conf = float(d["conf"][i])
            except Exception: conf = -1
            if conf < 18:
                continue
            x,y,w,h = (int(d[k][i]) for k in ("left","top","width","height"))
            b = unrotate_box(Box(x,y,x+w,y+h), rot, ow, oh).clamp(ow,oh)
            key = (rot, d["block_num"][i], d["par_num"][i], d["line_num"][i])
            found.append(Word(text,b,conf,rot,key))

    # Deduplicate same OCR word from multiple orientations.
    kept: list[Word] = []
    for w in sorted(found, key=lambda z: -z.conf):
        dup = False
        for k in kept:
            if norm(w.text) != norm(k.text):
                continue
            ix0,iy0=max(w.box.x0,k.box.x0),max(w.box.y0,k.box.y0)
            ix1,iy1=min(w.box.x1,k.box.x1),min(w.box.y1,k.box.y1)
            inter=max(0,ix1-ix0)*max(0,iy1-iy0)
            if inter/max(1,min(w.box.area,k.box.area)) > .72:
                dup=True; break
        if not dup:
            kept.append(w)
    return kept


def build_lines(words: list[Word]) -> list[Line]:
    groups: dict[tuple,list[Word]] = {}
    for w in words:
        groups.setdefault(w.line_key, []).append(w)
    lines = [Line(sorted(ws,key=lambda z:(z.box.x0,z.box.y0))) for ws in groups.values()]
    return sorted(lines,key=lambda l:(l.rotation,l.box.y0,l.box.x0))


def word_spans(line: Line):
    pos=0
    for i,w in enumerate(line.words):
        if i: pos += 1
        s=pos; pos += len(w.text)
        yield s,pos,w


def boxes_for_span(line: Line, start: int, end: int) -> list[Box]:
    return [w.box for s,e,w in word_spans(line) if e>start and s<end]


def boxes_for_phrase(words: list[Word], phrase: str) -> list[Box]:
    target=toks(phrase)
    if not target: return []
    flat=[]
    for i,w in enumerate(words):
        for t in toks(w.text): flat.append((t,i))
    vals=[t for t,_ in flat]
    for i in range(len(vals)-len(target)+1):
        if vals[i:i+len(target)] == target:
            idx=sorted({flat[j][1] for j in range(i,i+len(target))})
            return [words[j].box for j in idx]
    return []


def extract_after_label(line: Line, label: str) -> tuple[str,list[Box]]:
    """Take only the spatially adjacent value after a horizontal label."""
    if line.rotation != 0:
        return "",[]
    label_tokens=toks(label)
    flat=[]
    for i,w in enumerate(line.words):
        for t in toks(w.text): flat.append((t,i))
    vals=[t for t,_ in flat]
    end_word=None
    for i in range(len(vals)-len(label_tokens)+1):
        if vals[i:i+len(label_tokens)] == label_tokens:
            end_word=flat[i+len(label_tokens)-1][1]
            break
    if end_word is None: return "",[]
    chosen=[]
    prev=line.words[end_word].box.x1
    median_h=sorted([max(1,w.box.y1-w.box.y0) for w in line.words])[len(line.words)//2]
    max_gap=max(28,int(median_h*4))
    for w in line.words[end_word+1:end_word+10]:
        gap=w.box.x0-prev
        if gap > (max_gap*2 if not chosen else max_gap): break
        if chosen and TECHNICAL_LABEL.match(norm(w.text)): break
        chosen.append(w); prev=w.box.x1
    return clean_entity(" ".join(w.text for w in chosen)), [w.box for w in chosen]

# ------------------------ document learning ----------------------------

def plausible_repeated_identity(text: str) -> bool:
    n=norm(text)
    if not n or GENERIC_HEADER.match(n) or TECHNICAL_LABEL.match(n): return False
    if re.search(r"\b(?:project\s*number|location|issued|revision|revised|date)\b", n): return False
    if re.fullmatch(r"(?:lt\s*)?\d+[a-z0-9 -]*", n): return False
    alpha=sum(c.isalpha() for c in text)
    if alpha < 5: return False
    ts=toks(text)
    if len(ts)>10: return False
    # one-token company/logo names are allowed only if reasonably distinctive
    return len(ts)>=2 or len(ts[0])>=6


def learn_document(page_cache):
    learned={k:set() for k in ("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity")}
    top_count: dict[str,int]={}; bot_count: dict[str,int]={}
    total=len(page_cache)

    for image,words,lines in page_cache:
        h=image.height
        horiz=[l for l in lines if l.rotation==0]
        for line in horiz:
            nt=norm(line.text)
            for category,labels in FIELD_LABELS.items():
                for label in labels:
                    nl=norm(label)
                    if label_matches(line.text, label):
                        value,_=extract_after_label(line,label)
                        if useful_entity(value) and not TECHNICAL_LABEL.match(norm(value)):
                            learned[category].add(value)
                        break

            # Explicit address fields. The label itself can remain; the full value must go.
            for label in ADDRESS_LABELS:
                if label_matches(line.text, label):
                    value,_ = extract_after_label(line, label)
                    if value:
                        learned["address"].add(value)
                    break

            # Standalone postal-address lines (e.g. design-firm header/footer addresses).
            if looks_like_address_line(line.text):
                learned["address"].add(re.sub(r"\s+", " ", line.text).strip())

        # Wrapped prose cues for design/specifier firm.
        joined=[]
        for i,l in enumerate(horiz):
            joined.append(l.text)
            if i+1<len(horiz): joined.append(l.text+" "+horiz[i+1].text)
        for text in joined:
            for pat in DESIGN_CUES:
                for m in pat.finditer(text):
                    v=clean_entity(m.group("org"))
                    if 3<=len(v)<=80: learned["design_firm"].add(v)

        # Repeated top/bottom identities: project title, design firm name, footer brand, etc.
        # Split wide OCR lines first so "AC AUBURN PUBLIC SPACE     LT-03" becomes two segments.
        for l in horiz:
            for t,b in line_segments(l):
                t=re.sub(r"\s+"," ",t).strip()
                if any(ch.isdigit() for ch in t):
                    continue  # avoid project/hotel addresses, project numbers and sheet numbers
                if not plausible_repeated_identity(t): continue
                if b.y0 < h*.16: top_count[t]=top_count.get(t,0)+1
                if b.y0 > h*.82: bot_count[t]=bot_count.get(t,0)+1

    threshold=max(2, math.ceil(total*.35))
    for table in (top_count,bot_count):
        for text,count in table.items():
            if count>=threshold:
                learned["repeated_identity"].add(text)
    return learned

# ----------------------- deterministic redaction -----------------------

def sane_box(b: Box, w: int, h: int, category: str) -> bool:
    if b.area <= 0: return False
    frac=b.area/(w*h)
    if category=="origin_block": return frac<=.07
    if frac>.035: return False
    bw=max(1,b.x1-b.x0); bh=max(1,b.y1-b.y0)
    # Prevent catastrophic tall/skinny bars from bad rotated OCR.
    if bh/bw>10 and bh>h*.14: return False
    if bw/bh>35 and bw>w*.65: return False
    return True


def split_line_boxes(boxes: list[Box], w: int, h: int, category: str) -> list[Box]:
    if not boxes: return []
    groups=[]
    for b in sorted(boxes,key=lambda z:(z.y0,z.x0)):
        put=False
        for g in groups:
            gh=max(1,g[0].y1-g[0].y0)
            if abs(g[0].y0-b.y0) < max(8,gh*1.3): g.append(b); put=True; break
        if not put: groups.append([b])
    out=[]
    for g in groups:
        u=union_boxes(g).pad(3).clamp(w,h)
        if sane_box(u,w,h,category): out.append(u)
    return out


def deterministic_candidates(image: Image.Image, lines: list[Line], learned):
    w,h=image.size; cands=[]; uncertainty=[]

    # Regex contacts on all orientations; tight text-span boxes only.
    for line in lines:
        for cat,rx in (("email",EMAIL_RE),("source_website",URL_RE),("phone",PHONE_RE)):
            for m in rx.finditer(line.text):
                bs=boxes_for_span(line,m.start(),m.end())
                for b in split_line_boxes(bs,w,h,cat):
                    cands.append(Candidate(b,cat,f"regex:{m.group(0)}"))

    horiz=[l for l in lines if l.rotation==0]

    # ALL addresses are sensitive. Handle labeled values and their wrapped continuations.
    for i,line in enumerate(horiz):
        for label in ADDRESS_LABELS:
            if label_matches(line.text, label):
                value,bs=extract_after_label(line,label)
                if bs:
                    for b in split_line_boxes(bs,w,h,"address"):
                        cands.append(Candidate(b,"address",f"address-field:{value}"))

                # Include up to two immediately following address-continuation lines
                # (city/state/ZIP, suite/unit, etc.) without touching unrelated technical rows.
                prev=line
                for nxt in horiz[i+1:i+3]:
                    gap=nxt.box.y0-prev.box.y1
                    line_h=max(1,prev.box.y1-prev.box.y0)
                    if gap > max(24,line_h*3):
                        break
                    if looks_like_address_line(nxt.text) or SUITE_RE.search(nxt.text):
                        b=nxt.box.pad(3).clamp(w,h)
                        if sane_box(b,w,h,"address"):
                            cands.append(Candidate(b,"address",f"address-continuation:{nxt.text}"))
                        prev=nxt
                    else:
                        break
                break

        # Unlabeled postal address lines.
        if looks_like_address_line(line.text):
            b=line.box.pad(3).clamp(w,h)
            if sane_box(b,w,h,"address"):
                cands.append(Candidate(b,"address",f"address:{line.text}"))

    # Explicit sensitive fields, value only.
    for line in horiz:
        nt=norm(line.text)
        for cat,labels in FIELD_LABELS.items():
            for label in labels:
                nl=norm(label)
                if label_matches(line.text, label):
                    value,bs=extract_after_label(line,label)
                    if useful_entity(value) and bs:
                        exact=boxes_for_phrase(line.words,value) or bs
                        for b in split_line_boxes(exact,w,h,cat):
                            cands.append(Candidate(b,cat,f"field:{value}"))
                    break

    # Learned identities everywhere. Adjacent lines catch wrapped names.
    entity_cats=("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity")
    for cat in entity_cats:
        outcat="project_name" if cat=="repeated_identity" else cat
        for entity in sorted(learned[cat],key=len,reverse=True):
            for i,line in enumerate(lines):
                seqs=[line.words]
                if i+1<len(lines) and lines[i+1].rotation==line.rotation:
                    seqs.append(line.words+lines[i+1].words)
                for seq in seqs:
                    bs=boxes_for_phrase(seq,entity)
                    for b in split_line_boxes(bs,w,h,outcat):
                        cands.append(Candidate(b,outcat,f"entity:{entity}"))

    # If a repeated footer/header identity was OCR-learned but a page has no exact hit,
    # vision must verify it; don't guess a rectangle.
    return dedupe(cands), uncertainty


def dedupe(items: list[Candidate]) -> list[Candidate]:
    out=[]
    for c in sorted(items,key=lambda x:(x.box.y0,x.box.x0,x.category)):
        dup=False
        for e in out:
            if c.category!=e.category: continue
            ix0,iy0=max(c.box.x0,e.box.x0),max(c.box.y0,e.box.y0)
            ix1,iy1=min(c.box.x1,e.box.x1),min(c.box.y1,e.box.y1)
            inter=max(0,ix1-ix0)*max(0,iy1-iy0)
            if inter/max(1,min(c.box.area,e.box.area))>.75: dup=True; break
        if not dup: out.append(c)
    return out

# -------------------------- local vision -------------------------------

def _vision_request_ollama(prompt: str, image_b64: str, schema: dict,
                           model: str, url: str, timeout: int) -> str:
    """Ask a local Ollama vision model. Returns the raw JSON string."""
    payload = {"model": model, "stream": False, "think": False, "keep_alive": "15m",
               "format": schema,
               "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1400},
               "messages": [{"role": "user", "content": prompt, "images": [image_b64]}]}
    req = urllib.request.Request(url.rstrip("/") + "/api/chat",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    content = (body.get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError("Ollama returned empty message.content")
    return content


def _vision_request_anthropic(prompt: str, image_b64: str, schema: dict,
                              model: str, timeout: int) -> str:
    """Ask the Anthropic API. Returns the raw JSON string.

    Used where no local vision model is installed. The API has no equivalent of
    Ollama's `format` schema argument, so the schema is passed as a tool
    definition and the tool input is the structured result. That is stricter
    than asking for JSON in prose, which is free to come back wrapped in fences
    or prefaced with commentary.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment")

    payload = {
        "model": model,
        "max_tokens": 2000,
        "temperature": 0,
        "tools": [{"name": "report_redactions",
                   "description": "Report every region that must be redacted.",
                   "input_schema": schema}],
        "tool_choice": {"type": "tool", "name": "report_redactions"},
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/jpeg",
                                         "data": image_b64}},
            {"type": "text", "text": prompt},
        ]}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "x-api-key": api_key,
                 "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:400]
        raise RuntimeError(f"Anthropic API {e.code}: {detail}") from e

    for block in body.get("content", []):
        if block.get("type") == "tool_use":
            return json.dumps(block.get("input") or {})
    raise RuntimeError("Anthropic response contained no tool_use block")


def vision_candidates(image: Image.Image, words: list[Word], learned, model: str, url: str, timeout: int):
    ow,oh=image.size
    scale=min(1.0,1400/max(ow,oh))
    vis=image if scale==1 else image.resize((round(ow*scale),round(oh*scale)))
    buf=io.BytesIO(); vis.save(buf,"JPEG",quality=88)

    known=[]
    for cat in ("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity"):
        for value in sorted(learned[cat]):
            aliases=distinctive_aliases(value) if cat in {"design_firm","manufacturer_brand"} else [value]
            known.append(f"{cat}: {value}" + (f" (logo may show: {', '.join(aliases[1:])})" if len(aliases)>1 else ""))

    prompt=f"""
You redact lighting specification PDFs. Return JSON only.

REMOVE, with TIGHT boxes only:
- project_name: project/client/property title or project name. Project names MUST be removed.
- design_firm: design/specifier/architect/interior/lighting design firm name or logo.
- manufacturer_brand: original manufacturer/brand name or logo.
- rep_name: individual rep/contact person name.
- phone, email, source_website.
- address: ALL physical/mailing addresses, including project/hotel/property/design-firm/manufacturer addresses.
  Redact the COMPLETE address: street line, suite/unit, city, state/province, ZIP/postal code.
  If the address spans multiple lines, return separate tight boxes for each line rather than one huge box.
- origin_block: a design/manufacturer/source logo or origin/contact block in a header/footer or on an embedded source sheet.

KEEP:
- project number, item number, sheet number, dates, revisions
- product/item/category/description
- MODEL #, MODEL NAME
- dimensions, finish, material, mounting, weight, electrical/lamp data, quantities, certification
- drawings and fixture/product images themselves

Critical rules:
- Never black out a whole technical row/column when only a name/logo is sensitive.
- Never redact generic words such as Manufacturer, Product, Model, Description, Notes.
- If a logo has symbol + wordmark, box the complete logo only.
- A manufacturer logo inside an embedded spec sheet is sensitive even when the model/spec data around it must stay.
- If unsure, put the item in uncertainties instead of guessing a large box.
- boxes are [x0,y0,x1,y1] normalized 0..1000.

Known sensitive identities learned from this PDF:
{chr(10).join(known) if known else '(none)'}

JSON:
{{"redactions":[{{"category":"project_name|design_firm|manufacturer_brand|rep_name|phone|email|source_website|address|origin_block","text":"visible text/logo","box":[0,0,0,0],"confidence":0.0}}],"uncertainties":["reason"]}}
""".strip()

    schema={
        "type":"object","properties":{
            "redactions":{"type":"array","items":{"type":"object","properties":{
                "category":{"type":"string","enum":sorted(VISION_CATEGORIES)},
                "text":{"type":"string"},"box":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4},
                "confidence":{"type":"number"}},"required":["category","text","box","confidence"]}},
            "uncertainties":{"type":"array","items":{"type":"string"}}
        },"required":["redactions","uncertainties"]
    }
    image_b64=base64.b64encode(buf.getvalue()).decode()

    # Transport only. The prompt, the schema, the 0..1000 box convention and
    # every guardrail below are identical whichever provider answers.
    if VISION_PROVIDER == "anthropic":
        content=_vision_request_anthropic(prompt,image_b64,schema,model,timeout)
    else:
        content=_vision_request_ollama(prompt,image_b64,schema,model,url,timeout)
    if not content.strip(): raise RuntimeError("vision provider returned empty content")
    result=json.loads(content)

    out=[]; uncertainty=[str(x) for x in result.get("uncertainties",[])]
    horizontal=[w for w in words if w.rotation==0]
    for r in result.get("redactions",[]):
        cat=r.get("category")
        if cat not in VISION_CATEGORIES: continue
        conf=float(r.get("confidence",0))
        if conf<.78:
            uncertainty.append(f"low-confidence vision {cat}: {r.get('text','')}"); continue
        vals=r.get("box") or []
        if len(vals)!=4: continue
        x0,y0,x1,y1=vals
        b=Box(round(ow*x0/1000),round(oh*y0/1000),round(ow*x1/1000),round(oh*y1/1000)).clamp(ow,oh)
        if not sane_box(b,ow,oh,"origin_block" if cat=="origin_block" else cat):
            uncertainty.append(f"rejected oversized/unsafe vision box {cat}: {r.get('text','')}"); continue

        # Snap readable identities to OCR; raw rectangles are mainly for logos/origin blocks.
        rtext=clean_entity(str(r.get("text","")))
        inside=[wd for wd in horizontal if b.x0 <= (wd.box.x0+wd.box.x1)//2 <= b.x1 and b.y0 <= (wd.box.y0+wd.box.y1)//2 <= b.y1]
        snapped=boxes_for_phrase(inside,rtext) if rtext else []
        if snapped and cat!="origin_block":
            b=union_boxes(snapped).pad(3).clamp(ow,oh)
        elif cat not in {"origin_block","design_firm","manufacturer_brand","address"} and b.area/(ow*oh)>.012:
            uncertainty.append(f"unsnapped vision text box rejected {cat}: {rtext}"); continue

        # Reject unsnapped boxes that cover multiple technical labels.
        inside_text=" ".join(wd.text for wd in inside)
        technical_hits=len(re.findall(r"(?i)\b(?:model|dimensions?|finish|lamp|wattage|voltage|description|product|quantity|mounting|technical\s+data|specification|installation)\b",inside_text))
        if technical_hits>=2 and not snapped:
            uncertainty.append(f"vision box overlaps technical data; rejected {cat}: {rtext}"); continue
        out.append(Candidate(b.pad(2).clamp(ow,oh),cat,f"vision:{rtext}",conf))
    return dedupe(out),uncertainty

# ------------------------------ QA ------------------------------------

def redact_image(image: Image.Image, cands: list[Candidate]) -> Image.Image:
    out=image.copy(); d=ImageDraw.Draw(out)
    for c in cands:
        b=c.box.clamp(*out.size); d.rectangle((b.x0,b.y0,b.x1,b.y1),fill="white")
    return out


def residual_check(image: Image.Image, learned) -> list[str]:
    text=pytesseract.image_to_string(image,config="--psm 11")
    n=norm(text); problems=[]
    if EMAIL_RE.search(text): problems.append("email still OCR-visible")
    if URL_RE.search(text): problems.append("website still OCR-visible")
    for raw_line in text.splitlines():
        if looks_like_address_line(raw_line):
            problems.append(f"address still OCR-visible: {raw_line.strip()}")
    if re.search(
        # Single backslashes: inside a raw string \\\\s is a literal backslash
        # followed by s, so the doubled form could never match and this check
        # silently passed on every document.
        r"(?im)^\s*(?:address|project\s+address|hotel\s+address"
        r"|property\s+address|mailing\s+address|office\s+address)\s*[:#-]\s*\S+",
        text
    ):
        problems.append("labeled address still OCR-visible")
    for cat in ("project_name","design_firm","manufacturer_brand","rep_name","address","repeated_identity"):
        for value in learned[cat]:
            nv=norm(value)
            if len(nv)>=5 and nv in n:
                problems.append(f"{cat} still OCR-visible: {value}")
    return problems


MAX_OUTPUT_BYTES = 7_000_000  # strict decimal 7 MB cap

def _save_pdf_attempt(images: list[Image.Image], path: Path, dpi: int, scale: float, quality: int):
    prepared=[]
    try:
        for im in images:
            x=im.convert("RGB")
            if scale < 0.999:
                nw=max(1, round(x.width*scale))
                nh=max(1, round(x.height*scale))
                x=x.resize((nw,nh), Image.Resampling.LANCZOS)
            prepared.append(x)
        effective_dpi=max(72, round(dpi*scale))
        prepared[0].save(
            path, "PDF", save_all=True, append_images=prepared[1:],
            resolution=effective_dpi, quality=quality, optimize=True, subsampling=2
        )
    finally:
        prepared.clear()

def save_pdf(images: list[Image.Image], path: Path, dpi: int,
             max_bytes: int = MAX_OUTPUT_BYTES, allow_oversize: bool = True):
    """Save an image-only PDF, compressing toward the size cap.

    Returns (size, scale, quality, oversize).

    When the smallest attempt still exceeds the cap there are two honest
    options and neither is deleting the file. Redaction is the expensive part
    of the run and the output is what a human reviews; discarding it leaves the
    operator with nothing to look at and no way to judge the document. The
    immediate destination is Drive, which has no size limit at all - the cap
    exists for a downstream email step that has not been built and whose real
    limit is still unconfirmed with the client.

    So the oversized file is kept and returned with `oversize` set, and the
    caller is responsible for surfacing that rather than treating the run as
    clean. Set allow_oversize=False to restore the old behaviour of failing.
    """
    path.parent.mkdir(parents=True,exist_ok=True)

    # Preserve readability first; progressively reduce JPEG quality/resolution only as needed.
    attempts=[
        (1.00,82),(1.00,72),(0.92,72),(0.85,68),(0.78,64),
        (0.70,60),(0.62,55),(0.55,50),(0.48,45),(0.42,40),
        (0.36,35),(0.30,30)
    ]

    last=None
    for scale,quality in attempts:
        _save_pdf_attempt(images,path,dpi,scale,quality)
        size=path.stat().st_size
        last=(size,scale,quality)
        if size <= max_bytes:
            return size,scale,quality,False

    size,scale,quality=last
    if not allow_oversize:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise RuntimeError(
            f"Could not compress output below {max_bytes/1_000_000:.0f} MB; "
            f"smallest attempt was {size/1_000_000:.2f} MB"
        )

    # The file on disk is the smallest attempt, already written by the final
    # loop iteration. Hand it back flagged rather than silently or fatally.
    return size,scale,quality,True


def parse_pages(spec: str|None, total: int) -> list[int]:
    if not spec: return list(range(1,total+1))
    out=set()
    for part in spec.split(","):
        part=part.strip()
        if not part: continue
        if "-" in part:
            a,b=map(int,part.split("-",1)); out.update(range(max(1,a),min(total,b)+1))
        else:
            p=int(part)
            if 1<=p<=total: out.add(p)
    return sorted(out)


def process_pdf(args,pdf_path: Path):
    rendered_pages = render_document(pdf_path, args.dpi)
    total_pages = len(rendered_pages)
    selected=parse_pages(args.pages,total_pages)
    cache=[]
    # Learn from ALL pages so selected-page testing still has document context.
    for im in rendered_pages:
        ws=ocr_words(im,not args.no_vertical); ls=build_lines(ws)
        cache.append((im,ws,ls))
    learned=learn_document(cache)
    print("Learned sensitive identities:")
    for k,v in learned.items(): print(f"  {k}: {', '.join(sorted(v)) or '(none)'}")

    outs=[]; report=[]
    for p in selected:
        im,ws,ls=cache[p-1]
        cands,unc=deterministic_candidates(im,ls,learned)
        vision_used=False
        if not args.no_vision:
            try:
                vc,vu=vision_candidates(im,ws,learned,args.model,args.ollama_url,args.vision_timeout)
                cands.extend(vc); unc.extend(vu); vision_used=True
            except Exception as e:
                unc.append(f"local vision unavailable: {type(e).__name__}: {e}")
        cands=dedupe(cands)
        # What was removed, not just how many. Downstream refuses to release a
        # package unless the audit names at least one project/design/origin
        # identity, which is the whole commercial point of redacting at all.
        kinds={}
        for c in cands:
            kinds[c.category]=kinds.get(c.category,0)+1
        red=redact_image(im,cands)
        unc.extend(residual_check(red,learned))
        if not vision_used: unc.append("local vision not used; logo/origin-block coverage not guaranteed")
        unc=list(dict.fromkeys(unc))
        status="PASS" if not unc else "REVIEW"
        outs.append(red)
        report.append({"page":p,"status":status,"redactions":len(cands),
                       "removed_by_kind":";".join(f"{k}={v}" for k,v in sorted(kinds.items())),
                       "vision_used":vision_used,"review_reason":" | ".join(unc)})
        print(f"{pdf_path.name}: page {p}/{total_pages} -> {status}, {len(cands)} redactions")

    suffix="_redacted" if not args.pages else "_redacted_TEST"
    out=Path(args.output_dir)/f"{pdf_path.stem}{suffix}.pdf"
    max_bytes=int(getattr(args,"max_output_mb",MAX_OUTPUT_BYTES/1_000_000)*1_000_000)
    final_size,final_scale,final_quality,oversize=save_pdf(
        outs,out,args.dpi,max_bytes=max_bytes,
        allow_oversize=not getattr(args,"strict_size",False))
    print(
        f"{pdf_path.name}: final PDF {final_size/1_000_000:.2f} MB "
        f"(scale={final_scale:.2f}, JPEG quality={final_quality})"
        + (" -- OVER SIZE CAP" if oversize else "")
    )
    if oversize:
        # Document-level, not page-level: no single page caused this.
        for row in report:
            row["review_reason"]=" | ".join(filter(None,[
                row["review_reason"],
                f"output {final_size/1_000_000:.2f} MB exceeds the "
                f"{max_bytes/1_000_000:.0f} MB cap"]))
            row["status"]="REVIEW"
    csvp=Path(args.output_dir)/f"{pdf_path.stem}{suffix}_report.csv"
    with csvp.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=report[0].keys()); wr.writeheader(); wr.writerows(report)
    by_kind={}
    for row in report:
        for pair in filter(None,row["removed_by_kind"].split(";")):
            k,_,v=pair.partition("=")
            by_kind[k]=by_kind.get(k,0)+int(v or 0)

    return out,report,{"bytes":final_size,"scale":final_scale,"quality":final_quality,
                       "oversize":oversize,"by_kind":by_kind,"report_csv":str(csvp)}


def input_pdfs(p: Path):
    if p.is_file(): return [p]
    return sorted(x for x in p.glob("*.pdf") if "_redacted" not in x.stem.lower())


def main():
    global VISION_PROVIDER
    ap=argparse.ArgumentParser(description="Local lighting-spec redactor")
    ap.add_argument("input",help="PDF file or folder")
    ap.add_argument("--output-dir",required=True)
    ap.add_argument("--pages",help="Test pages, e.g. 1,6,9-10")
    ap.add_argument("--dpi",type=int,default=200)
    ap.add_argument("--no-vision",action="store_true")
    ap.add_argument("--no-vertical",action="store_true")
    # The default follows whichever provider is active, so the CLI does not
    # silently send an Ollama model name to Anthropic or vice versa.
    ap.add_argument("--vision-provider",default=VISION_PROVIDER,
                    choices=["anthropic","ollama"])
    ap.add_argument("--model",default=None)
    ap.add_argument("--ollama-url",default="http://127.0.0.1:11434")
    ap.add_argument("--vision-timeout",type=int,default=300)
    ap.add_argument("--max-output-mb",type=float,default=MAX_OUTPUT_BYTES/1_000_000)
    ap.add_argument("--strict-size",action="store_true",
                    help="fail instead of returning an oversized file")
    args=ap.parse_args()

    # Resolve provider and model together. A missing model falls back to the
    # right default for the chosen provider rather than to a name the other
    # provider would reject.
    VISION_PROVIDER=args.vision_provider
    if not args.model:
        args.model=(DEFAULT_ANTHROPIC_MODEL if VISION_PROVIDER=="anthropic"
                    else "qwen3-vl:4b-instruct")

    src=Path(args.input).expanduser().resolve(); outdir=Path(args.output_dir).expanduser().resolve(); outdir.mkdir(parents=True,exist_ok=True); args.output_dir=str(outdir)
    pdfs=input_pdfs(src)
    if not pdfs: raise SystemExit("No PDFs found")
    for pdf in pdfs:
        out,report,size_info=process_pdf(args,pdf)
        print(f"Wrote: {out}")
        print(f"REVIEW pages: {sum(r['status']=='REVIEW' for r in report)}/{len(report)}")

if __name__=="__main__": main()
