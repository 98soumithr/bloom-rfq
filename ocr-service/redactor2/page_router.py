"""
Pass 0: per-page routing. No model calls, fully deterministic.

Every threshold here came from profiling 194 pages across 11 real Bloom RFQs.
The two axes are independent, which the corpus proved: Four Seasons Telluride
is 28/28 healthy text AND 9 multi-column pages, so text health cannot decide
whether spatial reading is needed.

  axis 1  text health   -> can we read characters at all?
  axis 2  layout        -> can we trust label:value adjacency?

Lanes:
  TEXT      healthy single-column text. Parse from the text layer.
  OCR       no usable text layer. Render at 300dpi and OCR, then re-route.
  VISION    characters readable but field association is spatial
            (multi-column tables). Send the page image to the model.
  DRAWING   vector-heavy sheet. Dimensions and callouts, model reads image.
  SKIP      cover, abbreviations, boilerplate. Carries no item data.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

# ---------------------------------------------------------------------------
# Thresholds (measured, see module docstring)
# ---------------------------------------------------------------------------

CID_HITS_MIN = 5          # (cid:NN) occurrences that condemn a text layer
MIN_TOKENS_TO_JUDGE = 40  # below this a page is too short to score
VOWEL_RATIO_FLOOR = 0.55  # real English words carry vowels
MULTICOL_MIN = 4          # >=4 column bands means label:value adjacency is lost
DRAWING_CURVES_MIN = 400  # vector primitives that mark a drawing sheet
SCHEDULE_CODES_MIN = 3    # distinct item codes on one page (Hyatt lists 3)
BOILERPLATE_MAX_TOKENS = 25
OCR_DPI = 300

CID_RE = re.compile(r"\(cid:\d+\)")
CODE_RE = re.compile(r"\b[A-Z]{2,6}[- ]?\d{2,4}(?:[.\-][A-Z0-9]{1,5})*\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+")
# OCR invents code-shaped noise ('SOO0000' from a drawing scale bar), and
# email locals look like codes ('RGH333' from RGH333@RCN.COM). Both would
# otherwise mint phantom items.
CODE_REJECT = re.compile(r"(.)\1{3,}|^[A-Z]+0{3,}$")


# Words that precede a number in ordinary English and are NOT item codes.
# 'CUSTOM 51', 'SUITE 406', 'WITH 44' all matched the code pattern on real
# pages. This list keeps them out of the routing signal.
CODE_STOPWORDS = frozenset("""
suite custom with page item qty each type series job date rev revision
floor floors total room rooms note notes model number phone fax
""".split())


def find_codes(text: str) -> list[str]:
    """Code-SHAPED tokens, for routing signals only.

    This is NOT the item roster. Real codes in this corpus include
    'PA-214L-CUST-LT', 'CA01 - 900', 'KMDL-503.1-LT' and 'MR-LT-500' -- no
    regex covers that set without also matching ordinary prose. Identifying
    items is label-anchored model work in Pass 1. All this function does is
    tell the router how code-dense a page looks.
    """
    masked = EMAIL_RE.sub(" ", text)
    out = []
    for candidate in CODE_RE.findall(masked):
        if CODE_REJECT.search(candidate.replace("-", "")):
            continue
        if not re.search(r"\d", candidate):
            continue
        head = re.split(r"[- ]", candidate)[0].lower()
        if head in CODE_STOPWORDS:
            continue
        out.append(candidate)
    return sorted(set(out))
LABEL_RE = re.compile(r"^[ \t]*[A-Z][A-Z0-9 /&#.\'\"()\-]{2,45}:", re.MULTILINE)
WORD_RE = re.compile(r"[A-Za-z]{2,}")

STOPWORDS = frozenset("""
the and to of for be or with is in all must at by from shall prior item
finish lighting manufacturer fixture quantity description project notes
material shade mounting refer drawing custom metal glass wall ceiling
""".split())

SKIP_HINTS = ("abbreviation", "table of contents", "index", "preamble",
              "general conditions", "cover")


@dataclass
class PageProfile:
    number: int
    lane: str
    health: str
    score: float
    chars: int
    tokens: int
    columns: int
    vectors: int
    images: int
    code_hints: list[str] = field(default_factory=list)
    labels: int = 0
    text: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = self.__dict__.copy()
        data.pop("text")
        return data


# ---------------------------------------------------------------------------
# Axis 1: text health
# ---------------------------------------------------------------------------

def _score(text: str) -> tuple[float, float, float, int]:
    words = WORD_RE.findall(text)
    total = len(words)
    if total == 0:
        return 0.0, 0.0, 0.0, 0
    lowered = [w.lower() for w in words]
    vowel_ratio = sum(1 for w in lowered if re.search(r"[aeiou]", w)) / total
    stop_ratio = sum(1 for w in lowered if w in STOPWORDS) / total
    score = round(0.6 * vowel_ratio + 0.4 * min(stop_ratio * 10, 1.0), 3)
    return score, vowel_ratio, stop_ratio, total


def try_offset_decode(text: str) -> tuple[str, int] | None:
    """Recover a uniform byte-offset cipher.

    Hotel Renew's producer emits every character shifted by exactly +31:
    ')PUFM' is 'Hotel'. Detected and undone for free, which saved 14 of that
    document's 25 pages from a render-and-OCR round trip. Deliberately tried
    BEFORE OCR, and OCR still backs it up -- a fixed offset is a quirk of one
    producer, not a property to depend on.
    """
    best: tuple[str, int] | None = None
    best_score = 0.0
    for offset in range(-64, 65):
        if offset == 0:
            continue
        try:
            candidate = "".join(
                chr(ord(c) + offset) if 0x01 <= ord(c) <= 0x7E else c
                for c in text
            )
        except ValueError:
            continue
        score, vowels, stops, total = _score(candidate)
        if total < MIN_TOKENS_TO_JUDGE:
            continue
        if vowels >= 0.6 and stops >= 0.02 and score > best_score:
            best_score, best = score, (candidate, offset)
    return best


def assess_text(text: str) -> tuple[str, float, int, list[str]]:
    """Return (health, score, tokens, notes). Run on plain extract_text()."""
    notes: list[str] = []
    stripped = text.strip()

    if not stripped:
        return "empty", 0.0, 0, notes

    cids = len(CID_RE.findall(text))
    if cids > CID_HITS_MIN:
        notes.append(f"font has no ToUnicode CMap ({cids} cid refs)")
        return "cid_broken", 0.0, 0, notes

    score, vowels, stops, tokens = _score(text)

    if tokens < MIN_TOKENS_TO_JUDGE:
        # Continuation fragments like Orleans' 56-char page carrying only
        # 'OVERALL DIMENSIONS ... LF 1101'. Too short to score; scoring them
        # produced 7 false OCR referrals across the corpus.
        notes.append("too short to score, accepted as-is")
        return "too_short", score, tokens, notes

    if vowels < VOWEL_RATIO_FLOOR:
        return "garbled", score, tokens, notes

    return "healthy", score, tokens, notes


# ---------------------------------------------------------------------------
# Axis 2: layout
# ---------------------------------------------------------------------------

def count_columns(page) -> int:
    words = page.extract_words() or []
    if len(words) < 20:
        return 0
    bins = [0] * 40
    for word in words:
        bins[min(int(word["x0"] / page.width * 40), 39)] += 1
    runs, empty, in_run = 0, 0, False
    for count in bins:
        if count > 1:
            if not in_run:
                runs += 1
                in_run = True
            empty = 0
        else:
            empty += 1
            if empty >= 2:
                in_run = False
    return runs


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def ocr_page(pdf_path: str | Path, number: int, dpi: int = OCR_DPI) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "pg"
        subprocess.run(
            ["pdftoppm", "-f", str(number), "-l", str(number), "-r", str(dpi),
             "-png", str(pdf_path), str(stem)],
            check=True, capture_output=True,
        )
        images = sorted(Path(tmp).glob("pg*.png"))
        if not images:
            return ""
        result = subprocess.run(
            ["tesseract", str(images[0]), "-", "--psm", "6"],
            check=False, capture_output=True, text=True,
        )
        return result.stdout


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _pick_lane(health: str, columns: int, vectors: int, tokens: int,
               codes: list[str], labels: int, text: str) -> str:
    lowered = text.lower()
    if health in ("healthy", "too_short"):
        if tokens <= BOILERPLATE_MAX_TOKENS and not codes:
            return "SKIP"
        if any(hint in lowered for hint in SKIP_HINTS) and not codes:
            return "SKIP"
    if health in ("empty", "cid_broken", "garbled"):
        return "OCR"
    if vectors > DRAWING_CURVES_MIN:
        return "DRAWING"
    if columns >= MULTICOL_MIN:
        # Characters are readable but woven across columns. Ameristar's OCR
        # gives every word and attaches none of them to the right field.
        return "VISION"
    return "TEXT"


def route_pdf(path: str | Path, *, do_ocr: bool = True) -> list[PageProfile]:
    path = Path(path)
    profiles: list[PageProfile] = []

    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            health, score, tokens, notes = assess_text(text)

            if health in ("cid_broken", "garbled"):
                recovered = try_offset_decode(text)
                if recovered:
                    text, offset = recovered
                    notes.append(f"recovered via uniform offset {offset:+d}")
                    health, score, tokens, extra = assess_text(text)
                    notes.extend(extra)

            if health in ("empty", "cid_broken", "garbled") and do_ocr:
                ocr_text = ocr_page(path, number)
                ocr_health, ocr_score, ocr_tokens, _ = assess_text(ocr_text)
                if ocr_health in ("healthy", "too_short") and ocr_tokens > 5:
                    text, health, score, tokens = (
                        ocr_text, "ocr_" + ocr_health, ocr_score, ocr_tokens)
                    notes.append(f"OCR recovered {ocr_tokens} tokens at {OCR_DPI}dpi")
                else:
                    notes.append("OCR produced nothing usable")

            columns = count_columns(page)
            vectors = len(page.curves) + len(page.lines) + len(page.rects)
            codes = find_codes(text)
            labels = len(LABEL_RE.findall(text))

            effective = health.replace("ocr_", "")
            lane = _pick_lane(effective, columns, vectors, tokens, codes,
                              labels, text)
            if health.startswith("ocr_") and lane == "TEXT":
                # OCR text is readable but loses table geometry; a page that
                # needed OCR and looks tabular still goes to VISION.
                if columns >= MULTICOL_MIN or len(codes) >= SCHEDULE_CODES_MIN:
                    lane = "VISION"

            profiles.append(PageProfile(
                number=number, lane=lane, health=health, score=score,
                chars=len(text), tokens=tokens, columns=columns,
                vectors=vectors, images=len(page.images), code_hints=codes,
                labels=labels, text=text, notes=notes,
            ))

    return profiles


def detect_schedule_pages(profiles: list[PageProfile]) -> list[int]:
    """Pages listing many items at once. These are the authoritative source
    for the item roster and often the ONLY source of quantity -- Hyatt's
    PF-400 spec page has no quantity, the 14 lives in the schedule."""
    found = []
    for profile in profiles:
        if profile.lane == "SKIP":
            continue
        if len(profile.code_hints) >= SCHEDULE_CODES_MIN and profile.labels < 6:
            found.append(profile.number)
    return found


def geometry_rhythm(profiles: list[PageProfile]) -> int | None:
    """Detect a fixed pages-per-item rhythm for documents with no readable
    codes. Pierre & Co repeats 6-image/1900-vector, 3-image/530,
    4-image/251 exactly eight times across 24 pages."""
    signature = [(p.images, p.vectors // 250) for p in profiles]
    for period in (2, 3, 4, 5):
        if len(signature) < period * 3:
            continue
        if all(signature[i] == signature[i % period]
               for i in range(len(signature) - len(signature) % period)):
            return period
    return None
