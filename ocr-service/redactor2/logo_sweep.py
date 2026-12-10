"""
Second-pass logo sweep.

The redactor's deterministic passes are OCR-driven: they find words, labelled
fields, addresses, repeating margin marks. A FLATTENED logo -- artwork with no
text layer and nothing OCR recognises -- has no words to find, so passes 2-4
cannot see it. That is what the engine's optional Ollama pass was for, and it is
off here because there is no Ollama on this server.

Worse, the leak report cannot see it either: residual_check re-OCRs the redacted
page and reports what it can READ. A logo OCR never recognised does not appear
as a leak, so the page reports PASS with the logo still on it.

This pass closes that specific gap and nothing else. It runs AFTER the redactor,
on the redacted output, and only ever adds white boxes -- it can never undo an
existing redaction.

    POST /redactor/logo-sweep    PDF in, swept PDF + what was painted, out

Guardrails, because this removes content from a document a factory quotes from:

  * area cap      a box over MAX_BOX_AREA of the page is refused. Logos are
                  small; a large box is the model having misunderstood the
                  question, and painting it would eat a drawing.
  * count cap     more than MAX_BOXES on one page is refused wholesale. Real
                  pages carry one or two marks.
  * text guard    a box covering more than MAX_WORDS_UNDER OCR-readable words is
                  refused -- that is a text block, not a logo.
  * fail open     any error, timeout or unparseable reply leaves the page
                  untouched. Never damage a page because an API hiccupped.

Everything painted and everything refused is reported, so the scoring report can
say what happened and a human can check the review copy.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re

import pypdfium2 as pdfium
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw

MODEL = os.environ.get("VISION_MODEL", "claude-sonnet-4-6")
RENDER_DPI = int(os.environ.get("SWEEP_DPI", "150"))
OUT_DPI = int(os.environ.get("SWEEP_OUT_DPI", "200"))
TIMEOUT = 40.0

MAX_BOX_AREA = 0.06      # 6% of the page
MAX_BOXES = 6
MAX_WORDS_UNDER = 6
PAD_FRAC = 0.012         # grow each box slightly; model coords are approximate

PROMPT = (
    "This is a page from a lighting specification that has already been "
    "redacted. Some company logos may still be visible because they are "
    "artwork rather than text, so the text-based redaction could not find them.\n\n"
    "Find any remaining COMPANY LOGO, WORDMARK or BRAND EMBLEM: a design firm's "
    "mark, a procurement company's mark, a manufacturer's logo, a studio "
    "signature block.\n\n"
    "Do NOT report: the fixture itself, product photographs, technical "
    "drawings, dimension callouts, tables, body text, page numbers, or plain "
    "labels such as NOTES or QUANTITY.\n\n"
    "Reply with JSON only, no prose:\n"
    '{"logos":[{"x0":0.0,"y0":0.0,"x1":0.0,"y1":0.0,"what":"short description"}]}\n'
    "Coordinates are fractions of page width and height, origin top-left. "
    "If there are none, reply {\"logos\":[]}."
)

router = APIRouter()


def _ask(png: bytes) -> tuple[list[dict], str | None]:
    """Ask Claude for logo boxes. Returns (boxes, error)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return [], "no ANTHROPIC_API_KEY"
    try:
        import httpx

        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": MODEL, "max_tokens": 700,
                  "messages": [{"role": "user", "content": [
                      {"type": "image", "source": {
                          "type": "base64", "media_type": "image/png",
                          "data": base64.b64encode(png).decode()}},
                      {"type": "text", "text": PROMPT}]}]},
            timeout=TIMEOUT)
        r.raise_for_status()
        text = "".join(b.get("text", "") for b in r.json().get("content", [])
                       if b.get("type") == "text")
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return [], "no JSON in reply"
        return json.loads(m.group(0)).get("logos", []) or [], None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"[:160]


def _words_under(img: Image.Image, box: tuple[int, int, int, int]) -> int:
    """How many readable words sit under this box. A text block is not a logo."""
    try:
        import pytesseract

        crop = img.crop(box)
        if min(crop.size) < 20:
            return 0
        d = pytesseract.image_to_data(crop.convert("RGB"), config="--psm 6",
                                      timeout=15,
                                      output_type=pytesseract.Output.DICT)
        n = 0
        for t, c in zip(d["text"], d["conf"]):
            t = str(t).strip()
            try:
                c = float(c)
            except (TypeError, ValueError):
                continue
            alpha = sum(ch.isalpha() for ch in t)
            if c >= 60 and alpha >= 3 and alpha / max(1, len(t)) >= 0.6:
                n += 1
        return n
    except Exception:
        return 0


@router.get("/redactor/logo-sweep/health")
def health() -> dict:
    return {"ok": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "model": MODEL, "render_dpi": RENDER_DPI,
            "max_box_area": MAX_BOX_AREA, "max_boxes": MAX_BOXES}


@router.post("/redactor/logo-sweep")
async def sweep(file: UploadFile = File(...), dpi: int = Form(OUT_DPI)):
    """Paint over logos the text-based redaction could not see."""
    data = await file.read()
    painted: list[dict] = []
    refused: list[dict] = []
    errors: list[str] = []

    try:
        src = pdfium.PdfDocument(data)
    except Exception as exc:
        return JSONResponse(status_code=400,
                            content={"ok": False, "error": f"cannot open: {exc}"})

    pages_out: list[Image.Image] = []
    try:
        for i in range(len(src)):
            page = src[i]
            big = page.render(scale=dpi / 72).to_pil().convert("RGB")
            small = page.render(scale=RENDER_DPI / 72).to_pil().convert("RGB")

            buf = io.BytesIO()
            small.save(buf, format="PNG", optimize=True)
            boxes, err = _ask(buf.getvalue())
            if err:
                errors.append(f"page {i + 1}: {err}")

            if len(boxes) > MAX_BOXES:
                refused.append({"page": i + 1, "why": f"{len(boxes)} boxes proposed, cap is {MAX_BOXES}"})
                boxes = []

            draw = ImageDraw.Draw(big)
            W, H = big.size
            for b in boxes:
                try:
                    x0, y0 = float(b["x0"]), float(b["y0"])
                    x1, y1 = float(b["x1"]), float(b["y1"])
                except Exception:
                    continue
                x0, x1 = sorted((max(0.0, x0), min(1.0, x1)))
                y0, y1 = sorted((max(0.0, y0), min(1.0, y1)))
                area = (x1 - x0) * (y1 - y0)
                what = str(b.get("what", ""))[:80]

                if area <= 0 or area > MAX_BOX_AREA:
                    refused.append({"page": i + 1, "what": what,
                                    "why": f"area {area:.1%} over {MAX_BOX_AREA:.0%} cap"})
                    continue

                px = (int((x0 - PAD_FRAC) * W), int((y0 - PAD_FRAC) * H),
                      int((x1 + PAD_FRAC) * W), int((y1 + PAD_FRAC) * H))
                px = (max(0, px[0]), max(0, px[1]), min(W, px[2]), min(H, px[3]))
                if px[2] <= px[0] or px[3] <= px[1]:
                    continue

                wc = _words_under(big, px)
                if wc > MAX_WORDS_UNDER:
                    refused.append({"page": i + 1, "what": what,
                                    "why": f"{wc} words under the box, looks like text"})
                    continue

                draw.rectangle(px, fill="white")
                painted.append({"page": i + 1, "what": what,
                                "area": round(area, 4), "words_under": wc})

            pages_out.append(big)
    finally:
        src.close()

    out = io.BytesIO()
    pages_out[0].save(out, format="PDF", save_all=True,
                      append_images=pages_out[1:], resolution=dpi)
    blob = out.getvalue()

    return {
        "ok": True,
        "pages": len(pages_out),
        "painted": painted,
        "painted_count": len(painted),
        "refused": refused,
        "errors": errors,
        "size_mb": round(len(blob) / 1e6, 2),
        "over_7mb": len(blob) / 1e6 > 7.0,
        "swept_pdf_b64": base64.b64encode(blob).decode(),
    }
