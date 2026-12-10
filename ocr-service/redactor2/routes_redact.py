"""
routes_redact.py — exposes redact_spec.py as HTTP endpoints on the ocr-service.

Mounted alongside the existing /health and /ocr routes. Uses the same
multipart field name ("file") as /ocr so n8n calls stay consistent.

Endpoints:
    GET  /redact/health   deps + config check, no work done
    POST /redact          returns JSON: base64 PDF + full run report
    POST /redact/pdf      returns the redacted PDF bytes directly

Why /redact returns JSON rather than a file: the run report carries the
per-page confidence flags. Fail-loud needs those in the same response n8n
branches on, otherwise a flagged page can silently reach the FACTORY folder.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from redact_spec import run as run_redaction

router = APIRouter()

CONFIG_PATH = Path(os.environ.get("REDACT_CONFIG", "/app/redact_config.json"))
MAX_UPLOAD_BYTES = int(os.environ.get("REDACT_MAX_BYTES", 60 * 1024 * 1024))


def _load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Config not found at {CONFIG_PATH}. No firm or brand terms "
                   "loaded, so redaction would silently under-redact. Refusing to run.",
        )
    try:
        return json.loads(CONFIG_PATH.read_text())
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Config is not valid JSON: {exc}")


@router.get("/redact/health")
def redact_health() -> JSONResponse:
    """Confirm every dependency is present before anyone tries a real document."""
    status: dict = {"ok": True, "checks": {}}

    try:
        import pytesseract
        status["checks"]["pytesseract"] = pytesseract.get_tesseract_version().__str__()
    except Exception as exc:  # noqa: BLE001
        status["checks"]["pytesseract"] = f"FAIL: {exc}"
        status["ok"] = False

    try:
        import PIL
        status["checks"]["pillow"] = PIL.__version__
    except Exception as exc:  # noqa: BLE001
        status["checks"]["pillow"] = f"FAIL: {exc}"
        status["ok"] = False

    status["checks"]["pdftoppm"] = shutil.which("pdftoppm") or "FAIL: not on PATH"
    if not shutil.which("pdftoppm"):
        status["ok"] = False

    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
            status["checks"]["config"] = {
                "path": str(CONFIG_PATH),
                "design_firms": len(cfg.get("design_firms", [])),
                "manufacturers": len(cfg.get("manufacturers", [])),
                "keep_terms": len(cfg.get("keep_terms", [])),
            }
        except Exception as exc:  # noqa: BLE001
            status["checks"]["config"] = f"FAIL: {exc}"
            status["ok"] = False
    else:
        status["checks"]["config"] = f"FAIL: missing at {CONFIG_PATH}"
        status["ok"] = False

    return JSONResponse(status, status_code=200 if status["ok"] else 503)


def _process(upload: UploadFile, api_key: str | None = None) -> tuple[dict, Path, Path]:
    """Shared work for both POST routes. Caller owns cleanup of the temp dir."""
    name = (upload.filename or "").lower()
    if not name.endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF input is accepted.")

    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload is {len(raw)} bytes, limit is {MAX_UPLOAD_BYTES}.",
        )

    cfg = _load_config()
    # n8n supplies the key via header when the container env has none.
    # Never logged, never written to disk, dropped with the config dict.
    if api_key:
        cfg["_api_key"] = api_key
    tmp = Path(tempfile.mkdtemp(prefix="redact_"))
    src = tmp / Path(upload.filename).name
    src.write_bytes(raw)

    try:
        summary = run_redaction(src, tmp / "out", cfg)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(tmp, ignore_errors=True)
        # Loud, specific failure. Never return 200 on a redaction error - a
        # caller treating that as success would ship an unredacted document.
        raise HTTPException(status_code=500, detail=f"Redaction failed: {type(exc).__name__}: {exc}")

    return summary, Path(summary["output_pdf"]), tmp


@router.post("/redact")
def redact(
    file: UploadFile = File(...),
    x_anthropic_key: str | None = Header(default=None),
) -> JSONResponse:
    summary, out_pdf, tmp = _process(file, x_anthropic_key)
    try:
        payload = {
            "filename": file.filename,
            "pages": summary["pages"],
            "regions_removed": summary["regions_removed"],
            "removed_by_kind": summary["removed_by_kind"],
            "pages_needing_review": summary["pages_needing_review"],
            "review_required": bool(summary["pages_needing_review"]),
            "permanence_check": summary["permanence_check"],
            "input_bytes": summary["input_bytes"],
            "output_bytes": summary["output_bytes"],
            "size_ratio": summary["size_ratio"],
            "page_reports": summary["page_reports"],
            "pdf_base64": base64.b64encode(out_pdf.read_bytes()).decode(),
        }
        return JSONResponse(payload)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _ascii_header(value: str) -> str:
    """HTTP headers are latin-1 only. Report text contains em-dashes, which
    raise UnicodeEncodeError inside Starlette if passed through untouched."""
    return (
        str(value)
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .encode("ascii", "replace")
        .decode("ascii")
    )


@router.post("/redact/pdf")
def redact_pdf(
    file: UploadFile = File(...),
    x_anthropic_key: str | None = Header(default=None),
) -> Response:
    summary, out_pdf, tmp = _process(file, x_anthropic_key)
    try:
        data = out_pdf.read_bytes()
        return Response(
            content=data,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{out_pdf.name}"',
                # Surfaced in headers so a caller taking the raw PDF path can
                # still see the fail-loud signal without a second request.
                "X-Redact-Regions-Removed": str(summary["regions_removed"]),
                "X-Redact-Review-Required": str(bool(summary["pages_needing_review"])).lower(),
                "X-Redact-Pages-Flagged": ",".join(map(str, summary["pages_needing_review"])) or "none",
                "X-Redact-Permanence": _ascii_header(
                    summary["permanence_check"].get("verdict", "unknown")
                ),
            },
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Vision-in-the-loop endpoints.
#
# n8n owns the Anthropic call (its credential, its ZDR settings), so no key is
# handled here. Flow:
#     1. POST /redact/pages   -> page PNGs as base64
#     2. n8n sends each image to Claude, which returns regions to cover
#     3. POST /redact/apply   -> those regions PLUS the deterministic passes
#
# Regions are NORMALISED (0.0-1.0) so n8n never has to reason about pixels and
# the same coordinates survive a DPI change.
# ---------------------------------------------------------------------------

from typing import Any as _Any

from fastapi import Body
from pdf2image import convert_from_path as _convert
from PIL import Image as _Image, ImageDraw as _ImageDraw

import re as _re
import pytesseract as _pytesseract
from pytesseract import Output as _Output

import redact_spec as _rs


@router.post("/redact/pages")
def redact_pages(
    file: UploadFile = File(...),
    dpi: int = 150,
) -> JSONResponse:
    """
    Rasterise and return page images for Vision inspection. Deliberately does no
    redaction — this is the 'show Claude the page' half. Default 150 dpi keeps
    the payload sane; Vision reads letterspaced logos fine at this size.
    """
    name = (file.filename or "").lower()
    if not name.endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF input is accepted.")

    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")

    tmp = Path(tempfile.mkdtemp(prefix="pages_"))
    try:
        src = tmp / "in.pdf"
        src.write_bytes(raw)
        pages = _convert(str(src), dpi=dpi)

        out = []
        for n, img in enumerate(pages, start=1):
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "PNG", optimize=True)
            out.append({
                "page": n,
                "width": img.width,
                "height": img.height,
                "orientation": "landscape" if img.width > img.height else "portrait",
                "png_base64": base64.b64encode(buf.getvalue()).decode(),
            })

        return JSONResponse({
            "filename": file.filename,
            "pages": len(out),
            "dpi": dpi,
            "pdf_base64": base64.b64encode(raw).decode(),
            "page_images": out,
        })
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@router.post("/redact/apply")
def redact_apply(payload: dict = Body(...)) -> JSONResponse:
    """
    Apply Vision-supplied regions together with the deterministic passes.

    Body:
      pdf_base64  the original PDF
      regions     [{page:int, x0,y0,x1,y1: float 0-1, label:str, confidence:str}]
      filename    optional

    Vision regions are unioned with the config/label/geometric hits rather than
    replacing them. Both detectors miss different things, so running only one
    would reintroduce a class of silent miss.
    """
    b64 = payload.get("pdf_base64")
    if not b64:
        raise HTTPException(status_code=400, detail="pdf_base64 is required.")

    regions = payload.get("regions") or []
    if not isinstance(regions, list):
        raise HTTPException(status_code=400, detail="regions must be a list.")

    cfg = _load_config()
    dpi = int(cfg.get("render_dpi", 200))
    out_dpi = int(cfg.get("output_dpi", 150))
    quality = int(cfg.get("jpeg_quality", 72))
    pad = int(cfg.get("box_padding_px", 4))

    tmp = Path(tempfile.mkdtemp(prefix="apply_"))
    try:
        src = tmp / (payload.get("filename") or "input.pdf")
        try:
            src.write_bytes(base64.b64decode(b64))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"pdf_base64 did not decode: {exc}")

        pages = _convert(str(src), dpi=dpi)
        redactor = _rs.SpecRedactor({**cfg, "use_claude": False})

        by_page: dict[int, list] = {}
        for r in regions:
            try:
                p = int(r["page"])
                box = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"Bad region {r!r}: {exc}")
            if not all(0.0 <= v <= 1.0 for v in box):
                raise HTTPException(
                    status_code=400,
                    detail=f"Region coords must be normalised 0-1, got {box}",
                )
            by_page.setdefault(p, []).append({**r, "_box": box})

        out_pages, reports = [], []
        for n, img in enumerate(pages, start=1):
            red, rep = redactor.process_page(img, n)

            vhits = by_page.get(n, [])
            if vhits:
                draw = _ImageDraw.Draw(red)
                for v in vhits:
                    x0, y0, x1, y1 = v["_box"]
                    label = v.get("label", "?")
                    claimed = (v.get("text") or "").strip()

                    l = int(min(x0, x1) * red.width)
                    t = int(min(y0, y1) * red.height)
                    r_ = int(max(x0, x1) * red.width)
                    b_ = int(max(y0, y1) * red.height)
                    if r_ <= l or b_ <= t:
                        rep.flags.append(
                            f"VISION_REGION_DEGENERATE {label} - zero area, NOT covered."
                        )
                        continue

                    # Vision estimates position; it does not measure. Treat the
                    # returned box as a SEARCH REGION and let OCR supply the
                    # actual coordinates. Painting Vision's box directly is what
                    # produced boxes over headings, photos and adjacent columns.
                    painted = False
                    if claimed:
                        pad = int(max(red.width, red.height) * 0.02)
                        sl, st = max(0, l - pad), max(0, t - pad)
                        sr, sb = min(red.width, r_ + pad), min(red.height, b_ + pad)
                        crop = img.crop((sl, st, sr, sb))
                        try:
                            data = _pytesseract.image_to_data(
                                crop, output_type=_Output.DICT)
                        except Exception:  # noqa: BLE001
                            data = None

                        if data:
                            # Match against WORDS of the claimed text, not against
                            # the concatenated string. "token in RYANHUBERT" also
                            # matches "BE", which covered a word in the fixture
                            # description - over-redaction of exactly the kind
                            # this refinement exists to prevent.
                            want_words = {
                                _re.sub(r"[^A-Z0-9]", "", w.upper())
                                for w in claimed.split()
                            }
                            want_words = {w for w in want_words if len(w) >= 3}
                            boxes = []
                            for i, tok in enumerate(data["text"]):
                                tk = _re.sub(r"[^A-Z0-9]", "", (tok or "").upper())
                                if tk and len(tk) >= 3 and tk in want_words:
                                    boxes.append((
                                        sl + data["left"][i], st + data["top"][i],
                                        sl + data["left"][i] + data["width"][i],
                                        st + data["top"][i] + data["height"][i],
                                    ))
                            if boxes:
                                m = 2   # single small margin, not double padding
                                for (bl, bt, br, bb) in boxes:
                                    draw.rectangle(
                                        [max(0, bl - m), max(0, bt - m),
                                         min(red.width, br + m),
                                         min(red.height, bb + m)],
                                        fill=(0, 0, 0),
                                    )
                                painted = True
                                rep.flags.append(
                                    f"VISION_REFINED {label} - matched {len(boxes)} "
                                    f"word box(es) by OCR inside the region."
                                )

                    if not painted:
                        # OCR could not confirm the claimed text inside the
                        # region. Painting anyway is how photos and headings got
                        # destroyed. Flag it for a human instead.
                        rep.flags.append(
                            f"VISION_UNVERIFIED {label} text={claimed[:40]!r} - the "
                            "claimed text was not found by OCR inside the region, "
                            "so nothing was covered there. CHECK THIS PAGE."
                        )

            rep.flags = [f for f in rep.flags if "CLAUDE_PASS_DISABLED" not in f]
            if not vhits:
                rep.flags.append(
                    f"NO_VISION_REGIONS for page {n} - either the page genuinely "
                    "has none, or the Vision step failed. Verify manually."
                )

            out_pages.append(red)
            reports.append(rep)

        scale = out_dpi / dpi
        if scale < 1.0:
            out_pages = [
                p.resize((max(1, int(p.width * scale)), max(1, int(p.height * scale))),
                         _Image.LANCZOS)
                for p in out_pages
            ]

        out_pdf = tmp / "redacted.pdf"
        out_pages[0].save(out_pdf, "PDF", save_all=True,
                          append_images=out_pages[1:], resolution=out_dpi,
                          quality=quality, optimize=True)

        det_total = sum(len(r.hits) for r in reports)
        by_kind: dict[str, int] = {}
        for r in reports:
            for h in r.hits:
                by_kind[h.kind] = by_kind.get(h.kind, 0) + 1

        return JSONResponse({
            "filename": payload.get("filename"),
            "pages": len(reports),
            "deterministic_regions": det_total,
            "deterministic_by_kind": by_kind,
            "vision_regions": len(regions),
            "vision_by_page": {str(k): len(v) for k, v in by_page.items()},
            "regions_removed": det_total + len(regions),
            "pages_needing_review": [r.page for r in reports if r.flags],
            "review_required": any(r.flags for r in reports),
            "permanence_check": _rs.verify_no_text_layer(out_pdf),
            "input_bytes": src.stat().st_size,
            "output_bytes": out_pdf.stat().st_size,
            "size_ratio": round(out_pdf.stat().st_size / max(1, src.stat().st_size), 2),
            "page_reports": [
                {"page": r.page, "words": r.word_count,
                 "mean_confidence": r.mean_confidence,
                 "deterministic_hits": len(r.hits),
                 "vision_hits": len(by_page.get(r.page, [])),
                 "flags": r.flags}
                for r in reports
            ],
            "pdf_base64": base64.b64encode(out_pdf.read_bytes()).decode(),
        })
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
