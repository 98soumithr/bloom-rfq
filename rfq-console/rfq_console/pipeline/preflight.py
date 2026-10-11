"""Stage 3 — preflight: cheap, safe measurements of every PDF and image.

Per PDF: bytes, page count, each page's size in points and megapixels at 300 dpi,
text layer, encrypted / corrupt. Sets the safe-mode flag or holds the file.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .context import RunContext, elapsed_ms

import logging

logging.getLogger("pypdf").setLevel(logging.ERROR)  # damaged PDFs are reported in the console instead

TEXT_PAGES = 3
MAX_SIZE_SCAN_PAGES = 5000


def mp_at_300dpi(w_pt: float, h_pt: float) -> float:
    return (w_pt / 72.0 * 300.0) * (h_pt / 72.0 * 300.0) / 1e6


def inspect_pdf(path: Path) -> dict:
    """Measure a PDF without rendering it. Never raises; problems are reported in the dict."""
    import pypdfium2 as pdfium

    info: dict = {"bytes": path.stat().st_size, "pages": 0, "page_sizes": [], "max_mp": 0.0,
                  "has_text": False, "encrypted": False, "corrupt": False, "error": None, "text": ""}
    try:
        from pypdf import PdfReader

        info["encrypted"] = bool(PdfReader(str(path), strict=False).is_encrypted)
    except Exception:
        pass  # pdfium below is the authority on readability
    try:
        pdf = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        msg = str(exc)
        if "password" in msg.lower():
            info["encrypted"] = True
            info["error"] = "The PDF is password-protected and cannot be opened."
        else:
            info["corrupt"] = True
            info["error"] = f"The PDF is damaged or not a real PDF ({msg})."
        return info
    try:
        n = len(pdf)
        info["pages"] = n
        sizes = []
        texts = []
        for i in range(min(n, MAX_SIZE_SCAN_PAGES)):
            page = pdf[i]
            try:
                w, h = page.get_size()
                mp = mp_at_300dpi(w, h)
                sizes.append({"page": i + 1, "w_pt": round(w, 1), "h_pt": round(h, 1), "mp_300dpi": round(mp, 1)})
                if i < TEXT_PAGES:
                    tp = page.get_textpage()
                    try:
                        texts.append(tp.get_text_range())
                    finally:
                        tp.close()
            finally:
                page.close()
        info["max_mp"] = max((s["mp_300dpi"] for s in sizes), default=0.0)
        # Keep the size list compact for huge documents: first 50 + the largest pages.
        if len(sizes) > 60:
            largest = sorted(sizes, key=lambda s: -s["mp_300dpi"])[:10]
            info["page_sizes"] = sizes[:50] + [s for s in largest if s["page"] > 50]
            info["page_sizes_truncated"] = True
        else:
            info["page_sizes"] = sizes
        info["text"] = "\n\f".join(texts)
        info["has_text"] = len("".join(info["text"].split())) >= 20
    except Exception as exc:
        info["corrupt"] = True
        info["error"] = f"The PDF could not be measured ({type(exc).__name__}: {exc})."
    finally:
        pdf.close()
    return info


def assess(info: dict, s) -> tuple[bool, bool, list[str]]:
    """Return (safe_mode, held, reasons)."""
    reasons = []
    held = False
    if info.get("pages", 0) > s.hard_stop_pages:
        held = True
        reasons.append(f"{info['pages']} pages (hard limit {s.hard_stop_pages})")
    if info.get("max_mp", 0) > s.hard_stop_mp:
        held = True
        reasons.append(f"a page of {info['max_mp']:,.0f} MP at 300 dpi (hard limit {s.hard_stop_mp:,.0f} MP)")
    safe = False
    if not held:
        if info.get("bytes", 0) > s.safe_mode_bytes:
            safe = True
            reasons.append(f"{info['bytes'] / 1e6:,.1f} MB (> {s.safe_mode_bytes / 1e6:,.0f} MB)")
        if info.get("pages", 0) > s.safe_mode_pages:
            safe = True
            reasons.append(f"{info['pages']} pages (> {s.safe_mode_pages})")
        if info.get("max_mp", 0) > s.safe_mode_mp:
            safe = True
            reasons.append(f"a page of {info['max_mp']:,.0f} MP (> {s.safe_mode_mp:,.0f} MP)")
    return safe, held, reasons


def run(ctx: RunContext) -> dict:
    s = ctx.settings
    db = ctx.db
    results = {}
    ctx.text_dir.mkdir(parents=True, exist_ok=True)
    for f in db.run_files(ctx.run_id):
        kind = f["kind"]
        if kind not in ("pdf", "image"):
            continue
        path = ctx.run_dir / f["rel_path"] if f["rel_path"] else None
        if not path or not path.exists():
            continue
        t0 = time.monotonic()
        if kind == "pdf":
            info = inspect_pdf(path)
            text = info.pop("text", "")
            (ctx.text_dir / f"{f['id']}.txt").write_text(text, encoding="utf-8")
        else:
            w, h = f["width"] or 0, f["height"] or 0
            info = {"bytes": f["size"], "pages": 1, "max_mp": round(w * h / 1e6, 2),
                    "page_sizes": [{"page": 1, "w_px": w, "h_px": h}], "has_text": False,
                    "encrypted": False, "corrupt": not (w and h), "error": None if (w and h) else "Image header unreadable."}
        safe, held, reasons = assess(info, s) if not info.get("error") else (False, False, [])
        action = None
        if info.get("error"):
            action = "unreadable"
        elif held:
            action = "held for review (too heavy)"
        info["safe_mode"] = safe
        info["held"] = held
        info["reasons"] = reasons
        db.update("files", f["id"], pages=info.get("pages"), max_mp=info.get("max_mp"),
                  preflight=json.dumps(info), safe_mode=1 if safe else 0,
                  held=1 if (held or info.get("error")) else 0,
                  **({"action": action} if action else {}),
                  **({"note": info["error"]} if info.get("error") else {}))
        msg = (f"{f['name']}: {info.get('pages', 0)} page(s), max {info.get('max_mp', 0):,.1f} MP"
               + (", text layer" if info.get("has_text") else ", no text layer" if kind == "pdf" else "")
               + (f"; SAFE MODE ({'; '.join(reasons)})" if safe else "")
               + (f"; HELD ({'; '.join(reasons)})" if held else "")
               + (f"; {info['error']}" if info.get("error") else ""))
        ctx.log(msg, stage="preflight", file_id=f["id"], duration_ms=elapsed_ms(t0),
                level="warn" if (held or safe or info.get("error")) else "info")
        results[str(f["id"])] = {k: v for k, v in info.items() if k != "page_sizes"}
    return {"files": results,
            "safe_mode_files": [k for k, v in results.items() if v.get("safe_mode")],
            "held_files": [k for k, v in results.items() if v.get("held")],
            "unreadable_files": [k for k, v in results.items() if v.get("error")]}


def summary_line(out: dict) -> str:
    n = len(out.get("files", {}))
    parts = [f"{n} file(s) measured"]
    if out.get("safe_mode_files"):
        parts.append(f"{len(out['safe_mode_files'])} in safe mode")
    if out.get("held_files"):
        parts.append(f"{len(out['held_files'])} held")
    if out.get("unreadable_files"):
        parts.append(f"{len(out['unreadable_files'])} unreadable")
    return ", ".join(parts)
