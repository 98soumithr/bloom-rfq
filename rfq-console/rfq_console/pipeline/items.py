"""Item combining: code normalisation, short-code matching, body quantities with provenance."""
from __future__ import annotations

import re
from pathlib import PurePosixPath

from .classify import find_codes

SOURCE_TITLES = {"salesperson_note": "salesperson note", "client_text": "client email", "llm": "email body"}

def printed_code(code: str | None) -> str | None:
    """The item code AS PRINTED on the page - for storage, display and folder names.

    Only characters Dropbox physically rejects are substituted. Separators are never
    added or removed: `D1A` stays `D1A`, `OPT.1` stays `OPT.1`, `IH-LD111.1` stays
    `IH-LD111.1`, `A/2` becomes `A-2` because Dropbox cannot hold a slash.

    normalize_code() below is for COMPARISON ONLY - never for what the factory sees.
    """
    if not code:
        return None
    c = re.sub(r"\s+", " ", str(code).strip().upper())
    c = re.sub(r'[\\/:*?"<>|]', "-", c)
    c = c.rstrip(". ")
    return c or None



def normalize_code(code: str | None) -> str | None:
    """`DF123` -> `DF-123`, `df 123` -> `DF-123`, `GMDL-500-LT` unchanged."""
    if not code:
        return None
    c = re.sub(r"[\s_./]+", "-", str(code).strip().upper())
    c = re.sub(r"(?<=[A-Z])(?=\d)", "-", c)
    c = re.sub(r"(?<=\d)(?=[A-Z])", "-", c)
    c = re.sub(r"-{2,}", "-", c).strip("-")
    return c or None


def match_code(short: str, codes: list[str]) -> str | None:
    """Match a body code ('500', 'P101') to a known item code when the match is unique."""
    ns = normalize_code(short)
    if not ns:
        return None
    norm = {normalize_code(c): c for c in codes}
    if ns in norm:
        return norm[ns]
    groups = ns.split("-")
    cands = []
    for nc, orig in norm.items():
        parts = (nc or "").split("-")
        if ns.isdigit():
            if ns in parts:
                cands.append(orig)
        elif all(g in parts for g in groups) or (nc or "").endswith("-" + ns):
            cands.append(orig)
    return cands[0] if len(cands) == 1 else None


def code_from_filename(name: str) -> str | None:
    stem = PurePosixPath(name).stem.upper()
    codes = [c for c in find_codes(stem) if "-" in c]
    if codes:
        # Prefer the longest code that appears first (GMDL-500-LT over LT-...).
        first = min(codes, key=lambda c: (stem.find(c), -len(c)))
        return first
    return None


def description_from(name: str, text: str) -> str:
    m = re.search(r"^\s*description\s*[:\-–]\s*(.{3,120})$", text or "", re.I | re.M)
    if m:
        return m.group(1).strip()
    stem = PurePosixPath(name).stem
    code = code_from_filename(name)
    if code:
        stem = re.sub(re.escape(code), "", stem, flags=re.I)
    stem = re.sub(r"\b(to bid|spec(?:ification)?s?|cut ?sheet|rev\s*\d+)\b", "", stem, flags=re.I)
    return re.sub(r"[\s\-_]+", " ", stem).strip() or PurePosixPath(name).stem


def doc_quantity(text: str) -> int | None:
    m = re.search(r"^\s*(?:qty|quantity)\s*[:\-–]\s*(\d{1,6})\b", text or "", re.I | re.M)
    return int(m.group(1)) if m else None


def item_from_document(file_id: int, name: str, text: str, codes: list[str]) -> dict:
    code = code_from_filename(name)
    if not code:
        hyph = [c for c in codes if "-" in c]
        code = hyph[0] if hyph else (codes[0] if codes else None)
    return {
        "code": printed_code(code) if code else None,
        "raw_code": code,
        "name": description_from(name, text),
        "file_id": file_id,
        "file": name,
        "qty": doc_quantity(text),
        "qty_source": "document" if doc_quantity(text) is not None else None,
        "qty_doc": doc_quantity(text),
        "qty_body": None,
        "body_overrode": False,
        "option": None,
        "from": "document",
    }


def combine(items: list[dict], body: dict) -> tuple[list[dict], list[dict]]:
    """Dedupe by normalised code, apply body quantities (body wins), name code-less items.

    Returns (items, unassigned_quantities)."""
    merged: dict[str, dict] = {}
    order: list[str] = []
    nocode = 0
    for it in items:
        key = (normalize_code(it.get("code")) or "") + ("|" + str(it["option"]) if it.get("option") else "")
        if not normalize_code(it.get("code")):
            nocode += 1
            key = f"_nocode_{nocode}"
            it["display_code"] = it.get("name") or it.get("file") or f"Item {nocode}"
        if key in merged:
            prev = merged[key]
            prev.setdefault("also_in", []).append(it.get("file"))
            if prev.get("qty") is None and it.get("qty") is not None:
                prev.update(qty=it["qty"], qty_doc=it.get("qty_doc"), qty_source=it.get("qty_source"))
            continue
        merged[key] = dict(it)
        order.append(key)
    result = [merged[k] for k in order]
    codes = [r["code"] for r in result if r.get("code")]
    unassigned = []
    for q in body.get("quantities", []):
        target = None
        if q.get("code"):
            m = match_code(q["code"], codes)
            if m:
                target = next(r for r in result if r.get("code") == m and not r.get("option"))
        elif len(result) == 1:
            target = result[0]
        elif q.get("fixture"):
            hits = [r for r in result if q["fixture"].rstrip("s") in (r.get("name") or "").lower()]
            target = hits[0] if len(hits) == 1 else None
        if target is None:
            unassigned.append(q)
            continue
        src = SOURCE_TITLES.get(q.get("source"), q.get("source"))
        doc_val = target.get("qty_doc")
        target["qty_body"] = q["qty"]
        target["qty_body_text"] = q.get("text")
        target["qty"] = q["qty"]
        target["qty_source"] = f"body ({src})"
        target["body_overrode"] = doc_val is not None and doc_val != q["qty"]
    return result, unassigned


def items_from_body(body: dict) -> list[dict]:
    out = []
    for i, f in enumerate(body.get("fixtures", []), 1):
        out.append({
            "code": printed_code(f.get("code")) if f.get("code") else None,
            "raw_code": f.get("code"),
            "name": f.get("text", "")[:160],
            "file_id": None,
            "file": None,
            "qty": f.get("qty"),
            "qty_doc": None,
            "qty_body": f.get("qty"),
            "qty_source": f"body ({SOURCE_TITLES.get(f.get('source'), f.get('source'))})" if f.get("qty") is not None else None,
            "body_overrode": False,
            "option": None,
            "from": "body",
        })
    return out
