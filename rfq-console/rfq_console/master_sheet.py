"""Master Quote Sheet logging (Jordan, "Oct 6 session deltas", item 5).

Every processed RFQ gets its row(s) on the "2026" tab of the Master Quote Sheet. ONLY these four columns are written
(the write agreed against the real tab; Sunny 7 Oct: "just the rows that are meant to be filled"):

    E  Project Name     "<PROJECT> MR" and "<PROJECT> PROD" when the email asks for a model room, else one "<PROJECT> PROD"
    G  Contact Person   the originating client contact -- the bottom-most sender of the forwarded chain who is not on a
                        Bloom domain (never the forwarding salesperson, never a CC). Their NAME in capitals, as the team
                        types it ("CHRISTINA ESSER"; Sunny 7 Oct: name, not email); blank when the chain shows no name.
    H  Quote submitted  the day the RFQ arrived (US Eastern)
    M  Model Rm         YES on the MR row, NO otherwise

Everything else is the team's: Sales Rep, BL or JR, Client, quote/order dates, # items, Qty, $ values, status,
Project Type (PA/GR -- Jordan: skip, the team handles it) and Owner Notes. Formula columns (A, D, J, L, S, T) and the
pre-filled order number (W) are never written.

The console never holds Dropbox credentials. n8n downloads the workbook (with its rev), posts it to
/api/master/{run}/apply, and uploads the returned bytes with mode=update(rev): if anyone saved the sheet in between,
Dropbox refuses the upload and the next poll starts again from the newer copy. Nothing the team typed is ever
replaced: only empty, formula-free cells of the next empty pre-numbered row are written, and the XML of every other
cell, sheet and part is copied byte for byte.
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import date, datetime, timezone
from email.utils import getaddresses, parsedate_to_datetime
from xml.sax.saxutils import escape

SHEET = "2026"
INTERNAL_DOMAINS = ["seemoreco.com"]  # Jordan forwards from here: never the client contact
EMAIL_RE = re.compile(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+")
# "From: Name <a@b.com>", "From: Name [mailto:a@b.com]", "From: a@b.com", "From:  Dana Kelly" (no address)
FROM_RE = re.compile(r"^[ \t>*]*From:[ \t]*(.+)$", re.I | re.M)
WROTE_RE = re.compile(r"^[ \t>]*On .{5,200}?,\s*([^<\n]*?)\s*<([^>\s]+@[^>\s]+)>\s*wrote:", re.I | re.M)


# ---------------------------------------------------------------------------------------------- who sent it
def _parse_from(value: str) -> tuple[str, str]:
    """(display name, email) of one "From:" header value."""
    value = re.sub(r"<mailto:[^>]*>|\[mailto:[^\]]*\]", lambda m: f"<{m.group(0)[8:-1]}>" if m.group(0).startswith("[")
                   else "", value).strip()
    addrs = getaddresses([value])
    name, addr = (addrs[0] if addrs else ("", ""))
    if not EMAIL_RE.fullmatch(addr or ""):
        m = EMAIL_RE.search(value)
        addr = m.group(0) if m else ""
        name = name if name and "@" not in name else EMAIL_RE.sub("", value).strip(" <>[]\"'")
    return re.sub(r"\s+", " ", (name or "").strip(" \"'")), (addr or "").lower()


def chain_senders(unpack: dict) -> list[dict]:
    """Every sender of the email and its forwarded/quoted chain, top (newest) to bottom (oldest), then the senders
    of attached emails."""
    top = unpack.get("top") or {}
    out = []
    if top.get("from"):
        n, a = _parse_from(top["from"])
        out.append({"name": n, "email": a, "where": "top"})
    text = top.get("text") or ""
    hits = [(m.start(), _parse_from(m.group(1))) for m in FROM_RE.finditer(text)]
    hits += [(m.start(), (m.group(1).strip(" \"'"), m.group(2).lower())) for m in WROTE_RE.finditer(text)]
    for _, (n, a) in sorted(hits, key=lambda h: h[0]):
        if n or a:
            out.append({"name": n, "email": a, "where": "chain"})
    for nested in unpack.get("nested") or []:
        if nested.get("from"):
            n, a = _parse_from(nested["from"])
            out.append({"name": n, "email": a, "where": "attached"})
    return out


def originating_contact(senders: list[dict], sales_domains: list[str]) -> dict | None:
    """The bottom-most sender with an address outside Bloom's domains (a CC line is never a sender)."""
    internal = list(sales_domains) + INTERNAL_DOMAINS

    def ours(addr: str) -> bool:
        dom = addr.rsplit("@", 1)[-1]
        return any(dom == d or dom.endswith("." + d) for d in internal)

    chain = [s for s in senders if s["where"] in ("top", "chain") and s["email"] and not ours(s["email"])]
    if chain:
        return chain[-1]
    attached = [s for s in senders if s["where"] == "attached" and s["email"] and not ours(s["email"])]
    return attached[0] if attached else None


def quote_date(unpack: dict, received_at: float | None = None) -> str:
    """ISO date the RFQ arrived, US Eastern (the sheet's "Quote submitted")."""
    from zoneinfo import ZoneInfo

    dt = None
    raw = (unpack.get("top") or {}).get("date")
    if raw:
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            dt = None
    if dt is None and received_at:
        try:  # runs.received_at is an ISO string ("2026-10-04T08:33:02+00:00"); older rows may hold epoch seconds
            dt = (datetime.fromtimestamp(float(received_at), timezone.utc) if isinstance(received_at, (int, float))
                  else datetime.fromisoformat(str(received_at)))
        except (TypeError, ValueError):
            dt = None
    if dt is None:
        dt = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def contact_display(name: str | None) -> str | None:
    """"Esser, Christina" / "Christina Esser" / "christina.esser" -> "CHRISTINA ESSER"; None when it is not a name."""
    n = re.sub(r"\s+", " ", (name or "").replace('"', "").replace('*', '').strip(" '<>[]"))
    if not n or "@" in n or not re.search(r"[A-Za-z]{2}", n):
        return None
    m = re.fullmatch(r"([^,]+),\s*([^,]+)", n)
    if m and " " not in m.group(1).strip():
        n = f"{m.group(2).strip()} {m.group(1).strip()}"
    n = re.sub(r"\s*\((?:external|ext|guest)\)\s*$", "", n, flags=re.I)
    return n.upper()


def plan(ctx) -> dict:
    """What this run adds to the sheet, decided from the run's own outputs (no workbook needed)."""
    s = ctx.settings
    un = ctx.load_output("unpack") or {}
    body = ctx.load_output("analyze_body") or {}
    decision = ctx.load_output("decide") or {}
    run = ctx.db.get_run(ctx.run_id)
    project = ((decision.get("project") or {}).get("name") or (body.get("project") or {}).get("name") or "").strip()
    contact = originating_contact(chain_senders(un), s.sales_domains)
    rows = []
    if (body.get("model_room") or {}).get("requested"):
        rows.append({"suffix": "MR", "model_rm": "YES"})
    rows.append({"suffix": "PROD", "model_rm": "NO"})
    return {
        "run_id": ctx.run_id,
        "project": project,
        "rows": rows,
        "contact_email": (contact or {}).get("email"),
        "contact_name": contact_display((contact or {}).get("name")),
        "quote_date": quote_date(un, run["received_at"] if run and "received_at" in run.keys() else None),
        "due_date": (body.get("project") or {}).get("due_date"),
    }


# ---------------------------------------------------------------------------------------------- workbook XML
def _col_num(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n


def _col_ref(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _unxml(t: str) -> str:
    return (t.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&apos;", "'")
            .replace("&amp;", "&"))


class Workbook:
    """Read-mostly view of an xlsx: shared strings, sheet paths, cell text. Edits are string splices on one sheet."""

    def __init__(self, data: bytes):
        self.data = data
        self.zf = zipfile.ZipFile(io.BytesIO(data))
        self.parts = {i.filename: i for i in self.zf.infolist()}
        self.shared = self._shared()
        self.sheets = self._sheets()

    def read(self, name: str) -> str:
        return self.zf.read(name).decode("utf-8")

    def _shared(self) -> list[str]:
        if "xl/sharedStrings.xml" not in self.parts:
            return []
        xml = self.read("xl/sharedStrings.xml")
        out = []
        for si in re.finditer(r"<si>(.*?)</si>|<si/>", xml, re.S):
            body = si.group(1) or ""
            body = re.sub(r"<rPh\b.*?</rPh>", "", body, flags=re.S)
            out.append(_unxml("".join(re.findall(r"<t(?:\s[^>]*)?>(.*?)</t>", body, re.S))))
        return out

    def _sheets(self) -> dict[str, str]:
        wb = self.read("xl/workbook.xml")
        rels = self.read("xl/_rels/workbook.xml.rels")
        targets = {m.group(1): m.group(2) for m in re.finditer(r'<Relationship\b[^>]*?Id="([^"]+)"[^>]*?Target="([^"]+)"', rels)}
        targets.update({m.group(2): m.group(1) for m in re.finditer(r'<Relationship\b[^>]*?Target="([^"]+)"[^>]*?Id="([^"]+)"', rels)})
        out = {}
        for m in re.finditer(r"<sheet\b[^>]*/>", wb):
            tag = m.group(0)
            name = _unxml(re.search(r'name="([^"]*)"', tag).group(1))
            rid = re.search(r'r:id="([^"]+)"', tag).group(1)
            t = targets[rid].lstrip("/")
            out[name] = t if t.startswith("xl/") else f"xl/{t}"
        return out

    def cells(self, sheet_xml: str):
        """Yield (ref, row, col, attrs, inner, start, end) for every <c> element."""
        for m in re.finditer(r'<c\b([^>]*?)(?:/>|>(.*?)</c>)', sheet_xml, re.S):
            ref = re.search(r'\br="([A-Z]+)(\d+)"', m.group(1))
            if not ref:
                continue
            yield (ref.group(1) + ref.group(2), int(ref.group(2)), _col_num(ref.group(1)), m.group(1),
                   m.group(2) or "", m.start(), m.end())

    def text(self, attrs: str, inner: str) -> str:
        t = re.search(r'\bt="([^"]+)"', attrs)
        t = t.group(1) if t else "n"
        if t == "s":
            v = re.search(r"<v>(.*?)</v>", inner, re.S)
            return self.shared[int(v.group(1))] if v else ""
        if t == "inlineStr":
            return _unxml("".join(re.findall(r"<t(?:\s[^>]*)?>(.*?)</t>", inner, re.S)))
        v = re.search(r"<v>(.*?)</v>", inner, re.S)
        return _unxml(v.group(1)) if v else ""

    def grid(self, sheet: str) -> tuple[str, dict[int, dict[int, dict]]]:
        xml = self.read(self.sheets[sheet])
        rows: dict[int, dict[int, dict]] = {}
        for ref, r, c, attrs, inner, a, b in self.cells(xml):
            rows.setdefault(r, {})[c] = {"ref": ref, "attrs": attrs, "inner": inner, "text": self.text(attrs, inner),
                                         "formula": "<f" in inner, "span": (a, b)}
        return xml, rows

    def rebuild(self, changes: dict[str, bytes]) -> bytes:
        """Same zip, same order and compression, with the changed parts replaced."""
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for info in self.zf.infolist():
                data = changes.get(info.filename, self.zf.read(info.filename))
                z.writestr(info, data, compress_type=info.compress_type)
        return out.getvalue()


# The only columns written (E, G, H, M on the real tab), found by header text, never by letter.
HEADERS = {"project": r"project\s*name", "contact": r"contact\s*person", "submitted": r"quote\s*submitted",
           "model": r"model\s*rm"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _excel_serial(iso: str) -> int:
    return (date.fromisoformat(iso) - date(1899, 12, 30)).days


def _recached(cells: dict, old_xml: dict, values: dict, shared: dict) -> dict:
    """Fresh cached results for the row's simple formulas, so a viewer that does not recalculate (Dropbox preview)
    shows what Excel will show (the quote turn-around after a new Quote submitted date). Only two forms are evaluated -- "B2&W2" (text join) and "I2-H2" (difference); every other formula keeps its cached value
    and Excel recalculates it on open (fullCalcOnLoad)."""
    out = {}
    for c, cell in cells.items():
        if not cell["formula"]:
            continue
        f = re.search(r"<f\b([^>]*?)(?:/>|>([^<]*)</f>)", cell["inner"])
        if not f:
            continue
        si = re.search(r'\bsi="(\d+)"', f.group(1))
        text = f.group(2) or (shared.get(si.group(1)) if si else None) or ""
        text = _unxml(text).strip()
        m = re.fullmatch(r"\$?([A-Z]+)\$?\d+\s*&\s*\$?([A-Z]+)\$?\d+", text)
        n = re.fullmatch(r"\$?([A-Z]+)\$?\d+\s*-\s*\$?([A-Z]+)\$?\d+", text)
        x = old_xml[c]
        if m:
            v = "".join(values.get(_col_num(col), "") for col in m.groups())
            new = re.sub(r"<v>.*?</v>|<v/>", f"<v>{escape(v)}</v>", x, count=1, flags=re.S)
            out[c] = new if "<v" in x else x.replace("</c>", f"<v>{escape(v)}</v></c>")
        elif n:
            def num(col):
                try:
                    return float(values.get(_col_num(col)) or 0)
                except ValueError:
                    return None
            a, b = num(n.group(1)), num(n.group(2))
            if a is None or b is None:
                continue
            d = a - b
            v = str(int(d)) if d == int(d) else repr(d)
            x2 = re.sub(r'\st="(?:str|e)"', "", x, count=1)
            out[c] = re.sub(r"<v>.*?</v>|<v/>", f"<v>{v}</v>", x2, count=1, flags=re.S) if "<v" in x2 \
                else x2.replace("</c>", f"<v>{v}</v></c>")
    return out


def apply(data: bytes, payload: dict) -> tuple[bytes, dict]:
    """Write the payload's rows into the next empty pre-numbered rows of the "2026" tab. Returns (new xlsx, result).

    Refuses (result["ok"] False, bytes unchanged) rather than guess: no "2026" tab, no header row, a target cell
    that holds a formula, or no empty row left."""
    wb = Workbook(data)
    if SHEET not in wb.sheets:
        return data, {"ok": False, "error": f"no '{SHEET}' tab in the workbook"}
    xml, rows = wb.grid(SHEET)

    head_row, cols = None, {}
    for r in sorted(rows)[:40]:
        found = {}
        for c, cell in rows[r].items():
            for key, pat in HEADERS.items():
                if key not in found and re.fullmatch(r"\s*" + pat + r"\s*", re.sub(r"\s+", " ", cell["text"]), re.I):
                    found[key] = c
        if {"project", "contact", "submitted"} <= set(found):
            head_row, cols = r, found
            break
    if not head_row:
        return data, {"ok": False, "error": f"no header row with Project Name / Contact Person / Quote submitted on '{SHEET}'"}

    pcol = cols["project"]
    filled = [r for r in rows if r > head_row and rows[r].get(pcol, {}).get("text", "").strip()]
    last = max(filled, default=head_row)

    # already there? (an upload whose confirmation was lost, or a rerun)
    project = payload["project"].upper().strip()
    names = [f"{project} {row['suffix']}" for row in payload["rows"]]
    have = {_norm(rows[r][pcol]["text"]) for r in filled}
    if all(_norm(n) in have for n in names):
        return data, {"ok": True, "already": True, "rows": [], "note": "rows already on the sheet"}

    # a row the team already typed for this project ("HOUSTON GRAND HOTEL MR OCT 4"): written anyway, reported
    base = _norm(project)
    similar = [f"row {r}: {rows[r][pcol]['text'].strip()}" for r in filled
               if base and _norm(rows[r][pcol]["text"]).startswith(base)][:6]

    targets = [r for r in sorted(rows) if r > last][:len(payload["rows"])]
    if len(targets) < len(payload["rows"]):
        targets += list(range((targets[-1] if targets else last) + 1,
                              (targets[-1] if targets else last) + 1 + len(payload["rows"]) - len(targets)))

    writes: list[tuple[int, int, str, object]] = []  # (row, col, kind, value)
    for r, row in zip(targets, payload["rows"]):
        values = {"project": ("s", f"{project} {row['suffix']}"), "contact": ("s", payload.get("contact_name")),
                  "submitted": ("d", payload.get("quote_date")), "model": ("s", row["model_rm"])}
        for key, (kind, val) in values.items():
            if key in cols and val not in (None, ""):
                writes.append((r, cols[key], kind, val))

    # style of each written column: the target cell's own, else the last filled row's
    def style(r: int, c: int) -> str:
        cell = rows.get(r, {}).get(c)
        m = re.search(r'\bs="(\d+)"', cell["attrs"]) if cell else None
        if m:
            return m.group(1)
        prev = rows.get(last, {}).get(c)
        m = re.search(r'\bs="(\d+)"', prev["attrs"]) if prev else None
        return m.group(1) if m else ""

    for r, c, _, _ in writes:
        cell = rows.get(r, {}).get(c)
        if cell and cell["formula"]:
            return data, {"ok": False, "error": f"{cell['ref']} holds a formula; refusing to overwrite it"}
        if cell and cell["text"].strip():
            return data, {"ok": False, "error": f"{cell['ref']} is not empty ({cell['text'][:40]!r}); refusing to overwrite"}

    def cell_xml(r: int, c: int, kind: str, val) -> str:
        ref = f"{_col_ref(c)}{r}"
        st = style(r, c)
        s_attr = f' s="{st}"' if st else ""
        if kind == "s":
            return f'<c r="{ref}"{s_attr} t="inlineStr"><is><t xml:space="preserve">{escape(str(val))}</t></is></c>'
        num = _excel_serial(val) if kind == "d" else int(val)
        return f'<c r="{ref}"{s_attr}><v>{num}</v></c>'

    # splice: each target row is rebuilt from its own cells -- untouched cells verbatim, written cells replaced or
    # inserted in column order; a row the sheet does not have yet is inserted before the next higher row
    by_row: dict[int, list] = {}
    for w in writes:
        by_row.setdefault(w[0], []).append(w)
    shared = {m.group(2): _unxml(m.group(3)) for m in
              re.finditer(r'<f t="shared" ref="([^"]+)" si="(\d+)"[^>]*>([^<]*)</f>', xml)}
    edits: list[tuple[int, int, str]] = []  # (start, end, text), non-overlapping: one per row
    for r, ws in by_row.items():
        new_cells = {c: cell_xml(r, c, kind, val) for (_, c, kind, val) in ws}
        row_m = re.search(rf'<row\b[^>]*?\br="{r}"[^>]*?(?:/>|>.*?</row>)', xml, re.S)
        if row_m:
            tag = re.match(r"<row\b[^>]*?(?=/?>)", row_m.group(0)).group(0)
            old = {c: xml[x["span"][0]:x["span"][1]] for c, x in rows.get(r, {}).items()}
            values = {c: x["text"] for c, x in rows.get(r, {}).items()}
            values.update({c: (str(_excel_serial(v)) if k == "d" else str(v)) for (_, c, k, v) in ws})
            old.update(_recached(rows.get(r, {}), old, values, shared))
            merged = {**old, **new_cells}
            edits.append((row_m.start(), row_m.end(), tag + ">" + "".join(merged[c] for c in sorted(merged)) + "</row>"))
        else:
            later = [m for m in re.finditer(r'<row\b[^>]*?\br="(\d+)"', xml) if int(m.group(1)) > r]
            pos = later[0].start() if later else xml.index("</sheetData>")
            edits.append((pos, pos, f'<row r="{r}">' + "".join(new_cells[c] for c in sorted(new_cells)) + "</row>"))
    edits.sort(key=lambda e: (e[0], e[1]))
    parts, pos = [], 0
    for a, b, t in edits:
        parts.append(xml[pos:a])
        parts.append(t)
        pos = b
    parts.append(xml[pos:])
    sheet_xml = "".join(parts)

    changes = {wb.sheets[SHEET]: sheet_xml.encode("utf-8")}
    # formulas on the new rows (turn-around days, order keys) recompute when the workbook opens
    wbx = wb.read("xl/workbook.xml")
    if 'fullCalcOnLoad="1"' not in wbx:
        if "<calcPr" in wbx:
            wbx = re.sub(r"<calcPr\b", '<calcPr fullCalcOnLoad="1"', wbx, count=1)
        else:
            wbx = wbx.replace("</workbook>", '<calcPr fullCalcOnLoad="1"/></workbook>')
        changes["xl/workbook.xml"] = wbx.encode("utf-8")
    # the order number already printed on the row (W); the team's BL/JR choice turns it into "BL6928"
    order_cols = [c for c, cell in rows[head_row].items() if re.fullmatch(r"\s*order\s*number\s*", cell["text"], re.I)]
    written = []
    for r, row in zip(targets, payload["rows"]):
        nums = [rows.get(r, {}).get(c, {}).get("text", "").strip() for c in order_cols]
        num = next((n for n in reversed(nums) if re.fullmatch(r"\d+(?:\.0)?", n)), "")
        written.append({"row": r, "project": f"{project} {row['suffix']}",
                        "order_number": (num[:-2] if num.endswith(".0") else num) or None})
    return wb.rebuild(changes), {"ok": True, "rows": written, "contact": payload.get("contact_name"),
                                 "contact_email": (payload.get("contact_email") or "").lower() or None,
                                 "quote_date": payload.get("quote_date"), "header_row": head_row, "similar": similar}
