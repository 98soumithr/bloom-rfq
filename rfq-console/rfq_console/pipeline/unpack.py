"""Stage 2 — unpack: MIME walk, nested emails, .docx text, guarded zip extraction.

Every attachment / zip entry is written to DATA_DIR/runs/<id>/files/ one at a time
and recorded as a row in `files`. Nothing is dropped silently: junk entries are
counted in warnings, guarded entries stop the run with a clear reason.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import re
import shutil
import zipfile
from email import policy
from email.message import EmailMessage, Message
from email.parser import BytesParser
from email.utils import getaddresses
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Any

from ..failures import StageFailure
from .context import RunContext

JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
CHUNK = 1024 * 1024
_SAFE = re.compile(r"[^A-Za-z0-9._ \-()&+,]+")


class ZipGuardTripped(StageFailure):
    pass


# ---------------------------------------------------------------- helpers
def safe_name(name: str, max_len: int = 150) -> str:
    base = PurePosixPath(name.replace("\\", "/")).name or "file"
    base = _SAFE.sub("_", base).strip(" .") or "file"
    if len(base) > max_len:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: max_len - len(ext) - 1] + "." + ext) if dot else base[:max_len]
    return base


def sniff_kind(path: Path, name: str, mime: str | None) -> str:
    ext = PurePosixPath(name.lower()).suffix
    with path.open("rb") as fh:
        head = fh.read(2048)
    # Zip magic first: a STORED zip carries its members' bytes (e.g. "%PDF-") near the start.
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        if ext == ".docx":
            return "docx"
        if ext in (".xlsx", ".pptx", ".xlsm"):
            return "other"
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist()[:50])
            if "word/document.xml" in names:
                return "docx"
            if "xl/workbook.xml" in names or "ppt/presentation.xml" in names:
                return "other"
        except zipfile.BadZipFile:
            return "zip"  # guarded extraction reports the error
        return "zip"
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if ext == ".eml" or (mime or "").lower() == "message/rfc822":
        return "email"
    if head[:8] == b"\x89PNG\r\n\x1a\n" or head[:3] == b"\xff\xd8\xff" or head[:6] in (b"GIF87a", b"GIF89a") \
            or head[:4] in (b"II*\x00", b"MM\x00*") or head[:2] == b"BM" or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    if ext in (".txt", ".csv") or (mime or "").startswith("text/plain"):
        return "text"
    if ext in (".zip",):
        return "zip"
    return "other"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


class _HTMLToText(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0
        self._href: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head", "title"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append("\t")
        elif tag == "a":
            href = dict(attrs).get("href") or ""
            self._href = href if href.startswith("http") else None

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head", "title"):
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag == "a" and self._href:
            # Keep hrefs so links behind anchor text are still found.
            self.parts.append(f" <{self._href}>")
            self._href = None

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _HTMLToText()
    try:
        p.feed(html)
        p.close()
        text = "".join(p.parts)
    except Exception:  # malformed html: fall back to tag stripping
        text = html_lib.unescape(re.sub(r"<[^>]+>", " ", html))
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def docx_text(path: Path) -> str:
    import docx  # python-docx

    d = docx.Document(str(path))
    lines = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _addr(msg: Message, header: str) -> str:
    vals = msg.get_all(header, [])
    pairs = getaddresses([str(v) for v in vals])
    return ", ".join(f"{n} <{a}>" if n else a for n, a in pairs if a or n)


def _decode_text_part(part: Message) -> str:
    try:
        content = part.get_content()  # type: ignore[attr-defined]
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        return content
    except Exception:
        raw = part.get_payload(decode=True) or b""
        return raw.decode(part.get_content_charset() or "utf-8", errors="replace")


# ---------------------------------------------------------------- unpacker
class Unpacker:
    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.s = ctx.settings
        self.seq = 0
        self.zip_files = 0
        self.zip_bytes = 0
        self.warnings: list[str] = []
        self.nested: list[dict[str, Any]] = []
        self.cid_refs: set[str] = set()
        self.file_ids_by_cid: dict[str, list[int]] = {}

    # --- file rows
    def _new_path(self, name: str) -> Path:
        self.seq += 1
        self.ctx.files_dir.mkdir(parents=True, exist_ok=True)
        return self.ctx.files_dir / f"{self.seq:03d}_{safe_name(name)}"

    def _record(self, *, path: Path, name: str, kind: str, mime: str | None, parent_id: int | None,
                container_path: str | None, inline: bool = False, content_id: str | None = None,
                action: str | None = None, note: str | None = None, **extra: Any) -> int:
        size = path.stat().st_size if path.exists() else 0
        sha = sha256_file(path) if path.exists() else None
        rel = str(path.relative_to(self.ctx.run_dir)) if path.exists() else None
        width = height = None
        if kind == "image" and path.exists():
            try:
                from PIL import Image

                with Image.open(path) as im:  # header only, no full decode
                    width, height = im.size
            except Exception as exc:
                note = f"image header unreadable: {exc}"
        fid = self.ctx.db.execute(
            """INSERT INTO files (run_id, parent_id, seq, name, container_path, rel_path, kind, mime, size, sha256,
                   inline, content_id, width, height, action, note)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (self.ctx.run_id, parent_id, self.seq, name, container_path, rel, kind, mime, size, sha,
             1 if inline else 0, content_id, width, height, action, note),
        )
        if content_id:
            self.file_ids_by_cid.setdefault(content_id.strip("<>").lower(), []).append(fid)
        return fid

    # --- MIME
    def walk_message(self, msg: Message, depth: int, parent_id: int | None, container: str) -> dict:
        plain: list[str] = []
        html: list[str] = []
        self._walk_parts(msg, depth, parent_id, container, plain, html)
        if plain:
            text, source = "\n\n".join(plain), "text/plain"
        elif html:
            text, source = html_to_text("\n".join(html)), "text/html"
        else:
            text, source = "", "none"
        for h in html:
            for cid in re.findall(r"cid:([^\"'\s>)]+)", h, flags=re.I):
                self.cid_refs.add(cid.strip("<>").lower())
        # Links hidden behind anchors in HTML-only bodies are kept by html_to_text; also
        # scan html when a plain part exists (Outlook often drops hrefs from text/plain).
        html_links = []
        if plain and html:
            html_links = sorted(set(re.findall(r"href=[\"'](https?://[^\"']+)", "\n".join(html), flags=re.I)))
        return {
            "subject": str(msg.get("Subject", "") or ""),
            "from": _addr(msg, "From"),
            "to": _addr(msg, "To"),
            "cc": _addr(msg, "Cc"),
            "date": str(msg.get("Date", "") or ""),
            "message_id": str(msg.get("Message-ID", "") or ""),
            "text": text,
            "text_source": source,
            "html_links": html_links,
        }

    def _walk_parts(self, part: Message, depth: int, parent_id: int | None, container: str,
                    plain: list[str], html: list[str]) -> None:
        ctype = part.get_content_type()
        if ctype == "message/rfc822":
            payload = part.get_payload()
            inner = payload[0] if isinstance(payload, list) and payload else None
            if inner is not None:
                name = part.get_filename() or f"{safe_name(str(inner.get('Subject', 'forwarded message')))[:80]}.eml"
                self._nested_email(inner.as_bytes(policy=policy.default), name, depth, parent_id, container)
            return
        if part.is_multipart():
            for sub in part.iter_parts() if hasattr(part, "iter_parts") else part.get_payload():
                self._walk_parts(sub, depth, parent_id, container, plain, html)
            return
        disposition = (part.get_content_disposition() or "").lower()
        filename = part.get_filename()
        if ctype in ("text/plain", "text/html") and disposition != "attachment" and not filename:
            (plain if ctype == "text/plain" else html).append(_decode_text_part(part))
            return
        # Everything else is an attachment / inline part written to disk.
        payload = part.get_payload(decode=True)
        if payload is None:
            return
        cid = (part.get("Content-ID") or "").strip() or None
        ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "application/pdf": ".pdf",
               "text/calendar": ".ics"}.get(ctype, ".bin")
        name = filename or (f"inline{self.seq + 1}{ext}")
        path = self._new_path(name)
        path.write_bytes(payload)
        del payload
        self._route_file(path, name, ctype, depth, parent_id, container,
                         inline=(disposition == "inline"), content_id=cid)

    def _nested_email(self, raw: bytes, name: str, depth: int, parent_id: int | None, container: str,
                      path: Path | None = None) -> int:
        if path is None:
            path = self._new_path(name if name.lower().endswith(".eml") else name + ".eml")
            path.write_bytes(raw)
        inner_container = f"{container} › {name}" if container else name
        if depth + 1 > self.s.max_mime_depth:
            self.warnings.append(f"{name}: nested email deeper than {self.s.max_mime_depth} levels was not opened")
            return self._record(path=path, name=name, kind="email", mime="message/rfc822", parent_id=parent_id,
                                container_path=container or None, action="not opened (too deeply nested)")
        fid = self._record(path=path, name=name, kind="email", mime="message/rfc822", parent_id=parent_id,
                           container_path=container or None, action="opened (nested email)")
        inner = BytesParser(policy=policy.default).parsebytes(raw)
        info = self.walk_message(inner, depth + 1, fid, inner_container)
        info["file_id"] = fid
        info["depth"] = depth + 1
        self.nested.append(info)
        return fid

    # --- routing by sniffed type
    def _route_file(self, path: Path, name: str, mime: str | None, depth: int, parent_id: int | None,
                    container: str, *, inline: bool = False, content_id: str | None = None,
                    zip_depth: int = 0) -> int:
        kind = sniff_kind(path, name, mime)
        if kind == "email":
            return self._nested_email(path.read_bytes(), name, depth, parent_id, container, path=path)
        if kind == "zip":
            return self._zip(path, name, depth, parent_id, container, zip_depth)
        fid = self._record(path=path, name=name, kind=kind, mime=mime, parent_id=parent_id,
                           container_path=container or None, inline=inline, content_id=content_id)
        if kind == "docx":
            try:
                text = docx_text(path)
                self.ctx.text_dir.mkdir(parents=True, exist_ok=True)
                (self.ctx.text_dir / f"{fid}.txt").write_text(text, encoding="utf-8")
            except Exception as exc:
                self.ctx.db.update("files", fid, note=f"could not read .docx text: {exc}")
        elif kind == "text":
            self.ctx.text_dir.mkdir(parents=True, exist_ok=True)
            with path.open("rb") as fh:
                (self.ctx.text_dir / f"{fid}.txt").write_bytes(fh.read(200_000))
        return fid

    # --- zip with guards
    def _guard(self, category: str, cause: str, zip_name: str) -> None:
        raise ZipGuardTripped(
            category,
            f"The zip {zip_name!r} was not unpacked: {cause}",
            tried=["Checked the zip's table of contents before extracting anything"],
            suggestion=("Ask the salesperson to send the files unzipped or in smaller batches."
                        if category == "file_too_heavy" else
                        "Ask the client to resend the files without a password / as a normal zip."),
        )

    def _zip(self, path: Path, name: str, depth: int, parent_id: int | None, container: str, zip_depth: int) -> int:
        s = self.s
        zip_container = f"{container} › {name}" if container else name
        if zip_depth > 1:
            self.warnings.append(f"{zip_container}: zip nested more than one level deep was not opened")
            return self._record(path=path, name=name, kind="zip", mime="application/zip", parent_id=parent_id,
                                container_path=container or None, action="not opened (nested zip too deep)")
        try:
            zf = zipfile.ZipFile(path)
        except zipfile.BadZipFile as exc:
            raise StageFailure("unreadable_input", f"The zip {name!r} is damaged and could not be opened ({exc}).",
                               tried=["Opened it with Python's zip reader"])
        with zf:
            entries = []
            dropped = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                raw_name = info.filename.replace("\\", "/")
                parts = [p for p in raw_name.split("/") if p not in ("", ".")]
                base = parts[-1].lower() if parts else ""
                if any(p == "__MACOSX" for p in parts) or base in JUNK_NAMES or base.startswith("._"):
                    dropped += 1
                    continue
                if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name) or ".." in parts:
                    self._guard("unreadable_input", f"entry {info.filename!r} tries to write outside the extraction "
                                "folder (path traversal / absolute path).", name)
                if info.flag_bits & 0x1:
                    self._guard("unreadable_input", f"entry {info.filename!r} is password-protected (encrypted).", name)
                if info.file_size > 0:
                    ratio = info.file_size / max(info.compress_size, 1)
                    if ratio > s.zip_max_ratio:
                        self._guard("file_too_heavy", f"entry {info.filename!r} expands {ratio:,.0f}:1 "
                                    f"(limit {s.zip_max_ratio:,.0f}:1) — looks like a zip bomb.", name)
                entries.append((info, "/".join(parts)))
            if dropped:
                self.warnings.append(f"{zip_container}: dropped {dropped} system file(s) (__MACOSX, .DS_Store, Thumbs.db)")
            if self.zip_files + len(entries) > s.zip_max_files:
                self._guard("file_too_heavy", f"it holds {self.zip_files + len(entries)} files "
                            f"(limit {s.zip_max_files}).", name)
            declared = sum(i.file_size for i, _ in entries)
            if self.zip_bytes + declared > s.zip_max_total_bytes:
                self._guard("file_too_heavy", f"it would unpack to {(self.zip_bytes + declared) / 1e6:,.0f} MB "
                            f"(limit {s.zip_max_total_bytes / 1e6:,.0f} MB).", name)
            self.ctx.check_disk(declared)
            zip_fid = self._record(path=path, name=name, kind="zip", mime="application/zip", parent_id=parent_id,
                                   container_path=container or None,
                                   action=f"unpacked ({len(entries)} file(s))")
            self.zip_files += len(entries)
            for info, clean_name in entries:
                dest = self._new_path(clean_name)
                written = 0
                try:
                    with zf.open(info) as src, dest.open("wb") as out:
                        while True:
                            chunk = src.read(CHUNK)
                            if not chunk:
                                break
                            written += len(chunk)
                            # Never trust the header: enforce limits on the bytes actually produced.
                            if written > info.file_size or self.zip_bytes + written > s.zip_max_total_bytes \
                                    or written / max(info.compress_size, 1) > s.zip_max_ratio:
                                out.close()
                                dest.unlink(missing_ok=True)
                                self._guard("file_too_heavy", f"entry {info.filename!r} produced more data than its "
                                            "header declared or exceeded the size limits while unpacking.", name)
                            out.write(chunk)
                except RuntimeError as exc:  # encrypted without flag, etc.
                    dest.unlink(missing_ok=True)
                    self._guard("unreadable_input", f"entry {info.filename!r} could not be read ({exc}).", name)
                except zipfile.BadZipFile as exc:
                    dest.unlink(missing_ok=True)
                    raise StageFailure("unreadable_input", f"The zip {name!r} is damaged: {exc}",
                                       tried=["Extracted entries one by one"])
                self.zip_bytes += written
                self._route_file(dest, clean_name.split("/")[-1], None, depth, zip_fid,
                                 f"{zip_container} › {clean_name}", zip_depth=zip_depth + 1)
            return zip_fid


def run(ctx: RunContext) -> dict:
    """Unpack the stored .eml. Idempotent: a rerun wipes previous extraction first."""
    ctx.db.execute("DELETE FROM files WHERE run_id = ?", (ctx.run_id,))
    for d in (ctx.files_dir, ctx.text_dir):
        shutil.rmtree(d, ignore_errors=True)
    ctx.check_disk(ctx.eml_path.stat().st_size)
    u = Unpacker(ctx)
    with ctx.eml_path.open("rb") as fh:
        msg: EmailMessage = BytesParser(policy=policy.default).parse(fh)  # type: ignore[assignment]
    top = u.walk_message(msg, 0, None, "")
    # Inline = Content-Disposition inline OR referenced by cid from any HTML body.
    for cid, fids in u.file_ids_by_cid.items():
        if cid in u.cid_refs:
            for fid in fids:
                ctx.db.update("files", fid, inline=1)
    files = ctx.db.run_files(ctx.run_id)
    summary = {
        "top": top,
        "nested": u.nested,
        "warnings": u.warnings,
        "file_count": len(files),
        "zip_entries": u.zip_files,
        "zip_bytes": u.zip_bytes,
    }
    ctx.log(f"Unpacked {len(files)} file(s); body from {top['text_source']}; {len(u.nested)} nested email(s)",
            stage="unpack")
    for w in u.warnings:
        ctx.log(w, stage="unpack", level="warn")
    return summary


def summary_line(out: dict) -> str:
    line = f"{out.get('file_count', 0)} file(s), {len(out.get('nested', []))} nested email(s)"
    if out.get("warnings"):
        line += f", {len(out['warnings'])} warning(s)"
    return line
