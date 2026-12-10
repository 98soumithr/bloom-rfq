"""Project-name derivation from the Bloom subject line, with a document fallback."""
from __future__ import annotations

import re

# Reply / forward prefixes in several mail clients and languages.
_REPLY_PREFIX = re.compile(r"^\s*(?:re|fwd?|fw|aw|tr|wg|sv|vs|rv|enc)\s*(?:\[\d+\])?\s*:\s*", re.I)
# Bracketed tags like [EXTERNAL] or [Ext]
_TAG = re.compile(r"^\s*\[[^\]]{1,20}\]\s*")
# The RFQ prefix with any separator: "RFQ:", "RFQ -", "RFQ/", "RFQ :", "RFQ;", "RFQ –", "RFQ#"...
_RFQ_PREFIX = re.compile(r"^\s*(?:rfq|r\.f\.q\.?|request\s+for\s+quot(?:e|ation))\s*(?:[:;/\-–—|#.,]+\s*|\s+(?=\S))", re.I)
# The only characters Dropbox rejects in a path component. They become "-", nothing else is renamed
# (same rule as the live SUBFOLDER n8n flow: A1 treats "Metropolis Montreal Ballroom" and
# "Metropolis Montreal" as different projects, so no other tidying).
DROPBOX_REJECTED = re.compile(r'[\\/:*?"<>|]')
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_WS = re.compile(r"\s+")
# An item/fixture code as printed (MR2-502, GR-500, COR-1370, LT-200, DF123, GMDL-500-LT).
# Same shape as classify.CODE_RE: a subject that is ONLY such codes is not a project name.
_ITEM_CODE = re.compile(r"\b([A-Z]{1,6}\d{0,2}(?:-[A-Z0-9]{1,4})+|[A-Z]{1,4}\d{2,4}[A-Z]?)\b", re.I)


# 7 Oct 2026 (Jordan, Oct 6 deltas #6): the Houston test became "Houston Grand Hotel Return No Later Than 10-5".
# Dates and the deadline wording around them are not part of a project name.
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE = re.compile(
    r"\(?\s*(?<![\w-])(?:"
    r"(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])"              # 2026-10-05
    r"|(?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?:[-/.](?:\d{4}|\d{2}))?"      # 10-5, 10/05, 10/5/26
    r"|(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|1[0-2])[-/.](?:\d{4}|\d{2})"           # 05.10.2026
    r"|" + _MONTH + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"                    # Oct 5th, October 5, 2026
    r"|\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTH + r"\.?(?:,?\s+\d{4})?"                    # 5 Oct
    r")(?![\w-])\s*\)?", re.I)
_DEADLINE = re.compile(
    r"(?:^|[\s\-–—,:;|(]+)(?:"
    r"(?:please\s+)?(?:return|respond|submit|reply|send)(?:\s+(?:quote|pricing|bid))?\s+(?:no\s+later\s+than|by|before|nlt)"
    r"|no\s+later\s+than|nlt"
    r"|(?:(?:bid|quote|quotes|pricing|rfq|response|proposal)s?\s+)?due(?:\s+(?:date|by|on|before))?"
    r"|deadline"
    r")\b[\s:.\-–—,]*$", re.I)


def strip_dates_and_deadline(s: str) -> str:
    """'Houston Grand Hotel Return No Later Than 10/5' -> 'Houston Grand Hotel'."""
    out = _DATE.sub(" ", s)
    out = _WS.sub(" ", out).strip(" -–—:;/|,.(")
    prev = None
    while prev != out:
        prev = out
        out = _DEADLINE.sub("", out).strip(" -–—:;/|,.(")
    return out


def subject_due_date(subject: str | None) -> str | None:
    """The date written in the subject ('...Return No Later Than 10/5' -> '10/5'), as printed, or None.

    Jordan, Oct 6: a Due Date column on the Master Quote Sheet is still open -- capture it, don't add the column.
    """
    m = _DATE.search(subject or "")
    return m.group(0).strip(" ()") if m else None


def strip_subject(subject: str | None) -> str:
    s = _WS.sub(" ", (subject or "").replace("\r", " ").replace("\n", " ")).strip()
    changed = True
    while changed and s:
        changed = False
        for pat in (_TAG, _REPLY_PREFIX, _RFQ_PREFIX):
            new = pat.sub("", s, count=1)
            if new != s:
                s, changed = new.strip(), True
    # Trailing separators left behind e.g. "Brickell -"
    s = s.strip(" -–—:;/|,.")
    cleaned = strip_dates_and_deadline(s)
    return cleaned if is_usable(cleaned) else s


def is_usable(name: str) -> bool:
    if not name:
        return False
    letters = re.sub(r"[^A-Za-z0-9]", "", name)
    if len(letters) < 2:
        return False
    # A subject that is only noise words is not a project name.
    if name.lower() in {"rfq", "quote", "request", "pricing", "fyi", "see attached", "attached", "files", "specs"}:
        return False
    # A subject that is only an item/fixture code (or a few of them) is not a project name:
    # strip the codes and any separators; if no real word is left, fall through to the document name.
    without_codes = _ITEM_CODE.sub(" ", name)
    if len(re.sub(r"[^A-Za-z]", "", without_codes)) < 2:
        return False
    return True


def dropbox_safe(name: str | None, fallback: str = "Unnamed RFQ", max_len: int = 150) -> str:
    """The one naming rule for every Dropbox folder and file name.

    Replace only the characters Dropbox rejects (\\ / : * ? " < > |) with "-", then trim trailing
    dots and spaces (and surrounding whitespace). Control characters, which can only come from a
    malformed header, become a space. Over-long names are cut (Dropbox allows 255 per component).
    """
    cleaned = DROPBOX_REJECTED.sub("-", _CONTROL.sub(" ", name or ""))
    cleaned = cleaned.strip().rstrip(". ")
    cleaned = cleaned.upper()  # ALL CAPS for every folder and file name (working doc, 26 Nov 2026)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(". ")
    return cleaned or fallback


def safe_folder_name(name: str, max_len: int = 120) -> str:
    """Project folder name (kept for callers): the Dropbox rule above."""
    return dropbox_safe(name, "Unnamed RFQ", max_len)


def safe_file_name(name: str, max_len: int = 150) -> str:
    """A file name under the same rule, keeping the extension when the name has to be cut."""
    stem, dot, ext = name.rpartition(".")
    if not dot or len(ext) > 8:
        return dropbox_safe(name, "file", max_len)
    return f"{dropbox_safe(stem, 'file', max_len - len(ext) - 1)}.{DROPBOX_REJECTED.sub('-', ext)}"


_DOC_PROJECT = re.compile(
    r"^\s*(?:project(?:\s*name)?|job(?:\s*name)?|property)\s*[:#\-]\s*(.{3,80}?)\s*$", re.I | re.M
)


def name_from_document_text(text: str) -> str | None:
    """Read a project name from a spec document ('Project: Seaport Hotel')."""
    for m in _DOC_PROJECT.finditer(text or ""):
        cand = m.group(1).strip(" :-_")
        if "_" * 3 in cand or not is_usable(cand):
            continue
        # Stop at the next field on the same line (PDF text often runs fields together).
        cand = re.split(r"\s{2,}|\s(?:item|date|location|designer|client|type)\s*:", cand, flags=re.I)[0]
        cand = cand.strip(" :-")
        if is_usable(cand):
            return cand
    return None


def derive_project_name(subject: str | None, documents_text: list[tuple[str, str]] | None = None) -> dict:
    """Return {name, source, detail}.

    source is 'subject', 'document' (flagged "name from document") or 'placeholder'.
    documents_text: list of (file name, text) for spec documents, in priority order.
    """
    stripped = strip_subject(subject)
    due = subject_due_date(subject)
    if is_usable(stripped):
        return {"name": stripped, "source": "subject", "due_date": due,
                "detail": f"From the subject {subject!r} with Fwd/RE, the RFQ prefix, dates and deadline wording removed."}
    for fname, text in documents_text or []:
        found = name_from_document_text(text)
        if found:
            return {"name": found, "source": "document",
                    "detail": f"name from document: the subject {subject!r} had no usable name, so it was read from {fname!r}."}
    return {"name": "", "source": "placeholder",
            "detail": f"The subject {subject!r} had no usable name and no spec document states a project."}
