"""Failure taxonomy. Every failure gets exactly one category, a plain-language
cause, what the system already tried, and a suggested action."""
from __future__ import annotations

import errno
import zipfile
from dataclasses import dataclass, field

CATEGORIES = {
    "service_down": "A service this run depends on is not answering",
    "out_of_memory": "Processing ran out of memory",
    "file_too_heavy": "A file is too large or too complex to process safely",
    "timeout": "Processing took longer than its time budget",
    "unreadable_input": "An input file could not be read",
    "weak_extraction": "Extraction produced too little usable data",
    "redaction_flagged": "Redaction needs a human check",
    "unsure_classification": "The system is not sure what a document is",
    "delivery_failed": "Files could not be delivered to Dropbox",
    "configuration": "The service is misconfigured or hit an internal error",
    "service_restarted": "Service restarted during job",
}

DEFAULT_SUGGESTION = {
    "service_down": "Check the health bar. When the service is back up, use 'Rerun from failed stage'.",
    "out_of_memory": "Split the document into smaller files and forward it again, or process it by hand.",
    "file_too_heavy": "Open the file and check it. Ask the client for a lighter version (fewer pages / lower resolution) or split it.",
    "timeout": "Check the extraction service load, then 'Rerun from failed stage'. Very large files may need splitting.",
    "unreadable_input": "Open the original from the attachments table. If it is damaged or password-protected, ask the client to resend it.",
    "weak_extraction": "Review the item list and the original document; complete the factory sheet by hand if needed.",
    "redaction_flagged": "Review the flagged pages of the factory PDF before sending it to the factory.",
    "unsure_classification": "Open the file, set the correct label with 'Change label and rerun'.",
    "delivery_failed": "Check the n8n 'RFQ Delivery' workflow and the Dropbox credential, then 'Rerun from failed stage'.",
    "configuration": "Check the service settings and logs, then rerun.",
    "service_restarted": "Nothing is lost: use 'Rerun from failed stage' to continue where it stopped.",
}

# Categories with an automatic response in the worker.
AUTO_RETRY = {"service_down", "out_of_memory", "timeout", "delivery_failed"}


@dataclass
class StageFailure(Exception):
    category: str
    cause: str
    tried: list[str] = field(default_factory=list)
    suggestion: str = ""
    file_id: int | None = None
    rerun_stage: str | None = None  # where "Rerun from failed stage" should resume, when not this stage

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown failure category {self.category!r}")
        if not self.suggestion:
            self.suggestion = DEFAULT_SUGGESTION[self.category]
        super().__init__(self.cause)

    def to_dict(self, stage: str | None = None) -> dict:
        return {
            "category": self.category,
            "title": CATEGORIES[self.category],
            "cause": self.cause,
            "tried": list(self.tried),
            "suggestion": self.suggestion,
            "stage": stage,
            "file_id": self.file_id,
        }


class WaitForDisk(Exception):
    def __init__(self, needed: int, free: int):
        self.needed, self.free = needed, free
        super().__init__(f"need {needed} bytes free, have {free}")


class WaitForService(Exception):
    def __init__(self, service: str, detail: str = ""):
        self.service, self.detail = service, detail
        super().__init__(f"{service} is down {detail}".strip())


class NotConfigured(Exception):
    """An adapter whose remote API is not confirmed yet."""


def categorize_exception(stage: str, exc: BaseException) -> StageFailure:
    """Map an unexpected exception to exactly one category."""
    if isinstance(exc, StageFailure):
        return exc
    name = type(exc).__name__
    if isinstance(exc, MemoryError):
        return StageFailure("out_of_memory", f"The {stage} stage ran out of memory.")
    try:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return StageFailure("timeout", f"A call made during {stage} timed out ({name}).")
        if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError)):
            return StageFailure("service_down", f"Could not connect to a service during {stage}: {exc}")
    except ImportError:  # pragma: no cover
        pass
    if isinstance(exc, TimeoutError):
        return StageFailure("timeout", f"The {stage} stage timed out.")
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return StageFailure("configuration", "The disk filled up while writing files.",
                            suggestion="Free disk space on the server, then 'Rerun from failed stage'.")
    if isinstance(exc, (zipfile.BadZipFile, UnicodeDecodeError)) or "pdf" in name.lower():
        return StageFailure("unreadable_input", f"A file could not be read during {stage}: {exc}")
    if isinstance(exc, NotConfigured):
        return StageFailure("configuration", str(exc))
    return StageFailure(
        "configuration",
        f"Unexpected internal error in the {stage} stage: {name}: {exc}",
        suggestion="Check the service logs (docker logs rfq-console). Rerun from failed stage once fixed.",
    )
