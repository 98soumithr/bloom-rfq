"""Client for the redaction service (redactor2 router, `/redactor/v2/*`, build v5.4.0).

Verified against the live redactor2/api.py (REDACTOR2_ANALYSIS.md):
    POST   /redactor/v2/jobs             multipart: files (repeatable) + project_name -> {ok, job_id, files}
                                         Unknown form fields (e.g. safe_mode) are ignored by FastAPI: the
                                         route declares only `files` and `project_name` (tested live).
    GET    /redactor/v2/jobs/{id}        queued|running|done|failed (+ pages_in, flags, entities, ... when done)
                                         404 {"error": "unknown job"} when neither memory nor disk knows it
    GET    /redactor/v2/jobs/{id}/files/{factory|review|report|log|result}
    DELETE /redactor/v2/jobs/{id}?keep_result=false   removes the whole job folder (never errors)
    POST   /redactor/v2/purge            form `hours` (optional) -> {removed: [...]}
    GET    /redactor/v2/health
No auth on the router. Uploads are streamed from disk; downloads are streamed to disk.
"""
from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import httpx

from ..failures import StageFailure
from .extraction import Transient

PREFIX = "/redactor/v2"
DOWNLOADS = ("factory", "review", "report", "result")


class RedactorClient:
    def __init__(self, base_url: str, *, timeout: float = 120.0, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(timeout, connect=10.0),
                                    transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _fail(self, what: str, exc: Exception) -> StageFailure:
        if isinstance(exc, httpx.TimeoutException):
            return StageFailure("timeout", f"The redaction service did not answer in time while trying to {what} ({exc}).")
        return StageFailure("service_down", f"Could not reach the redaction service at {self.base_url} to {what} "
                            f"({type(exc).__name__}).")

    def health(self) -> dict:
        try:
            r = self._client.get(f"{PREFIX}/health", timeout=20)
            if r.status_code >= 500:
                return {"ok": False, "error": f"HTTP {r.status_code}"}
            return r.json()
        except (httpx.HTTPError, ValueError) as exc:
            return {"ok": False, "error": type(exc).__name__}

    def submit(self, files: list[tuple[str, Path]], project: str, *, safe_mode: bool = False,
               suppress: list[dict] | None = None, add: list[dict] | None = None) -> dict:
        """One job for all files. `files` = [(upload name, local path)], names already unique and safe.

        `suppress` carries regions a reviewer marked "do not redact", each
        {"page": int, "x0","y0","x1","y1": 0-1}. Sent as a form field like
        safe_mode, so a server that does not know it simply ignores it.
        """
        data = {"project_name": project}
        if safe_mode:
            data["safe_mode"] = "true"  # optional; ignored by servers that do not know it
        if suppress:
            data["suppress"] = json.dumps(suppress)
        if add:
            data["add"] = json.dumps(add)
        try:
            with ExitStack() as stack:
                parts = [("files", (name, stack.enter_context(path.open("rb")), "application/pdf"))
                         for name, path in files]
                resp = self._client.post(f"{PREFIX}/jobs", files=parts, data=data, timeout=600)
        except httpx.HTTPError as exc:
            raise self._fail("submit the redaction job", exc) from exc
        if resp.status_code == 422:
            raise StageFailure("unreadable_input", f"The redaction service received no usable file content "
                               f"({resp.text[:200]}).")
        if resp.status_code >= 500:
            raise StageFailure("service_down", f"The redaction service failed to accept the job "
                               f"(HTTP {resp.status_code}: {resp.text[:200]}).")
        if resp.status_code >= 400:
            raise StageFailure("configuration", f"The redaction service refused the job "
                               f"(HTTP {resp.status_code}: {resp.text[:200]}).")
        body = resp.json()
        if not body.get("ok") or not body.get("job_id"):
            raise StageFailure("configuration", f"The redaction service returned no job id: {str(body)[:200]}")
        return body

    def status(self, job_id: str) -> dict | None:
        try:
            resp = self._client.get(f"{PREFIX}/jobs/{job_id}", timeout=60)
        except httpx.HTTPError as exc:
            raise Transient(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.status_code >= 500:
            raise Transient(f"HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise StageFailure("configuration", f"The redaction service refused a status check "
                               f"(HTTP {resp.status_code}: {resp.text[:200]}).")
        return resp.json()

    def download(self, job_id: str, which: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        written = 0
        try:
            with self._client.stream("GET", f"{PREFIX}/jobs/{job_id}/files/{which}", timeout=300) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    raise StageFailure("service_down" if resp.status_code >= 500 else "configuration",
                                       f"The redaction service could not return its {which} file "
                                       f"(HTTP {resp.status_code}: {resp.text[:200]}).")
                with tmp.open("wb") as out:
                    for chunk in resp.iter_bytes(1024 * 1024):
                        out.write(chunk)
                        written += len(chunk)
        except httpx.HTTPError as exc:
            raise self._fail(f"download the {which} file", exc) from exc
        tmp.replace(dest)
        return written

    def delete(self, job_id: str) -> bool:
        try:
            r = self._client.delete(f"{PREFIX}/jobs/{job_id}", params={"keep_result": "false"}, timeout=60)
            return r.status_code < 400
        except httpx.HTTPError:
            return False

    def purge(self, hours: float | None = None) -> dict:
        data = {"hours": str(hours)} if hours else {}
        try:
            r = self._client.post(f"{PREFIX}/purge", data=data, timeout=120)
        except httpx.HTTPError as exc:
            raise self._fail("purge old jobs", exc) from exc
        if r.status_code >= 400:
            raise StageFailure("service_down", f"The redaction purge failed (HTTP {r.status_code}: {r.text[:200]}).")
        return r.json()
