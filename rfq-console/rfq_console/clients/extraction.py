"""Client for the extraction service (rev2 wrapper, port 8085).

API (X-API-Key on every /v2 call), verified against rev2_api.py:
    GET    /health                  {ok, worker_alive, key_configured, template_found, queued}  (no auth)
    POST   /v2/jobs                 {"project": ...} -> {job_id, folder_name}   (extra keys are ignored)
    POST   /v2/jobs/{id}/files      multipart "file", one per call; 409 = job no longer "created"
                                    (after a service restart), 415 = not a PDF
    POST   /v2/jobs/{id}/start
    GET    /v2/jobs/{id}            created|queued|running|done|failed, stage, manifest[kind,path], documents
    GET    /v2/jobs/{id}/files/{n}  download manifest entry n (404 until done)
    DELETE /v2/jobs/{id}            409 while queued/running
Uploads and downloads are streamed (httpx reads/writes the file object in chunks).
"""
from __future__ import annotations

from pathlib import Path

import httpx

from ..failures import StageFailure

MANIFEST_KINDS = {"factory_sheet", "original", "item_pdf", "item_image", "review_json"}


class Transient(Exception):
    """Connection refused / timeout / 5xx while polling: the service may be restarting."""


class JobGone(Exception):
    """The job can no longer be used (409 on upload after a restart, or 404)."""


class NotAPdf(Exception):
    pass


class ExtractionClient:
    def __init__(self, base_url: str, api_key: str, *, timeout: float = 120.0,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.Client(base_url=self.base_url, headers={"X-API-Key": api_key},
                                    timeout=httpx.Timeout(timeout, connect=10.0), transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ errors
    def _check(self, resp: httpx.Response, what: str) -> httpx.Response:
        if resp.status_code < 400:
            return resp
        detail = resp.text[:300]
        if resp.status_code in (401, 403):
            raise StageFailure("configuration", f"The extraction service rejected the API key while trying to {what} "
                               f"(HTTP {resp.status_code}).",
                               suggestion="Set EXTRACTION_API_KEY to the same value as REV2_API_KEY in the OCR container.")
        if resp.status_code == 503 and "key" in detail.lower():
            raise StageFailure("configuration", f"The extraction service has no API key configured ({detail}).",
                               suggestion="Set REV2_API_KEY in the OCR container and restart it.")
        if resp.status_code >= 500:
            raise StageFailure("service_down", f"The extraction service failed to {what} (HTTP {resp.status_code}: {detail}).")
        raise StageFailure("configuration", f"The extraction service refused to {what} (HTTP {resp.status_code}: {detail}).")

    def _call(self, method: str, url: str, what: str, **kw) -> httpx.Response:
        try:
            return self._check(self._client.request(method, url, **kw), what)
        except httpx.TimeoutException as exc:
            raise StageFailure("timeout", f"The extraction service did not answer in time while trying to {what} ({exc}).")
        except httpx.TransportError as exc:
            raise StageFailure("service_down", f"Could not reach the extraction service at {self.base_url} "
                               f"to {what} ({type(exc).__name__}).")

    # ------------------------------------------------------------ API
    def health(self) -> dict:
        """{ok, worker_alive, ...} or {ok: False, error} when unreachable."""
        try:
            r = self._client.get("/health", timeout=5)
            if r.status_code >= 500:
                return {"ok": False, "worker_alive": False, "error": f"HTTP {r.status_code}"}
            data = r.json()
            return data if isinstance(data, dict) else {"ok": False, "error": "unexpected health payload"}
        except (httpx.HTTPError, ValueError) as exc:
            return {"ok": False, "worker_alive": False, "error": type(exc).__name__}

    def create_job(self, project: str) -> dict:
        data = self._call("POST", "/v2/jobs", "create a job", json={"project": project}).json()
        if "job_id" not in data:
            raise StageFailure("configuration", f"The extraction service returned no job_id: {str(data)[:200]}")
        return data

    def upload_file(self, job_id: str, path: Path, filename: str) -> dict:
        try:
            with path.open("rb") as fh:  # httpx streams the file object in chunks
                resp = self._client.post(f"/v2/jobs/{job_id}/files",
                                         files={"file": (filename, fh, "application/pdf")})
        except httpx.TimeoutException as exc:
            raise StageFailure("timeout", f"Uploading {filename} to the extraction service timed out ({exc}).")
        except httpx.TransportError as exc:
            raise StageFailure("service_down", f"Lost the extraction service while uploading {filename} ({type(exc).__name__}).")
        if resp.status_code in (404, 409):
            raise JobGone(f"HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code == 415:
            raise NotAPdf(resp.text[:200])
        return self._check(resp, f"upload {filename}").json()

    def start(self, job_id: str) -> dict:
        return self._call("POST", f"/v2/jobs/{job_id}/start", "start the job").json()

    def status(self, job_id: str) -> dict | None:
        """Job dict, None if the service no longer knows the job; Transient on restarts/outages."""
        try:
            resp = self._client.get(f"/v2/jobs/{job_id}", timeout=60)
        except httpx.HTTPError as exc:
            raise Transient(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.status_code >= 500:
            raise Transient(f"HTTP {resp.status_code}")
        return self._check(resp, "check job status").json()

    def download(self, job_id: str, index: int, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        tmp = dest.with_name(dest.name + ".part")
        try:
            with self._client.stream("GET", f"/v2/jobs/{job_id}/files/{index}", timeout=300) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    self._check(resp, f"download output {index}")
                with tmp.open("wb") as out:
                    for chunk in resp.iter_bytes(1024 * 1024):
                        out.write(chunk)
                        written += len(chunk)
        except httpx.TimeoutException as exc:
            raise StageFailure("timeout", f"Downloading output {index} of job {job_id} timed out ({exc}).")
        except httpx.TransportError as exc:
            raise StageFailure("service_down", f"Lost the extraction service while downloading output {index} ({exc}).")
        tmp.replace(dest)
        return written

    def delete(self, job_id: str) -> bool:
        """Best effort. True when the service confirmed (or no longer knows the job)."""
        try:
            r = self._client.delete(f"/v2/jobs/{job_id}", timeout=30)
            return r.status_code < 400 or r.status_code == 404
        except httpx.HTTPError:
            return False


def looks_like_oom(error: str) -> bool:
    import re
    e = (error or "").lower()
    # Multi-word signals are specific enough to match as substrings.
    if any(k in e for k in ("memoryerror", "out of memory", "exit code 137", "cannot allocate", "oomkilled")):
        return True
    # Bare "oom" / "killed" must be WHOLE WORDS: "oom" matched inside "Boardroom"
    # and "killed" inside "skilled", mislabelling ordinary errors as memory kills.
    return bool(re.search(r"\b(oom|killed)\b", e))


def looks_like_restart(error: str) -> bool:
    e = (error or "").lower()
    return "restarted" in e
