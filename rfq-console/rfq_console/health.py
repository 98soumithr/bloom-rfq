"""Health bar data: dependent services, disk, memory, queue length."""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import httpx

from .config import Settings
from .db import Database


def read_meminfo(path: str = "/proc/meminfo") -> dict:
    vals = {}
    try:
        for line in Path(path).read_text().splitlines():
            key, _, rest = line.partition(":")
            vals[key.strip()] = int(rest.strip().split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return {}
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", vals.get("MemFree", 0))
    return {"total": total, "used": max(total - avail, 0)}


def read_cgroup_memory() -> dict:
    """Container memory (cgroup v2) when a limit is set — what mem_limit: 1g actually enforces."""
    try:
        cur = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        mx = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if mx == "max":
            return {}
        return {"used": cur, "total": int(mx)}
    except (OSError, ValueError):
        return {}


class HealthMonitor:
    def __init__(self, settings: Settings, db: Database):
        self.settings = settings
        self.db = db
        self.state: dict[str, dict] = {name: {"name": name, "url": url, "up": None, "checked_at": None, "detail": "not checked yet"}
                                       for name, url in settings.health_urls}
        if settings.llm_enabled:
            self.state["claude"] = {"name": "Claude", "url": f"Anthropic API · {settings.classifier_model}",
                                    "up": None, "checked_at": None, "detail": "not checked yet"}
        self._claude_checked = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def check_url(self, url: str) -> tuple[bool, str]:
        try:
            r = httpx.get(url, timeout=3.0)
            return r.status_code < 500, f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            return False, type(exc).__name__

    def check_claude(self) -> tuple[bool, str]:
        """Key + model check without spending tokens: GET /v1/models/{model}. 401 = bad key, 404 = model gone."""
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key, timeout=10, max_retries=0)
            client.models.retrieve(self.settings.classifier_model)
            return True, "key and model OK"
        except Exception as exc:  # auth, not found, network
            return False, f"{type(exc).__name__}: {str(exc)[:160]}"

    def check_now(self) -> None:
        for name, url in self.settings.health_urls:
            up, detail = self.check_url(url)
            with self._lock:
                self.state[name] = {"name": name, "url": url, "up": up, "checked_at": time.time(), "detail": detail}
        if self.settings.llm_enabled and time.time() - self._claude_checked >= self.settings.claude_check_s:
            self._claude_checked = time.time()
            up, detail = self.check_claude()
            with self._lock:
                self.state["claude"] = {**self.state.get("claude", {}), "name": "Claude", "up": up,
                                        "checked_at": time.time(), "detail": detail}

    def is_up(self, name: str) -> bool:
        """Live check for a required service (used before full-mode processing)."""
        urls = dict(self.settings.health_urls)
        url = urls.get(name)
        if url is None and name == "extraction":
            url = self.settings.extraction_url + "/health"
        if url is None and name == "redaction":
            url = self.settings.redactor_url + "/redactor/v2/health"
        if url is None:
            return True  # unknown service names are not enforced
        up, detail = self.check_url(url)
        with self._lock:
            self.state[name] = {"name": name, "url": url, "up": up, "checked_at": time.time(), "detail": detail}
        return up

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.check_now()
            except Exception:
                pass
            self._stop.wait(self.settings.health_poll_s)

    def start(self) -> None:
        if self._thread is None and (self.settings.health_urls or self.settings.llm_enabled):
            self._thread = threading.Thread(target=self._loop, name="health-poller", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> dict:
        try:
            du = shutil.disk_usage(self.settings.data_dir)
            disk = {"free": du.free, "total": du.total}
        except OSError:
            disk = {"free": None, "total": None}
        with self._lock:
            services = list(self.state.values())
        mem = read_meminfo()
        return {
            "services": services,
            "disk": disk,
            "disk_low": disk["free"] is not None and disk["free"] < self.settings.disk_reserve_bytes,
            "memory": mem,
            "container_memory": read_cgroup_memory(),
            "queue": self.db.queue_length(),
            "running": (self.db.one("SELECT COUNT(*) AS n FROM runs WHERE status='running'") or {"n": 0})["n"],
            "mode": self.settings.pipeline_mode,
        }
