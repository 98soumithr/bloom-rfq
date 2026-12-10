"""Configuration, read once from the environment.

Every limit in the spec is configurable here. `Settings.from_env()` is the only
place that reads os.environ, so tests can build a Settings object directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

GB = 1024 ** 3
MB = 1024 ** 2


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def parse_health_urls(raw: str) -> list[tuple[str, str]]:
    """`name=url,name2=url2` or bare urls (name derived from host:port)."""
    out: list[tuple[str, str]] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk and not chunk.startswith("http"):
            name, url = chunk.split("=", 1)
        else:
            url = chunk
            name = url.split("//", 1)[-1].split("/", 1)[0]
        out.append((name.strip(), url.strip()))
    return out


@dataclass
class Settings:
    data_dir: Path = Path("./data")
    ingest_api_key: str = ""
    session_secret: str = ""
    root_path: str = ""  # e.g. "/rfqc" behind Caddy
    console_base_url: str = "http://localhost:8090"
    api_base_url: str = ""  # base n8n uses to download files; defaults to console_base_url
    cookie_secure: bool = False
    session_max_age_s: int = 12 * 3600

    anthropic_api_key: str = ""
    classifier_model: str = "claude-sonnet-4-6"
    # The maintenance assistant that reads problem reports. Same credential as
    # the pipeline, its own model setting, so it can be pointed at a stronger
    # model for reading code without disturbing the page classifier that every
    # run depends on.
    assist_model: str = "claude-sonnet-4-6"
    # Reads handwritten marks off a scan. Tuned against Tresind, SOCO and
    # Hamilton in September; changing it means re-proving against those.
    handnotes_model: str = "claude-sonnet-4-6"
    claude_check_s: float = 600.0
    classify_confidence_threshold: float = 0.7
    llm_timeout_s: int = 60
    llm_max_image_bytes: int = 1_500_000  # total page-render payload per document
    verify_rows: bool = True  # Claude checks every extracted sheet row against its own pages
    verify_max_rows: int = 150

    pipeline_mode: str = "shadow"  # shadow | full
    extraction_url: str = "http://bloom-rfq-ocr-service-1:8085"
    extraction_api_key: str = ""
    extraction_poll_s: float = 20.0
    extraction_min_budget_s: int = 20 * 60      # run budget = max(min, per_page x pages) x multiplier
    extraction_per_page_s: int = 90
    extraction_queue_budget_s: int = 2 * 3600   # how long a job may sit "queued" (jobs are sequential)
    extraction_poll_grace_s: int = 300          # connection errors / 5xx tolerated while polling (restarts)
    redactor_url: str = "http://bloom-rfq-ocr-service-1:8000"
    redactor_poll_s: float = 25.0
    redactor_min_budget_s: int = 20 * 60
    # How long a job may sit at the SAME stage before we call it hung. A slow
    # job is not a failed job: the services report their stage as they work, so
    # this watches progress rather than the clock.
    redactor_stall_s: int = 25 * 60
    redactor_per_page_s: int = 60
    redactor_queue_budget_s: int = 2 * 3600
    redactor_poll_grace_s: int = 300
    # TEST ONLY. When false, the "Treat this file as NOT redacted" / missing-key hard-fail rules are
    # recorded as informational flags instead of failing the run. Never set false in production.
    redactor_unverified_is_fatal: bool = True
    # 9 Dec 2026 (Sunny/Jordan): a redaction flag must never block delivery.
    # An over-redaction finding (a box over picture content, e.g. a designer
    # logo) is now informational: the sheet, item folders and the redacted PDF
    # all deliver, with the PDF flagged 'may need review'. The unverified rule
    # above stays fatal -- that one means names might still be readable.
    redactor_overredaction_is_fatal: bool = False
    health_urls: list[tuple[str, str]] = field(default_factory=list)
    required_services: list[str] = field(default_factory=lambda: ["extraction", "redaction"])

    alert_email: str = "manyamsoumithreddy@gmail.com"
    # Who the alerts go TO: the trigger list - the senders allowed to start a run.
    # The people who get told are then exactly the people who can act. Held here
    # rather than hardcoded in notify, so adding a sender is one env change.
    # ALERT_RECIPIENTS overrides it; an empty list falls back to alert_email.
    alert_recipients: list[str] = field(default_factory=lambda: [
        "jenny@bloomlightinggroup.com",
        "chris@bloomlightinggroup.com",
    ])
    # CC on every completion alert (Jordan). ALERT_CC overrides it.
    alert_cc: list[str] = field(default_factory=lambda: [
        "jordan@seemoreco.com",
    ])
    # The address our alerts are sent FROM (the n8n Gmail account). Empty = SMTP_FROM, else ALERT_EMAIL.
    alert_sender: str = ""
    notify_max_attempts: int = 10     # failed sends (ok:false) before an alert is marked failed
    notify_max_handouts: int = 30     # times handed to n8n without any answer before it is marked failed
    sales_domains: list[str] = field(default_factory=lambda: ["bloomlightinggroup.com"])
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_starttls: bool = True

    dropbox_root: str = "/BLG/SHADOW - PROJECTS QUOTED 2026-2027 CHINA"
    dropbox_web_base: str = "https://www.dropbox.com/home"
    # Master Quote Sheet (7 Oct 2026): rows logged through n8n; the path may be a Dropbox "id:..." or a path.
    master_sheet_enabled: bool = True
    master_sheet_path: str = "id:p3BeggtATQAAAAAAAAAPfg"  # SHADOW copy of Bloom Master Quote Sheet 2026.xlsx
    #        production sheet, for the cutover: id:p3BeggtATQAAAAAAAAAO5g
    master_sheet_max_attempts: int = 12

    # NDA retention: local run files are purged this long after a run finishes; the redactor's
    # own purge endpoint is called once per redactor_purge_every_s (full mode).
    retention_days: float = 30.0
    purge_every_s: int = 3600
    redactor_purge_every_s: int = 24 * 3600

    # Limits
    # Raised from 150 MB on 19 Nov 2026: a 147 MB RFQ arrived and the old
    # ceiling left almost no headroom. Ingest streams to disk in 1 MB chunks,
    # so a bigger number costs disk, not memory.
    max_eml_bytes: int = 300 * MB
    zip_max_total_bytes: int = 1 * GB
    zip_max_files: int = 500
    zip_max_ratio: float = 100.0
    max_mime_depth: int = 3
    disk_reserve_bytes: int = 2 * GB
    disk_multiplier: float = 3.0
    safe_mode_bytes: int = 25 * MB
    safe_mode_pages: int = 60
    safe_mode_mp: float = 40.0
    hard_stop_mp: float = 250.0
    hard_stop_pages: int = 1000
    output_flag_bytes: int = 150 * MB

    # Retry policy
    service_retry_every_s: int = 120
    service_retry_max_s: int = 30 * 60
    disk_retry_every_s: int = 300
    delivery_max_retries: int = 3
    delivery_backoff_s: list[int] = field(default_factory=lambda: [60, 300, 900])

    # Login rate limit
    login_max_attempts: int = 5
    login_window_s: int = 600

    admin_email: str = ""
    admin_password: str = ""
    worker_enabled: bool = True
    worker_threads: int = 1          # >1 runs several RFQs at once; claim_next is
                                     # safe for it (db.tx uses BEGIN IMMEDIATE)
    health_poll_s: int = 15

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rfq.sqlite3"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def incoming_dir(self) -> Path:
        return self.data_dir / "incoming"

    @property
    def alert_from(self) -> str:
        return (self.alert_sender or self.smtp_from or self.alert_email).strip().lower()

    @property
    def smtp_enabled(self) -> bool:
        return bool(self.smtp_host)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.anthropic_api_key)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.runs_dir, self.incoming_dir):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        root = _env("ROOT_PATH").rstrip("/")
        if root and not root.startswith("/"):
            root = "/" + root
        mode = _env("PIPELINE_MODE", "shadow").lower()
        if mode not in ("shadow", "full"):
            raise ValueError(f"PIPELINE_MODE must be shadow or full, got {mode!r}")
        backoff = [int(x) for x in _env("DELIVERY_BACKOFF_S", "60,300,900").split(",") if x.strip()]
        return cls(
            data_dir=Path(_env("DATA_DIR", "./data")).resolve(),
            ingest_api_key=_env("INGEST_API_KEY"),
            session_secret=_env("SESSION_SECRET"),
            root_path=root,
            console_base_url=_env("CONSOLE_BASE_URL", "http://localhost:8090").rstrip("/"),
            api_base_url=_env("API_BASE_URL").rstrip("/"),
            cookie_secure=_bool("COOKIE_SECURE", False),
            session_max_age_s=_int("SESSION_MAX_AGE_S", 12 * 3600),
            anthropic_api_key=_env("ANTHROPIC_API_KEY"),
            classifier_model=_env("CLASSIFIER_MODEL", "claude-sonnet-4-6"),
            assist_model=_env("ASSIST_MODEL", "claude-sonnet-4-6"),
            handnotes_model=_env("HANDNOTES_MODEL", "claude-sonnet-4-6"),
            claude_check_s=_float("CLAUDE_CHECK_S", 600.0),
            classify_confidence_threshold=_float("CLASSIFY_CONFIDENCE_THRESHOLD", 0.7),
            llm_timeout_s=_int("LLM_TIMEOUT_S", 60),
            llm_max_image_bytes=_int("LLM_MAX_IMAGE_BYTES", 1_500_000),
            verify_rows=_bool("VERIFY_ROWS", True),
            verify_max_rows=_int("VERIFY_MAX_ROWS", 150),
            pipeline_mode=mode,
            extraction_url=_env("EXTRACTION_URL", "http://bloom-rfq-ocr-service-1:8085").rstrip("/"),
            extraction_api_key=_env("EXTRACTION_API_KEY"),
            extraction_poll_s=_float("EXTRACTION_POLL_S", 20.0),
            extraction_min_budget_s=_int("EXTRACTION_MIN_BUDGET_S", 20 * 60),
            extraction_per_page_s=_int("EXTRACTION_PER_PAGE_S", 90),
            extraction_queue_budget_s=_int("EXTRACTION_QUEUE_BUDGET_S", 2 * 3600),
            extraction_poll_grace_s=_int("EXTRACTION_POLL_GRACE_S", 300),
            redactor_url=_env("REDACTOR_URL", "http://bloom-rfq-ocr-service-1:8000").rstrip("/"),
            redactor_poll_s=_float("REDACTOR_POLL_S", 25.0),
            redactor_min_budget_s=_int("REDACTOR_MIN_BUDGET_S", 20 * 60),
            redactor_stall_s=_int("REDACTOR_STALL_S", 25 * 60),
            redactor_per_page_s=_int("REDACTOR_PER_PAGE_S", 60),
            redactor_queue_budget_s=_int("REDACTOR_QUEUE_BUDGET_S", 2 * 3600),
            redactor_poll_grace_s=_int("REDACTOR_POLL_GRACE_S", 300),
            redactor_unverified_is_fatal=_bool("REDACTOR_UNVERIFIED_IS_FATAL", True),
            redactor_overredaction_is_fatal=_bool("REDACTOR_OVERREDACTION_IS_FATAL", False),
            health_urls=parse_health_urls(_env("HEALTH_URLS")),
            required_services=[s.strip() for s in _env("REQUIRED_SERVICES", "extraction,redaction").split(",") if s.strip()],
            alert_email=_env("ALERT_EMAIL", "manyamsoumithreddy@gmail.com"),
            alert_recipients=[a.strip() for a in
                              _env("ALERT_RECIPIENTS", "jenny@bloomlightinggroup.com,chris@bloomlightinggroup.com").split(",") if a.strip()],
            alert_cc=[a.strip() for a in
                      _env("ALERT_CC", "jordan@seemoreco.com").split(",") if a.strip()],
            alert_sender=_env("ALERT_SENDER"),
            notify_max_attempts=_int("NOTIFY_MAX_ATTEMPTS", 10),
            notify_max_handouts=_int("NOTIFY_MAX_HANDOUTS", 30),
            sales_domains=[d.strip().lower() for d in _env("SALES_DOMAINS", "bloomlightinggroup.com").split(",") if d.strip()],
            smtp_host=_env("SMTP_HOST"),
            smtp_port=_int("SMTP_PORT", 587),
            smtp_user=_env("SMTP_USER"),
            smtp_password=_env("SMTP_PASSWORD"),
            smtp_from=_env("SMTP_FROM"),
            smtp_starttls=_bool("SMTP_STARTTLS", True),
            master_sheet_enabled=_bool("MASTER_SHEET_ENABLED", True),
            master_sheet_path=_env("MASTER_SHEET_PATH", "id:p3BeggtATQAAAAAAAAAPfg"),
            master_sheet_max_attempts=_int("MASTER_SHEET_MAX_ATTEMPTS", 12),
            dropbox_root="/BLG/SHADOW - PROJECTS QUOTED 2026-2027 CHINA",  # 27 Oct 2026: the client's shadow folder,
            #        shared with rfq-agent@bloomlightinggroup.com. Production folder for the
            #        cutover: /BLG/PROJECTS QUOTED 2026-2027 CHINA (not shared with the agent yet).
            dropbox_web_base=_env("DROPBOX_WEB_BASE", "https://www.dropbox.com/home").rstrip("/"),
            retention_days=_float("RETENTION_DAYS", 30.0),
            purge_every_s=_int("PURGE_EVERY_S", 3600),
            redactor_purge_every_s=_int("REDACTOR_PURGE_EVERY_S", 24 * 3600),
            max_eml_bytes=_int("MAX_EML_BYTES", 300 * MB),
            zip_max_total_bytes=_int("ZIP_MAX_TOTAL_BYTES", 1 * GB),
            zip_max_files=_int("ZIP_MAX_FILES", 500),
            zip_max_ratio=_float("ZIP_MAX_RATIO", 100.0),
            max_mime_depth=_int("MAX_MIME_DEPTH", 3),
            disk_reserve_bytes=_int("DISK_RESERVE_BYTES", 2 * GB),
            disk_multiplier=_float("DISK_MULTIPLIER", 3.0),
            safe_mode_bytes=_int("SAFE_MODE_BYTES", 25 * MB),
            safe_mode_pages=_int("SAFE_MODE_PAGES", 60),
            safe_mode_mp=_float("SAFE_MODE_MP", 40.0),
            hard_stop_mp=_float("HARD_STOP_MP", 250.0),
            hard_stop_pages=_int("HARD_STOP_PAGES", 1000),
            output_flag_bytes=_int("OUTPUT_FLAG_BYTES", 150 * MB),
            service_retry_every_s=_int("SERVICE_RETRY_EVERY_S", 120),
            service_retry_max_s=_int("SERVICE_RETRY_MAX_S", 30 * 60),
            disk_retry_every_s=_int("DISK_RETRY_EVERY_S", 300),
            delivery_max_retries=_int("DELIVERY_MAX_RETRIES", 3),
            delivery_backoff_s=backoff or [60, 300, 900],
            login_max_attempts=_int("LOGIN_MAX_ATTEMPTS", 5),
            login_window_s=_int("LOGIN_WINDOW_S", 600),
            admin_email=_env("ADMIN_EMAIL"),
            admin_password=_env("ADMIN_PASSWORD"),
            worker_enabled=_bool("WORKER_ENABLED", True),
            worker_threads=_int("WORKER_THREADS", 1),
            health_poll_s=_int("HEALTH_POLL_S", 15),
        )

    def validate(self) -> list[str]:
        """Problems that make the service unsafe to start."""
        problems = []
        if not self.ingest_api_key:
            problems.append("INGEST_API_KEY is not set (the ingest API would be open)")
        if len(self.session_secret) < 32:
            problems.append("SESSION_SECRET must be at least 32 characters")
        return problems
