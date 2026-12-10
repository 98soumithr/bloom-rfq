"""FastAPI application factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, api, auth, console, simple
from .config import Settings
from .db import Database
from .health import HealthMonitor
from .maintenance import Maintenance
from .worker import Worker, recover_on_startup

log = logging.getLogger("rfq_console")
STATIC_DIR = Path(__file__).parent / "static"

CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")


@dataclass
class AppState:
    settings: Settings
    db: Database
    sessions: auth.Sessions
    health: HealthMonitor
    worker: Worker | None


def create_app(settings: Settings | None = None, *, start_worker: bool | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    problems = settings.validate()
    if problems:
        raise RuntimeError("Refusing to start: " + "; ".join(problems))
    settings.ensure_dirs()
    db = Database(settings.db_path)
    health = HealthMonitor(settings, db)
    run_worker = settings.worker_enabled if start_worker is None else start_worker
    worker = Worker(settings, db, health)
    maintenance = Maintenance(settings, db)
    state = AppState(settings, db, auth.Sessions(settings), health, worker)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Starlette 1.x has no on_event: startup/shutdown live here.
        created = auth.ensure_first_admin(settings, db)
        if created:
            log.warning("created first admin user %s from ADMIN_EMAIL", created)
        failed = recover_on_startup(settings, db)
        if failed:
            log.warning("marked %d run(s) failed after restart: %s", len(failed), ", ".join(failed))
        health.start()
        if run_worker:
            worker.start()
            maintenance.start()  # retention purge; same switch as the worker (tests run it by hand)
        yield
        worker.stop()
        maintenance.stop()
        health.stop()

    app = FastAPI(title="rfq-console", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.rfq = state

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Content-Security-Policy", CSP)
        if request.url.path.startswith(f"{settings.root_path}/console"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.get(f"{settings.root_path}/healthz", include_in_schema=False)
    def healthz():
        return JSONResponse({"ok": True, "version": __version__, "mode": settings.pipeline_mode,
                             "worker_alive": worker.alive if run_worker else None, "queue": db.queue_length()})

    app.mount(f"{settings.root_path}/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(api.build_router(state))
    app.include_router(console.build_router(state))
    # 18 Oct 2026: the secret-link status page. Status only, no auth, no
    # downloads, no POST -- see simple.py's docstring.
    app.include_router(simple.build_router(state))
    return app


def main() -> None:  # pragma: no cover - used by `python -m rfq_console.app`
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=8090, proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":  # pragma: no cover
    main()
