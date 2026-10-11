"""Polling helper shared by the redact and extract stages.

A remote job is polled until it is done, failed or unknown. Budgets:
  * queued:  up to `queue_budget_s` (jobs on both services run one at a time),
  * running: up to `run_budget_s`, counted from the first time we saw it running
             (persisted by the caller, so a resumed run keeps counting),
  * outages: connection errors / 5xx are tolerated for `grace_s` (supervised restarts take seconds).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from ..clients.extraction import Transient
from ..failures import StageFailure


@dataclass
class PollBudget:
    poll_s: float
    queue_budget_s: float
    run_budget_s: float
    grace_s: float


def poll_job(get: Callable[[], dict | None], budget: PollBudget, *, service: str, job_id: str,
             state: dict, on_status: Callable[[dict], None] | None = None,
             sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time) -> dict:
    """Return the final status dict, or {"status": "unknown"} when the service no longer knows the job.

    `state` is the caller's persisted progress entry: `queued_since` / `running_since` (epoch s)
    are stored in it so budgets survive a resume.
    """
    outage_since: float | None = None
    last_err = ""
    while True:
        now = clock()
        try:
            st = get()
            outage_since = None
        except Transient as exc:
            last_err = str(exc)
            outage_since = outage_since or now
            if now - outage_since > budget.grace_s:
                raise StageFailure("service_down", f"The {service} service stopped answering while job {job_id} was "
                                   f"running ({last_err}) and did not come back within {budget.grace_s / 60:.0f} min.",
                                   tried=[f"Kept polling job {job_id} for {budget.grace_s / 60:.0f} min"])
            sleep(budget.poll_s)
            continue
        if st is None:
            return {"status": "unknown"}
        status = st.get("status")
        if status == "running":
            state.setdefault("running_since", now)
        elif status not in ("done", "failed"):
            state.setdefault("queued_since", now)
        if on_status:
            on_status(st)
        if status in ("done", "failed"):
            return st
        if status == "running":
            if now - state["running_since"] > budget.run_budget_s:
                raise StageFailure("timeout", f"The {service} job {job_id} was still running at stage "
                                   f"{st.get('stage')!r} after {budget.run_budget_s / 60:.0f} minutes (budget scaled by "
                                   "page count). It may be hung.",
                                   tried=[f"Polled job {job_id} every {budget.poll_s:.0f} s"])
        else:  # created / queued / waiting for a slot
            if now - state["queued_since"] > budget.queue_budget_s:
                raise StageFailure("timeout", f"The {service} job {job_id} waited in the queue for more than "
                                   f"{budget.queue_budget_s / 60:.0f} minutes without starting.",
                                   tried=[f"Polled job {job_id} every {budget.poll_s:.0f} s"])
        sleep(budget.poll_s)
