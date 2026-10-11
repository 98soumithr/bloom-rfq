"""Stage 11 — verify: the run is Done only when every file is confirmed delivered.

Reached after n8n confirmed the last upload. Re-reads the delivery rows: every file must be
'delivered', the set must match what the deliver stage planned, and each local file must still
have the sha256 that was handed to n8n.
"""
from __future__ import annotations

from ..db import loads
from ..failures import StageFailure
from .context import RunContext
from .unpack import sha256_file


def run(ctx: RunContext) -> dict:
    rows = ctx.db.all("SELECT * FROM deliveries WHERE run_id = ? ORDER BY id", (ctx.run_id,))
    planned = (ctx.load_output("deliver") or {}).get("paths") or []
    missing = sorted(set(planned) - {r["dropbox_path"] for r in rows})
    open_rows = [r for r in rows if r["status"] != "delivered"]
    if missing or open_rows or not rows:
        what = [f"{r['dropbox_path']} ({r['status']})" for r in open_rows[:5]] + [f"{p} (no delivery record)" for p in missing[:5]]
        raise StageFailure("delivery_failed", "Not every file is confirmed in Dropbox: " + ("; ".join(what) or "no files"),
                           tried=["Checked every delivery record after n8n's last confirmation"],
                           suggestion="Check the n8n 'RFQ Delivery' workflow, then 'Rerun from failed stage' "
                                      "(only undelivered files are sent again).", rerun_stage="deliver")
    changed, mismatched, checked = [], [], 0
    for r in rows:
        p = ctx.run_dir / r["local_path"]
        if p.exists() and sha256_file(p) != r["sha256"]:
            changed.append(r["dropbox_path"])
        meta = loads(r["dropbox_meta"], None) if "dropbox_meta" in r.keys() else None
        if isinstance(meta, dict):
            checked += 1
            if meta.get("size") is not None and int(meta["size"]) != r["bytes"]:
                mismatched.append(f"{r['dropbox_path']} (Dropbox size {meta['size']}, expected {r['bytes']})")
            elif meta.get("content_hash") and r["content_hash"] and meta["content_hash"] != r["content_hash"]:
                mismatched.append(f"{r['dropbox_path']} (Dropbox content_hash differs)")
    bad = [r for r in rows if any(r["dropbox_path"] in m for m in mismatched + changed)]
    for r in bad:  # not delivered any more: a rerun from Deliver hands exactly these to n8n again
        ctx.db.update("deliveries", r["id"], status="failed", last_error="verification failed")
    if mismatched:
        raise StageFailure("delivery_failed", "Dropbox holds different bytes than were sent: " + "; ".join(mismatched[:5]),
                           tried=["Compared the size and content_hash Dropbox reported with the local file"],
                           suggestion="'Rerun from failed stage' uploads those files again (it resumes at Deliver).",
                           rerun_stage="deliver")
    if changed:
        raise StageFailure("delivery_failed", "Local files changed after they were handed to n8n: " + "; ".join(changed[:5]),
                           tried=["Compared each file's sha256 with the one recorded at delivery"],
                           suggestion="'Rerun from failed stage' uploads the current files again (it resumes at Deliver).",
                           rerun_stage="deliver")
    ctx.log(f"Verified: {len(rows)} file(s) confirmed in Dropbox, checksums unchanged"
            + (f"; {checked} matched Dropbox's size and content_hash" if checked else ""), stage="verify")
    return {"confirmed": len(rows), "dropbox_checked": checked, "files": [r["dropbox_path"] for r in rows]}


def summary_line(out: dict) -> str:
    return f"{out.get('confirmed', 0)} file(s) confirmed"
