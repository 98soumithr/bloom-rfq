"""Run a job from the command line, no n8n. For smoke tests and the harness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run
from .policy import load as load_policy


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m redactor2.cli")
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--project", default="TEST")
    ap.add_argument("--out", type=Path, default=Path("/tmp/redactor2_job"))
    ap.add_argument("--policy", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_policy()
    if args.policy:
        cfg.update(json.loads(args.policy.read_text()))

    result = run(args.out, list(args.inputs), args.project, policy=cfg,
                 progress=lambda s: print(f"  .. {s}", flush=True))

    sc = result["scorecard"]
    print(f"\npages {result['pages_in']} -> {result['pages_out']}"
          f"   boxes {result['box_rects']} in {result['boxes']} matches")
    print(f"entities: " + ", ".join(
        f"{e['name']} ({e['type']})" for e in result["entities"]) or "(none)")
    print(f"LEAKS {sc['leaks']}   WRONGLY REMOVED {sc['wrongly_removed']}")
    print(f"size {result['size_mb']} MB   {result['elapsed_s']}s   "
          f"{result['claude']['calls']} Claude calls")
    for f in result["flags"][:40]:
        print(f"  [{f['severity']}] p{f['page']}: {f['detail'][:110]}")
    print(f"\nfactory: {result['files']['factory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
