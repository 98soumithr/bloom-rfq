"""
Run a redaction from the command line inside the container -- no n8n, no HTTP.

    python -m redactor2.cli /tmp/swish.pdf --project "Swish Louisville"
    python -m redactor2.cli a.pdf b.pdf --project "Test" --out /tmp/r2_test

Prints the result summary; files land in the --out folder.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or f"/tmp/r2_cli_{int(time.time())}")
    res = run(out, [Path(p) for p in a.pdfs], a.project,
              progress=lambda s: print(f"  … {s}", flush=True))
    slim = {k: v for k, v in res.items() if k not in ("flags",)}
    print(json.dumps(slim, indent=2))
    print(f"\n{len(res['flags'])} flags:")
    for f in res["flags"][:60]:
        print(f"  [{f['severity']}] p{f['page']}: {f['detail']}")
    print(f"\nfiles in {out}")


if __name__ == "__main__":
    main()
