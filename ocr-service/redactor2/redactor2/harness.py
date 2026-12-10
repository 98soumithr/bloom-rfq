"""
The regression harness.

Nothing else in this project measures whether a change helped. Four test files
produced ten fixes in the mapper and the rate never flattened; the redaction
engine has been through three generations, each fixing the last one's failures
and introducing its own, and every judgement about whether it improved has come
from a person reading a PDF. That does not scale and it does not catch
regressions.

So: a fixed folder of archive RFQs, each with an answer key, scored on the only
two numbers that matter.

    LEAKS             identity still readable in the factory copy
    WRONGLY REMOVED   specification that is no longer readable

Ship at 0 and 0. Anything else is a conversation, not a release.

Layout:

    tests/
      swish/
        input/              one or more PDFs
        answers.json
      hotel_renew/
        ...

answers.json:

    {
      "must_remove": ["Carroll Adams", "Vertie Estudio", "763.370.1057"],
      "must_keep":   ["2700K", "LF-102", "ETL", "CAST BRONZE"],
      "notes": "scanned, no text layer; firm appears only in the title block"
    }

Scoring reads the OUTPUT, not the pipeline's own opinion of itself, so a change
that makes the engine more confident without making it more correct scores
exactly the same.

    python -m redactor2.harness tests/ --out /tmp/harness
    python -m redactor2.harness tests/ --only swish --out /tmp/harness
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .detect import fuzzy_contains, norm
from .pipeline import run
from .policy import load as load_policy
from .read import read_page, render_pages


def _output_text(factory_pdf: Path, work: Path) -> str:
    """Read the delivered file back the way an adversary would."""
    pages, _ = render_pages(factory_pdf, work / "scored", dpi=300)
    parts = []
    for i, png in enumerate(pages, start=1):
        try:
            pr = read_page(png, i, want_rotated=True, deskew=False, psm=6)
        except Exception:
            continue
        parts.append(" ".join(w.text for w in pr.words))
    return norm(" ".join(parts))


def score_case(case: Path, out_root: Path, policy: dict) -> dict:
    inputs = sorted((case / "input").glob("*.pdf"))
    answers = json.loads((case / "answers.json").read_text())
    if not inputs:
        return {"case": case.name, "ok": False, "error": "no input PDFs"}

    job = out_root / case.name
    t0 = time.time()
    try:
        result = run(job, inputs, case.name, policy=policy)
    except Exception as exc:
        return {"case": case.name, "ok": False,
                "error": f"{type(exc).__name__}: {exc}"[:300]}

    text = _output_text(Path(result["files"]["factory"]), job)

    # Fuzzy on both sides, for opposite reasons. A leak must be found even when
    # OCR mangles it, or the score is falsely clean. A kept term must be
    # credited even when OCR mangles it, or the score is falsely alarming.
    leaked = [s for s in answers.get("must_remove", []) if fuzzy_contains(text, s)]
    lost = [s for s in answers.get("must_keep", []) if not fuzzy_contains(text, s)]

    return {
        "case": case.name,
        "ok": True,
        "pages": result["pages_in"],
        "leaks": len(leaked),
        "leaked": leaked,
        "wrongly_removed": len(lost),
        "lost": lost,
        # What the engine THOUGHT, kept beside what actually happened. A gap
        # between the two is itself a finding: it means the flags are not
        # catching the real misses, which is the number the shadow period is
        # meant to establish.
        "self_reported": result["scorecard"],
        "flags": result["flag_counts"],
        "boxes": result["box_rects"],
        "size_mb": result["size_mb"],
        "claude_calls": result["claude"]["calls"],
        "seconds": round(time.time() - t0, 1),
        "notes": answers.get("notes", ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m redactor2.harness")
    ap.add_argument("tests", type=Path)
    ap.add_argument("--out", type=Path, default=Path("/tmp/redactor2_harness"))
    ap.add_argument("--only", default=None, help="run one case by folder name")
    ap.add_argument("--policy", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_policy()
    if args.policy:
        cfg.update(json.loads(args.policy.read_text()))

    cases = sorted(d for d in args.tests.iterdir()
                   if d.is_dir() and (d / "answers.json").exists())
    if args.only:
        cases = [c for c in cases if c.name == args.only]
    if not cases:
        print("no cases found")
        return 2

    rows = []
    for c in cases:
        print(f"--- {c.name}", flush=True)
        row = score_case(c, args.out, cfg)
        rows.append(row)
        if row["ok"]:
            print(f"    leaks {row['leaks']}   wrongly removed "
                  f"{row['wrongly_removed']}   {row['seconds']}s   "
                  f"{row['claude_calls']} calls")
            for s in row["leaked"]:
                print(f"      LEAK  {s}")
            for s in row["lost"]:
                print(f"      LOST  {s}")
        else:
            print(f"    FAILED: {row['error']}")

    total_leaks = sum(r.get("leaks", 0) for r in rows if r["ok"])
    total_lost = sum(r.get("wrongly_removed", 0) for r in rows if r["ok"])
    failed = [r["case"] for r in rows if not r["ok"]]

    summary = {"cases": len(rows), "failed": failed,
               "leaks": total_leaks, "wrongly_removed": total_lost,
               "shippable": total_leaks == 0 and total_lost == 0 and not failed,
               "rows": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "harness.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== {len(rows)} cases   LEAKS {total_leaks}   "
          f"WRONGLY REMOVED {total_lost}")
    print("SHIPPABLE" if summary["shippable"] else "NOT SHIPPABLE")
    return 0 if summary["shippable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
