"""
REGRESS -- did this change do what I thought, and nothing else?

Three self-inflicted faults in two days got past me because every fix was
checked only against the document that exposed it: a locality rule tightened
for one package left a property's city readable in another; a 1-bit encoding
added for drawing sheets destroyed a product photograph; a rectangle helper
returned floats and killed a finished job at the last step. Each was visible
the day it was written, to anyone who re-ran the other files.

This does that re-run. No answer keys, nothing to maintain: snapshot the whole
corpus before a change, snapshot it after, and diff. What comes back is every
page whose boxes moved, and what the text under them says.

    python -m redactor2.regress snap  ~/corpus  before.json
    # ... install a change ...
    python -m redactor2.regress snap  ~/corpus  after.json
    python -m redactor2.regress diff  before.json after.json

Two things make this cheap enough to run on every change. Claude answers are
cached by page, so a second snapshot re-uses them and costs almost nothing --
which also means a diff shows what the CODE did, not what the model felt like
saying today. And nothing here needs a person: the output is a list of pages
to look at, ordered by how much they moved.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path


def _boxes(decisions: dict) -> dict:
    """page -> {(rounded box): short text}, for everything actually painted."""
    out: dict[int, dict] = {}
    for c in decisions.get("painted", []):
        page = c.get("page", 0)
        for b in c.get("boxes", []):
            key = (round(b[0] / 4), round(b[1] / 4), round(b[2] / 4), round(b[3] / 4))
            out.setdefault(page, {})[key] = {
                "text": (c.get("text") or "")[:60],
                "source": c.get("source", ""),
            }
    return out


def snap(corpus: Path, out_path: Path, limit: int = 0) -> int:
    """Run every PDF in `corpus` and record what was painted."""
    from .pipeline import run

    pdfs = sorted(p for p in corpus.glob("*.pdf"))
    if limit:
        pdfs = pdfs[:limit]
    if not pdfs:
        print("no PDFs in", corpus)
        return 1

    snapshot = {"taken": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}
    for i, pdf in enumerate(pdfs, 1):
        job = Path(tempfile.mkdtemp(prefix="regress_"))
        t0 = time.time()
        print(f"[{i}/{len(pdfs)}] {pdf.name} ...", flush=True)
        try:
            result = run(job, [pdf], pdf.stem)
            dec = json.loads((job / "decisions.json").read_text())
            flags = Counter(f.get("severity", "?") for f in result.get("flags", []))
            snapshot["files"][pdf.name] = {
                "pages": result.get("pages_in", 0),
                "boxes": {str(p): {"|".join(map(str, k)): v for k, v in bx.items()}
                          for p, bx in _boxes(dec).items()},
                "flags": dict(flags),
                "needs_review": bool(result.get("needs_review")),
                "scorecard": result.get("scorecard", {}),
                "seconds": round(time.time() - t0, 1),
                "errors": result.get("errors", [])[:3],
            }
        except Exception as exc:                       # a crash is a result too
            snapshot["files"][pdf.name] = {"failed": f"{type(exc).__name__}: {exc}"}
            print("   FAILED:", exc)
        finally:
            shutil.rmtree(job, ignore_errors=True)

    out_path.write_text(json.dumps(snapshot))
    print(f"\nwrote {out_path}  ({len(pdfs)} files)")
    return 0


def diff(before_path: Path, after_path: Path, show: int = 6) -> int:
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())

    names = sorted(set(before["files"]) | set(after["files"]))
    moved_pages = total_added = total_gone = 0

    for name in names:
        b, a = before["files"].get(name, {}), after["files"].get(name, {})
        if "failed" in a and "failed" not in b:
            print(f"\n{name}\n   NOW FAILS: {a['failed']}")
            continue
        if "failed" in b and "failed" not in a:
            print(f"\n{name}\n   now runs (was: {b['failed']})")
        if "boxes" not in a or "boxes" not in b:
            continue

        lines = []
        for page in sorted(set(b["boxes"]) | set(a["boxes"]), key=lambda x: int(x)):
            bb, aa = b["boxes"].get(page, {}), a["boxes"].get(page, {})
            added = [aa[k] for k in aa.keys() - bb.keys()]
            gone = [bb[k] for k in bb.keys() - aa.keys()]
            if not added and not gone:
                continue
            moved_pages += 1
            total_added += len(added)
            total_gone += len(gone)
            lines.append(f"   p{page}: +{len(added)} / -{len(gone)}")
            for d in added[:show]:
                lines.append(f"        + {d['source']:<12} {d['text']!r}")
            for d in gone[:show]:
                lines.append(f"        - {d['source']:<12} {d['text']!r}")
        fb, fa = b.get("flags", {}), a.get("flags", {})
        if lines or fb != fa or b.get("scorecard") != a.get("scorecard"):
            print(f"\n{name}")
            if fb != fa:
                print(f"   flags {fb} -> {fa}")
            if b.get("scorecard") != a.get("scorecard"):
                print(f"   scorecard {b.get('scorecard')} -> {a.get('scorecard')}")
            print("\n".join(lines))

    print(f"\n{'-' * 60}")
    print(f"pages that moved: {moved_pages} | boxes added: {total_added} | "
          f"boxes withdrawn: {total_gone}")
    print("Every line above is a page to look at. A change you did not intend\n"
          "is a regression, whichever direction it went.")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    cmd = argv[1]
    if cmd == "snap" and len(argv) >= 4:
        limit = int(argv[4]) if len(argv) > 4 else 0
        return snap(Path(argv[2]), Path(argv[3]), limit)
    if cmd == "diff" and len(argv) >= 4:
        return diff(Path(argv[2]), Path(argv[3]))
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
