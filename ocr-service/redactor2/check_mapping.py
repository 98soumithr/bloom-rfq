#!/usr/bin/env python3
"""
Check page-to-item mapping across a folder of real RFQs. Reads only, writes
nothing, makes no model calls, costs nothing. Run it before wiring anything up.

    python3 check_mapping.py /path/to/rfqs/*.pdf
    python3 check_mapping.py /path/to/folder

For each file it prints the items found, the pages each one claims, and
anything that looks wrong. The last section is the one to read: it lists the
files that need a closer look and why.
"""

import sys
from pathlib import Path

import item_map


def collect(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.pdf")))
        elif p.exists():
            paths.append(p)
        else:
            print(f"  skipped, not found: {a}")
    return paths


def main() -> int:
    files = collect(sys.argv[1:])
    if not files:
        print(__doc__)
        return 1

    trouble: list[tuple[str, list[str]]] = []

    for path in files:
        print("=" * 78)
        print(path.name)
        try:
            r = item_map.map_pages(path.read_bytes())
        except Exception as exc:
            print(f"  FAILED to read: {exc}")
            trouble.append((path.name, [f"could not be read: {exc}"]))
            continue

        print(f"  {r['page_count']} pages · {r['item_count']} items · "
              f"roster from {r['roster_source']}")

        for it in r["items"]:
            pg = it["page_numbers"]
            span = f"{pg[0]}-{pg[-1]}" if len(pg) > 1 else (str(pg[0]) if pg else "NONE")
            flag = "  <-- no pages" if not pg else ""
            print(f"    {it['anchor_code']:<18} {it['page_count']:>2} pages  ({span}){flag}")

        if r["unmapped_pages"]:
            print(f"  unmapped pages: {r['unmapped_pages']}")

        if r["warnings"]:
            for w in r["warnings"]:
                print(f"  WARNING: {w}")
            trouble.append((path.name, r["warnings"]))

        # Pages that found codes but were not assigned are the interesting
        # failures -- something was there and we could not place it.
        odd = [d for d in r["page_detail"]
               if d["item"] is None and d["codes_seen"]
               and d["why"] != "schedule page"]
        for d in odd:
            print(f"  page {d['page']}: {d['why']} · saw {d['codes_seen'][:4]}")

    print("=" * 78)
    if trouble:
        print(f"{len(trouble)} of {len(files)} files need a look:\n")
        for name, warns in trouble:
            print(f"  {name}")
            for w in warns:
                print(f"      {w}")
    else:
        print(f"All {len(files)} files mapped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
