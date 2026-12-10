import urllib.request, json, sys

resp = urllib.request.urlopen("http://127.0.0.1:8000/redactor/v2/jobs/6e49da4abb73", timeout=30)
result = json.loads(resp.read())
print("Status:", result.get("status"))
print("Keys:", list(result.keys()))
files = result.get("files", [])
print("Num files:", len(files))
for f in files:
    print("File keys:", list(f.keys()))
    name = f.get("name", "?")
    pages = f.get("pages", [])
    print(f"File: {name}, Pages: {len(pages)}")
    for pg in pages:
        pn = pg.get("page")
        pk = list(pg.keys())
        hits = pg.get("hits", [])
        redactions = pg.get("redactions", [])
        boxes = pg.get("boxes", [])
        print(f"  Page {pn}: keys={pk} hits={len(hits)} redactions={len(redactions)} boxes={len(boxes)}")
        for h in hits[:5]:
            print(f"    hit: {h}")
        for r in redactions[:5]:
            t = r.get("text", r.get("matched", ""))[:60]
            print(f"    redaction: {t}")
        for b in boxes[:5]:
            t = str(b)[:80]
            print(f"    box: {t}")
