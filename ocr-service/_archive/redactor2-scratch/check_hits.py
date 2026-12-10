import urllib.request, json, sys

resp = urllib.request.urlopen("http://127.0.0.1:8000/redactor/v2/jobs/6e49da4abb73", timeout=30)
result = json.loads(resp.read())
print("Status:", result.get("status"))
for f in result.get("files", []):
    for pg in f.get("pages", []):
        pn = pg.get("page")
        hits = pg.get("hits", [])
        if hits:
            print(f"Page {pn}: {len(hits)} hits")
            for h in hits:
                print(f"  {h.get('how')}: {h.get('text', '')[:80]}")
