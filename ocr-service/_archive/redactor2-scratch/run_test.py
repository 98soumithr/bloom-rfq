#!/usr/bin/env python3
import base64, json, time, urllib.request

with open("/app/elene_test.pdf", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

body = json.dumps({
    "files": [{"name": "elene_test.pdf", "data_b64": b64}],
    "project_name": "The Elene",
    "skip_review": True
}).encode()

req = urllib.request.Request(
    "http://127.0.0.1:8000/redactor/v2/jobs/json",
    data=body,
    headers={"Content-Type": "application/json"}
)
resp = json.loads(urllib.request.urlopen(req, timeout=30).read())
job_id = resp["job_id"]
print(f"Job {job_id} submitted", flush=True)

for attempt in range(120):
    time.sleep(3)
    st = json.loads(urllib.request.urlopen(
        f"http://127.0.0.1:8000/redactor/v2/jobs/{job_id}",
        timeout=10
    ).read())
    status = st.get("status", "")
    if status == "done":
        print(f"Done in {st.get('elapsed_s','?')}s", flush=True)
        for fl in st.get("flags", []):
            pg = fl.get("page", "?")
            det = fl.get("detail", fl.get("message", ""))
            tp = fl.get("type", "")
            print(f"  [p{pg}] [{tp}] {det[:200]}", flush=True)
        print(f"\nEntities: {json.dumps(st.get('entities',[]))[:400]}", flush=True)
        break
    elif status == "error":
        print(f"ERROR: {json.dumps(st)[:500]}", flush=True)
        break
    elif attempt % 15 == 0:
        print(f"  ...{status}/{st.get('stage','')} ({attempt*3}s)", flush=True)
else:
    print("Timeout")
