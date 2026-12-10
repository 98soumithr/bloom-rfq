import urllib.request, json

resp = urllib.request.urlopen("http://127.0.0.1:8000/redactor/v2/jobs/6e49da4abb73", timeout=30)
result = json.loads(resp.read())

# Get the factory PDF to look at actual redaction coverage
# Check all pages for their box details
print("=== Downloading factory PDF to check ===")

# Get the output files
import os
job_dir = "/app/jobs/6e49da4abb73"
if os.path.isdir(job_dir):
    for fn in os.listdir(job_dir):
        print(f"  {fn}")
else:
    print(f"  Job dir not found at {job_dir}")
    # Try alternate paths
    for d in ["/app/data/jobs", "/tmp/jobs", "/app/output"]:
        if os.path.isdir(d):
            print(f"  Found: {d}")
            for fn in os.listdir(d)[:10]:
                print(f"    {fn}")

# Let's check the flags more carefully for what pages have rotated text
flags = result.get("flags", [])
for f in flags:
    if "rotat" in str(f).lower() or "napa" in str(f).lower() or "valley" in str(f).lower() or "parts" in str(f).lower() or "labor" in str(f).lower():
        print(f"\nRelevant flag: {f}")

# Check templates (register) for what was matched
templates = result.get("templates", {})
if templates:
    print(f"\nTemplates: {json.dumps(templates, indent=2)[:2000]}")
