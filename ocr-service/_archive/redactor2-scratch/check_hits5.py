import urllib.request, json

resp = urllib.request.urlopen("http://127.0.0.1:8000/redactor/v2/jobs/6e49da4abb73", timeout=30)
result = json.loads(resp.read())

# Get full scorecard / audit details
flags = result.get("flags", [])
print("=== ALL FLAGS ===")
for f in flags:
    print(f"  Page {f.get('page','?')}: [{f.get('severity')}] {f.get('detail','')[:120]}")

# Check for page 5 specific details
print("\n=== Page-specific info ===")
for f in flags:
    pg = f.get('page')
    if pg in (4, 5):
        print(f"  Page {pg}: [{f.get('severity')}] {f.get('detail','')}")

# Look at the full result for any debug info
timings = result.get("timings_s", {})
if timings:
    print(f"\nTimings: {json.dumps(timings, indent=2)[:500]}")

# The key question: what was detected on pages 4-5 by register vs other sources?
# We need to look at the actual candidates
claude_data = result.get("claude", {})
if claude_data:
    print(f"\nClaude keys: {list(claude_data.keys())[:10]}")
    for k in claude_data:
        v = claude_data[k]
        if isinstance(v, dict):
            print(f"  {k}: {list(v.keys())[:5]}")
        elif isinstance(v, list):
            print(f"  {k}: {len(v)} items")
        else:
            print(f"  {k}: {str(v)[:80]}")
