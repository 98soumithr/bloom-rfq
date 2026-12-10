import urllib.request, json

resp = urllib.request.urlopen("http://127.0.0.1:8000/redactor/v2/jobs/6e49da4abb73", timeout=30)
result = json.loads(resp.read())
print("Status:", result.get("status"))
print("Boxes:", result.get("boxes"))
print("Box rects:", result.get("box_rects"))
print("Entities:", result.get("entities"))

# Check for entity details
entities = result.get("entities", {})
if isinstance(entities, dict):
    for k, v in entities.items():
        print(f"Entity type '{k}': {v}")
elif isinstance(entities, list):
    for e in entities[:20]:
        print(f"Entity: {e}")

# Check scorecard for what was detected
scorecard = result.get("scorecard", {})
if scorecard:
    print("\nScorecard:")
    for k, v in scorecard.items():
        print(f"  {k}: {v}")

# Check if there's a way to get detailed results
print("\nFlags:", result.get("flags", [])[:10])
print("Errors:", result.get("errors", []))
