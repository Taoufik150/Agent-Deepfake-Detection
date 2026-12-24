from deepscan.tools.metadata import analyze_metadata
import json

result = analyze_metadata("data/raw/test.jpg")

print(json.dumps(result, indent=4, ensure_ascii=False))
