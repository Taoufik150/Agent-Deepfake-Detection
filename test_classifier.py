import json

from deepscan.tools.classifier import analyze_classifier

result = analyze_classifier("data/raw/test.jpg")

print(json.dumps(result, indent=4, ensure_ascii=False))
