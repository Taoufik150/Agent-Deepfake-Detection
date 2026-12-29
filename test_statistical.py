import json

from deepscan.tools.statistical import analyze_statistics

result = analyze_statistics("data/raw/test.jpg")

print(json.dumps(result, indent=4, ensure_ascii=False))
