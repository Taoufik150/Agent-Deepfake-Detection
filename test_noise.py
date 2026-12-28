import json

from deepscan.tools.noise import analyze_noise

result = analyze_noise("data/raw/test.jpg")

print(json.dumps(result, indent=4, ensure_ascii=False))
