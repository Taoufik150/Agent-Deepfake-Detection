import json

from deepscan.tools.ela import analyze_ela


result = analyze_ela("data/raw/test.jpg")

print("\n========== ELA ANALYSIS ==========")

print(
    json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )
)

print("\n=================================")
