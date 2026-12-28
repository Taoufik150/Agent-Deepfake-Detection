import json

from deepscan.tools.frequency import analyze_frequency


result = analyze_frequency("data/raw/test.jpg")

print("\n========== FREQUENCY ANALYSIS ==========")

print(
    json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )
)

print("\n========================================")
