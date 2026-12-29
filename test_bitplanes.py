import json

from deepscan.tools.bitplanes import analyze_bitplanes

result = analyze_bitplanes("data/raw/test.jpg")

# Le détail des 8 plans est long : on affiche la synthèse
result.pop("planes", None)
print(json.dumps(result, indent=4, ensure_ascii=False))
