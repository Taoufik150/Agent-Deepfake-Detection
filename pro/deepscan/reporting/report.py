"""Rapport HTML autonome (preuves incluses). Imprimable en PDF depuis le navigateur."""
import base64
import hashlib
import json
from datetime import datetime
from html import escape
from pathlib import Path

NAMES = ["metadata", "noise", "ela", "frequency", "statistical", "bitplanes", "classifier"]


def build_report(state: dict, out_dir: str = "reports/analyses") -> str:
    path = Path(state["file_path"])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    fusion, human = state["fusion_result"], state.get("human_result")
    final = human["verdict"] if human else fusion["verdict"]
    parts = [
        "<!doctype html><meta charset='utf-8'><title>Rapport DeepScan</title>",
        "<style>body{font-family:sans-serif;max-width:800px;margin:auto;padding:16px}"
        "img{max-width:100%}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}</style>",
        f"<h1>DeepScan : {escape(final)}</h1><p>{escape(path.name)}<br>SHA-256 : {sha}<br>"
        f"{datetime.now():%Y-%m-%d %H:%M}</p>",
        f"<p>Décision {'humaine' if human else 'automatique'}. Ce résultat n'est pas une preuve.</p>",
    ]
    for title, data in [("Fusion", fusion), ("Superviseur", state.get("supervisor_result")), ("Expert", human)]:
        if data:
            parts.append(f"<h2>{title}</h2><pre>{escape(json.dumps(data, ensure_ascii=False, indent=2))}</pre>")
    for name in NAMES:
        result = state.get(f"{name}_result") or {}
        parts.append(f"<h2>{name}</h2><pre>{escape(json.dumps(result, ensure_ascii=False, indent=2))}</pre>")
        evidence = result.get("evidence_path")
        if evidence and Path(evidence).exists():
            data = base64.b64encode(Path(evidence).read_bytes()).decode()
            parts.append(f"<img alt='preuve {name}' src='data:image/png;base64,{data}'>")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = out / f"{path.stem}_{sha[:8]}.html"
    report.write_text("\n".join(parts), encoding="utf-8")
    return str(report)


def reporter_agent(state: dict) -> dict:
    return {"report_path": build_report(state), "status": "DONE"}
