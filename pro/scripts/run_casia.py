import csv
import json
import traceback
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepscan.agents.metadata_agent import metadata_agent
from deepscan.agents.noise_agent import noise_agent
from deepscan.agents.ela_agent import ela_agent
from deepscan.agents.frequency_agent import frequency_agent


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/raw/manifest.csv"
OUTPUT_DIR = ROOT / "reports/results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AGENTS = {
    "metadata": metadata_agent,
    "noise": noise_agent,
    "ela": ela_agent,
    "frequency": frequency_agent,
}


def flatten(data, prefix=""):
    """Transforme les résultats imbriqués en mesures exploitables."""
    items = {}

    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else key
            items.update(flatten(value, name))

    elif isinstance(data, list):
        items[prefix] = json.dumps(data, ensure_ascii=False)

    else:
        items[prefix] = data

    return items


def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest introuvable : {MANIFEST}")

    with MANIFEST.open("r", encoding="utf-8") as file:
        images = list(csv.DictReader(file))

    if not images:
        raise ValueError("Le manifest ne contient aucune image.")

    print("=" * 65)
    print("DEEPSCAN - TEST DES 4 AGENTS SUR CASIA 2.0")
    print("=" * 65)
    print(f"Images à analyser : {len(images)}")
    print(f"Agents : {', '.join(AGENTS.keys())}")

    all_results = []
    metric_rows = []

    for index, image in enumerate(images, start=1):
        image_path = ROOT / image["local_path"]
        label = image["label"]

        print(f"\n[{index}/{len(images)}] {image_path.name} ({label})")

        image_result = {
            "image": image_path.name,
            "local_path": image["local_path"],
            "label": label,
            "original_dataset_path": image["original_dataset_path"],
            "agents": {},
        }

        if not image_path.exists():
            print("  ERREUR : fichier introuvable")
            image_result["error"] = "Fichier introuvable"
            all_results.append(image_result)
            continue

        state = {"file_path": str(image_path)}

        for agent_name, agent_function in AGENTS.items():
            try:
                result = agent_function(state)

                image_result["agents"][agent_name] = {
                    "status": "success",
                    "result": result,
                }

                print(f"  OK - {agent_name}")

                for metric, value in flatten(result).items():
                    metric_rows.append({
                        "image": image_path.name,
                        "label": label,
                        "agent": agent_name,
                        "metric": metric,
                        "value": json.dumps(value, ensure_ascii=False, default=str),
                    })

            except Exception as error:
                image_result["agents"][agent_name] = {
                    "status": "error",
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }

                print(f"  ERREUR - {agent_name} : {error}")

        all_results.append(image_result)

    # Résultats détaillés
    json_path = OUTPUT_DIR / "casia2_results.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4, ensure_ascii=False, default=str)

    # Tableau récapitulatif des métriques
    csv_path = OUTPUT_DIR / "casia2_metrics.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "label", "agent", "metric", "value"]
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    # Bilan
    print("\n" + "=" * 65)
    print("BILAN DU TEST")
    print("=" * 65)

    for agent_name in AGENTS:
        success = sum(
            1 for result in all_results
            if result.get("agents", {}).get(agent_name, {}).get("status") == "success"
        )
        errors = len(images) - success

        print(f"{agent_name.upper():12} : {success} réussites | {errors} erreurs")

    print(f"\nImages traitées : {len(all_results)}")
    print(f"Résultats JSON : {json_path}")
    print(f"Métriques CSV  : {csv_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
