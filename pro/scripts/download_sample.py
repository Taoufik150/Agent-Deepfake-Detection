import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DATASET = "divg07/casia-20-image-tampering-detection-dataset"
PAGE_SIZE = 200
SAMPLES_PER_CLASS = 20

ROOT = Path(__file__).resolve().parent.parent
AUTHENTIC_DIR = ROOT / "data/raw/authentic"
MANIPULATED_DIR = ROOT / "data/raw/manipulated"
MANIFEST = ROOT / "data/raw/manifest.csv"

AUTHENTIC_DIR.mkdir(parents=True, exist_ok=True)
MANIPULATED_DIR.mkdir(parents=True, exist_ok=True)


def kaggle_command(*args):
    """Exécute Kaggle avec le Python de l'environnement virtuel actif."""
    return subprocess.run(
        [sys.executable, "-m", "kaggle", *args],
        capture_output=True,
        text=True
    )


def get_file_list(page_token=None):
    """Récupère une page de fichiers au format JSON."""
    args = [
        "datasets", "files", DATASET,
        "--format", "json",
        "--page-size", str(PAGE_SIZE)
    ]

    if page_token:
        args += ["--page-token", page_token]

    result = kaggle_command(*args)
    output = (result.stdout or "") + "\n" + (result.stderr or "")

    if result.returncode != 0:
        raise RuntimeError("Erreur lors de la récupération de la liste Kaggle :\n" + output)

    # Récupération du jeton de la page suivante
    match = re.search(r"Next Page Token\s*=\s*(\S+)", output)
    next_token = match.group(1) if match else None

    # Extraction du tableau JSON
    json_start = output.find("[")
    if json_start == -1:
        raise RuntimeError("Aucun tableau JSON trouvé dans la réponse Kaggle.")

    files, _ = json.JSONDecoder().raw_decode(output[json_start:])
    return files, next_token


def collect_samples():
    """Parcourt les pages et collecte les images Au et Tp."""
    authentic = []
    manipulated = []
    token = None
    page_number = 0
    seen_tokens = set()

    while (
        len(authentic) < SAMPLES_PER_CLASS
        or len(manipulated) < SAMPLES_PER_CLASS
    ):
        page_number += 1
        print(f"\nLecture de la page {page_number}...")

        files, next_token = get_file_list(token)

        for item in files:
            name = item.get("name", "")

            if name.startswith("CASIA2/Au/") and len(authentic) < SAMPLES_PER_CLASS:
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    authentic.append(item)

            elif name.startswith("CASIA2/Tp/") and len(manipulated) < SAMPLES_PER_CLASS:
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    manipulated.append(item)

        print(f"Images authentiques trouvées : {len(authentic)}/{SAMPLES_PER_CLASS}")
        print(f"Images manipulées trouvées : {len(manipulated)}/{SAMPLES_PER_CLASS}")

        if len(authentic) >= SAMPLES_PER_CLASS and len(manipulated) >= SAMPLES_PER_CLASS:
            break

        if not next_token:
            break

        if next_token in seen_tokens:
            raise RuntimeError("Le jeton de pagination est répétitif. Arrêt pour éviter une boucle.")

        seen_tokens.add(next_token)
        token = next_token

    if len(authentic) < SAMPLES_PER_CLASS or len(manipulated) < SAMPLES_PER_CLASS:
        raise RuntimeError(
            "Échantillon incomplet : "
            f"{len(authentic)} images Au et {len(manipulated)} images Tp trouvées. "
            "Vérifie que le dataset contient bien les deux catégories."
        )

    return authentic, manipulated


def download_one(item, destination):
    """Télécharge un fichier précis et le place dans le dossier cible."""
    relative_name = item["name"]
    filename = Path(relative_name).name
    final_path = destination / filename

    if final_path.exists() and final_path.stat().st_size > 0:
        print(f"Déjà présent : {filename}")
        return final_path

    with tempfile.TemporaryDirectory(prefix="deepscan_kaggle_") as temp:
        temp_dir = Path(temp)

        print(f"Téléchargement : {relative_name}")

        result = kaggle_command(
            "datasets", "download", DATASET,
            "--file", relative_name,
            "--path", str(temp_dir),
            "--quiet"
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Échec du téléchargement de {relative_name} :\n"
                f"{result.stdout}\n{result.stderr}"
            )

        downloaded_files = [p for p in temp_dir.rglob("*") if p.is_file()]

        if not downloaded_files:
            raise RuntimeError(f"Aucun fichier téléchargé pour {relative_name}")

        extracted = False

        for downloaded in downloaded_files:
            if zipfile.is_zipfile(downloaded):
                with zipfile.ZipFile(downloaded) as archive:
                    members = [
                        member for member in archive.namelist()
                        if not member.endswith("/")
                        and (
                            member.replace("\\", "/") == relative_name
                            or Path(member).name == filename
                        )
                    ]

                    if not members:
                        raise RuntimeError(
                            f"Le fichier {filename} est introuvable dans l'archive téléchargée."
                        )

                    with archive.open(members[0]) as source:
                        with final_path.open("wb") as target:
                            shutil.copyfileobj(source, target)

                    extracted = True
                    break

        if not extracted:
            # Certains téléchargements peuvent fournir directement le fichier.
            candidates = [
                p for p in downloaded_files
                if p.name == filename
            ]

            if not candidates:
                candidates = [
                    p for p in downloaded_files
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                ]

            if not candidates:
                raise RuntimeError(f"Impossible d'identifier l'image téléchargée : {filename}")

            shutil.copy2(candidates[0], final_path)

    return final_path


def main():
    print("=" * 60)
    print("DEEPSCAN - TÉLÉCHARGEMENT D'UN ÉCHANTILLON CASIA 2.0")
    print("=" * 60)

    authentic, manipulated = collect_samples()

    print("\nDébut du téléchargement des images authentiques...")
    downloaded_rows = []

    for index, item in enumerate(authentic, start=1):
        path = download_one(item, AUTHENTIC_DIR)
        print(f"[Au {index}/{SAMPLES_PER_CLASS}] {path.name}")
        downloaded_rows.append([str(path.relative_to(ROOT)), "authentic", item["name"]])

    print("\nDébut du téléchargement des images manipulées...")
    for index, item in enumerate(manipulated, start=1):
        path = download_one(item, MANIPULATED_DIR)
        print(f"[Tp {index}/{SAMPLES_PER_CLASS}] {path.name}")
        downloaded_rows.append([str(path.relative_to(ROOT)), "manipulated", item["name"]])

    with MANIFEST.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["local_path", "label", "original_dataset_path"])
        writer.writerows(downloaded_rows)

    print("\n" + "=" * 60)
    print("TÉLÉCHARGEMENT TERMINÉ")
    print(f"Images authentiques : {len(authentic)}")
    print(f"Images manipulées   : {len(manipulated)}")
    print(f"Manifest             : {MANIFEST}")
    print("=" * 60)


if __name__ == "__main__":
    main()
