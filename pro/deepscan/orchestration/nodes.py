from pathlib import Path

from PIL import Image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def reception_node(state: dict) -> dict:
    """Vérifie que le fichier existe et est une image lisible."""
    path = Path(state["file_path"])
    if not path.is_file():
        return {"status": "ERROR", "result": "Fichier introuvable"}
    if path.suffix.lower() not in EXTENSIONS:
        return {"status": "ERROR", "media_type": "UNSUPPORTED", "result": "Format non supporté"}
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception:
        return {"status": "ERROR", "result": "Image illisible ou corrompue"}
    return {"status": "RECEIVED", "media_type": "IMAGE", "result": "Image reçue avec succès"}
