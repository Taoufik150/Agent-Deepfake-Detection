from pathlib import Path
from PIL import Image, ExifTags


def analyze_metadata(file_path: str) -> dict:
    """
    Extract technical metadata from an image.
    """

    path = Path(file_path)

    if not path.exists():
        return {
            "status": "ERROR",
            "error": "Image not found"
        }

    try:
        with Image.open(path) as image:

            exif_data = image.getexif()

            exif = {}

            for tag_id, value in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))

                # Convert values to strings for safe serialization
                exif[tag_name] = str(value)

            result = {
                "status": "SUCCESS",
                "filename": path.name,
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "file_size_bytes": path.stat().st_size,
                "exif_present": bool(exif),
                "exif": exif
            }

            return result

    except Exception as error:
        return {
            "status": "ERROR",
            "error": str(error)
        }
