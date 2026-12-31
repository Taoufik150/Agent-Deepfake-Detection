"""Stabilité du classifieur après recompression et redimensionnement.
Usage : python -m deepscan.evaluation.robustness image1.jpg image2.jpg"""
import sys
import tempfile
from pathlib import Path

from PIL import Image

from deepscan.tools.classifier import analyze_classifier


def variants(image):
    yield "original", image, 95
    yield "jpeg75", image, 75
    yield "jpeg50", image, 50
    yield "reduit50", image.resize((image.width // 2, image.height // 2)), 95


def main(paths):
    with tempfile.TemporaryDirectory() as tmp:
        for source in paths:
            with Image.open(source) as img:
                image = img.convert("RGB")
            for name, variant, quality in variants(image):
                target = Path(tmp) / f"{name}.jpg"
                variant.save(target, quality=quality)
                result = analyze_classifier(str(target), save_evidence=False)
                if result["status"] != "SUCCESS":
                    sys.exit(result.get("reason") or result.get("error"))
                print(f"{Path(source).name:40} {name:10} {result['fake_probability']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
