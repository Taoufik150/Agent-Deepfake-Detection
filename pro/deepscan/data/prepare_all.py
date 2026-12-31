"""Prépare les trois médias d'un coup : python -m deepscan.data.prepare_all --out data/processed"""
import subprocess
import sys

if __name__ == "__main__":
    for module in ("prepare_images", "prepare_audio", "prepare_video"):
        print(f"\n===== {module} =====")
        subprocess.run([sys.executable, "-m", f"deepscan.data.{module}", *sys.argv[1:]], check=True)
