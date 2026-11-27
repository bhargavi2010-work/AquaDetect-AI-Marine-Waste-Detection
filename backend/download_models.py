"""
Download the pretrained YOLOv8 waste detection ensemble weights into backend/models/.

Run from the project root:
    python backend/download_models.py
"""
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

PRETRAINED_MODELS = {
    "waste_12cls.pt": (
        "https://huggingface.co/kendrickfff/waste-classification-yolov8-ken/"
        "resolve/main/yolov8n-waste-12cls-best.pt"
    ),
    "aquasense_water_waste.pt": (
        "https://huggingface.co/ninditya/aquasense-waste-detection-model/"
        "resolve/main/best.pt"
    ),
}


def main():
    for filename, url in PRETRAINED_MODELS.items():
        dest = MODELS_DIR / filename
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"[Skip] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
            continue
        print(f"[Download] Fetching {filename} ...")
        urllib.request.urlretrieve(url, str(dest))
        print(f"[Done] Saved {dest} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
