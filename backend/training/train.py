import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR.parent))
from backend.training.validate import validate_marine_model  # noqa: E402


def dataset_report(yaml_path: Path):
    """Count images / instances per class in the train split."""
    cfg = yaml.safe_load(yaml_path.read_text())
    root = yaml_path.parent
    names = cfg["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    img_dir = root / cfg["train"]
    lab_dir = root / str(cfg["train"]).replace("images", "labels")
    n_img = len([p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]) if img_dir.exists() else 0
    inst = Counter()
    empty = 0
    for lab in lab_dir.glob("*.txt") if lab_dir.exists() else []:
        lines = [l for l in lab.read_text().splitlines() if l.strip()]
        empty += not lines
        for l in lines:
            inst[names[int(l.split()[0])]] += 1
    return names, n_img, inst, empty


def train_marine_model(
    data_yaml: str = str(BACKEND_DIR / "dataset" / "data.yaml"),
    base_model: str = "yolov8s.pt",
    epochs: int = 100,
    batch_size: int = 8,
    imgsz: int = 960,
    device: str = "cpu",
    patience: int = 30,
    min_images: int = 300,
    force: bool = False,
):
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.exists():
        sys.exit(f"[Error] Dataset configuration not found: {yaml_path}")

    names, n_img, inst, n_empty = dataset_report(yaml_path)
    print("=" * 64)
    print("MARINE WASTE DETECTION — TRAINING")
    print(f"Train images: {n_img} (background/empty: {n_empty})")
    for n in names:
        print(f"  {n:26s}{inst[n]:>7d}")
    print("=" * 64)

    # Guard: the original model was trained on 13 images and was unusable.
    if n_img < min_images and not force:
        sys.exit(
            f"\n[Stop] Only {n_img} training images (minimum {min_images}). A model trained on so few images "
            "memorises them and fails on new photos.\nAdd data with backend/training/prepare_dataset.py "
            "(see README > Retraining), or pass --force to train anyway."
        )
    rare = [n for n in names if inst[n] < 50]
    if rare:
        print(f"[warn] under 50 training instances: {', '.join(rare)} -> these classes will be weak.")

    models_dir = BACKEND_DIR / "models"
    runs_dir = BACKEND_DIR / "runs" / "detect"
    model = YOLO(base_model)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,              # high-res: floating litter is small
        device=device,
        patience=patience,        # stop when val mAP stops improving
        project=str(runs_dir),
        name="marine_waste_run",
        exist_ok=True,
        pretrained=True,
        cos_lr=True,
        close_mosaic=15,
        plots=True,
        # augmentation tuned for water scenes (glare, colour casts, drone/low angles)
        hsv_h=0.02, hsv_s=0.7, hsv_v=0.45,
        degrees=10, translate=0.1, scale=0.6, shear=2.0,
        fliplr=0.5, flipud=0.1,
        mosaic=1.0, mixup=0.1,
    )

    save_dir = Path(getattr(results, "save_dir", runs_dir / "marine_waste_run"))
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        sys.exit(f"[Notice] Training finished but best.pt not found in {save_dir}")

    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / "best.pt"
    if dest.exists():
        shutil.copy(dest, models_dir / "best_previous.pt")
    shutil.copy(best, dest)
    print(f"\n[Success] best weights -> {dest}")

    # honest numbers on the held-out split (test if present, else val)
    test_dir = yaml_path.parent / "images" / "test"
    split = "test" if test_dir.exists() and any(test_dir.iterdir()) else "val"
    validate_marine_model(str(dest), str(yaml_path), imgsz=imgsz, device=device, split=split)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the marine waste YOLO model")
    ap.add_argument("--data", default=str(BACKEND_DIR / "dataset" / "data.yaml"))
    ap.add_argument("--base", default="yolov8s.pt", help="yolov8n.pt (fast) | yolov8s.pt | yolov8m.pt (best, needs GPU)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8, help="lower if you run out of memory")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu", help="'cpu' or '0' for the first GPU")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--min-images", type=int, default=300)
    ap.add_argument("--force", action="store_true", help="train even with too few images")
    a = ap.parse_args()
    train_marine_model(a.data, a.base, a.epochs, a.batch, a.imgsz, a.device, a.patience, a.min_images, a.force)
