import argparse
import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

BACKEND_DIR = Path(__file__).resolve().parent.parent

ERROR_NOTES = {
    "water_reflections": "Sun glint and specular reflections on waves can trigger false positives on reflective plastics.",
    "small_distant_objects": "Bottle caps and micro-debris under 15px bounding box width suffer from degraded recall.",
    "occlusion_and_submersion": "Partially submerged plastic items distort bounding boxes and reduce classification confidence.",
}


def validate_marine_model(
    weights: str = str(BACKEND_DIR / "models" / "best.pt"),
    data_yaml: str = str(BACKEND_DIR / "dataset" / "data.yaml"),
    imgsz: int = 640,
    device: str = "cpu",
    split: str = "val",
):
    """
    Validate the model and cache REAL metrics (overall + per class) to
    models/metrics.json. The detector reads this file to warn users when the
    model is under-trained, and the dashboard reads it for display.
    Use --split test for the final, honest number (never train on test).
    """
    weights_path = Path(weights).resolve()
    yaml_path = Path(data_yaml).resolve()
    for p, label in ((weights_path, "Weights"), (yaml_path, "Dataset config")):
        if not p.exists():
            sys.exit(f"[Error] {label} not found: {p}")

    print("=" * 60)
    print("MARINE WASTE DETECTION — VALIDATION")
    print(f"Model: {weights_path}\nData:  {yaml_path}\nSplit: {split}   imgsz: {imgsz}   device: {device}")
    print("=" * 60)

    model = YOLO(str(weights_path))
    metrics = model.val(data=str(yaml_path), imgsz=imgsz, device=device, plots=True, split=split)

    box = metrics.box
    per_class = {}
    for i, cid in enumerate(box.ap_class_index):
        per_class[metrics.names[int(cid)]] = {
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
            "ap50": round(float(box.ap50[i]), 4),
            "ap50_95": round(float(box.all_ap[i].mean()), 4),
        }

    print("\n--- VALIDATION RESULTS ---")
    print(f"Precision {box.mp:.3f} | Recall {box.mr:.3f} | mAP@50 {box.map50:.3f} | mAP@50-95 {box.map:.3f}")
    print(f"{'class':26s}{'P':>8s}{'R':>8s}{'AP50':>8s}")
    for name, m in per_class.items():
        print(f"{name:26s}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['ap50']:>8.3f}")
    never = [n for n in metrics.names.values() if n not in per_class]
    if never:
        print(f"[warn] no validation instances for: {', '.join(never)}")

    # keep the confusion matrix next to the weights
    save_dir = Path(getattr(metrics, "save_dir", ""))
    cm = save_dir / "confusion_matrix_normalized.png"
    if cm.exists():
        shutil.copy(cm, BACKEND_DIR / "models" / "confusion_matrix.png")

    cache = {
        "is_model_trained": True,
        "weights_path": str(weights_path),
        "metrics_available": True,
        "evaluated_on": split,
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class_metrics": per_class,
        "confusion_matrix_url": None,
        "loss_curve_url": None,
        "setup_instructions": None,
        "error_analysis_notes": ERROR_NOTES,
    }
    out = BACKEND_DIR / "models" / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cache, indent=2))
    print(f"[Success] metrics cached to {out}")
    return cache


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate Marine Waste YOLO model")
    ap.add_argument("--weights", default=str(BACKEND_DIR / "models" / "best.pt"))
    ap.add_argument("--data", default=str(BACKEND_DIR / "dataset" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    validate_marine_model(a.weights, a.data, a.imgsz, a.device, a.split)
