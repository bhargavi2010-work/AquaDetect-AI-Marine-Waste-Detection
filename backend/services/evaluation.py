import os
import json
from pathlib import Path
from typing import Dict, Any, Optional

def get_evaluation_metrics() -> Dict[str, Any]:
    """
    Reads genuine evaluation results if a trained model run exists.
    If no trained model weights or validation metrics exist, it returns
    a transparent status with setup instructions without inventing fake numbers.
    """
    backend_dir = Path(__file__).resolve().parent.parent
    runs_dir = backend_dir / "runs" / "detect"
    best_model_path = backend_dir / "models" / "best.pt"
    metrics_cache = backend_dir / "models" / "metrics.json"

    # 1. Check if cached metrics file exists
    if metrics_cache.exists():
        try:
            with open(metrics_cache, "r") as f:
                cached = json.load(f)
                return cached
        except Exception as e:
            print(f"[Evaluation] Error reading {metrics_cache}: {e}")

    # 2. Check if runs/detect contains valid validation results
    if runs_dir.exists():
        val_dirs = sorted([d for d in runs_dir.glob("val*") if d.is_dir()], key=os.path.getmtime, reverse=True)
        if val_dirs:
            latest_val = val_dirs[0]
            # Look for results.csv or summary
            results_csv = latest_val / "results.csv"
            confusion_matrix = latest_val / "confusion_matrix.png"

            # Parse results.csv if present
            if results_csv.exists():
                try:
                    import pandas as pd
                    df = pd.read_csv(results_csv)
                    last_row = df.iloc[-1]
                    # Map standard YOLO column names
                    map50 = float(last_row.get("metrics/mAP50(B)", 0.0))
                    map50_95 = float(last_row.get("metrics/mAP50-95(B)", 0.0))
                    precision = float(last_row.get("metrics/precision(B)", 0.0))
                    recall = float(last_row.get("metrics/recall(B)", 0.0))

                    return {
                        "is_model_trained": True,
                        "weights_path": str(best_model_path if best_model_path.exists() else latest_val / "weights" / "best.pt"),
                        "metrics_available": True,
                        "map50": round(map50, 4),
                        "map50_95": round(map50_95, 4),
                        "precision": round(precision, 4),
                        "recall": round(recall, 4),
                        "confusion_matrix_url": f"/api/evaluation/artifacts/confusion_matrix.png" if confusion_matrix.exists() else None,
                        "setup_instructions": None,
                        "error_analysis_notes": {
                            "water_reflections": "Sun glint and specular reflections on waves can trigger false positives on reflective plastics.",
                            "small_distant_objects": "Bottle caps and micro-debris under 15px bounding box width suffer from degraded recall.",
                            "occlusion_and_submersion": "Partially submerged plastic items distort bounding boxes and reduce classification confidence."
                        }
                    }
                except Exception as e:
                    print(f"[Evaluation] Error parsing results.csv: {e}")

    # 3. Model not trained / metrics not generated yet
    return {
        "is_model_trained": best_model_path.exists(),
        "weights_path": str(best_model_path) if best_model_path.exists() else None,
        "metrics_available": False,
        "map50": None,
        "map50_95": None,
        "precision": None,
        "recall": None,
        "per_class_metrics": {},
        "confusion_matrix_url": None,
        "loss_curve_url": None,
        "setup_instructions": (
            "Custom marine plastic weights (models/best.pt) or validation logs were not found. "
            "To train your model: \n"
            "1. Annotate marine waste images using Roboflow or LabelImg.\n"
            "2. Place dataset into 'backend/dataset/' (images/train, labels/train, etc.).\n"
            "3. Run 'python backend/training/train.py --epochs 50 --batch 16'.\n"
            "4. Validate with 'python backend/training/validate.py'.\n"
            "The dashboard will automatically display real mAP, precision, and recall metrics once completed."
        ),
        "error_analysis_notes": {
            "water_reflections": "Water wave peaks and sea foam can resemble white plastic bags if training data lacks negative water samples.",
            "small_distant_objects": "Drone and shoreline captures with tiny plastic fragments require multi-scale feature pyramids (YOLOv8 P2/P3 heads).",
            "occlusion": "Algae growth, partial submersion, and debris clumping reduce visual saliency."
        }
    }
