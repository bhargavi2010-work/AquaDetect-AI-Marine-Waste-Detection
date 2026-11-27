import argparse
import sys
from pathlib import Path
from ultralytics import YOLO

def run_prediction(
    source: str,
    weights: str = "backend/models/best.pt",
    conf: float = 0.25,
    save: bool = True,
    device: str = "cpu"
):
    """
    Runs YOLO inference on an image or directory and outputs visual results.
    """
    weights_path = Path(weights).resolve()
    if not weights_path.exists():
        print(f"[Warning] Custom weights not found at {weights_path}, falling back to yolov8n.pt")
        weights = "yolov8n.pt"

    model = YOLO(weights)
    print(f"Running inference on: {source} with confidence {conf}")
    results = model.predict(source=source, conf=conf, save=save, device=device)
    print(f"Predictions completed. Check 'runs/detect/predict' for visual outputs.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO prediction on image or video")
    parser.add_argument("--source", type=str, required=True, help="Path to input image, video, or folder")
    parser.add_argument("--weights", type=str, default="backend/models/best.pt", help="Path to weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu' or '0')")
    args = parser.parse_args()

    run_prediction(source=args.source, weights=args.weights, conf=args.conf, device=args.device)
