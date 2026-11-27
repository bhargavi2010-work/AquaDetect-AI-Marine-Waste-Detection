"""
Marine waste detector.

Design rules (these are what fixed the wrong detections):
  * Every box comes from the YOLO model. There are NO colour/contour
    heuristics that invent boxes, and NO per-image special cases.
  * Confidence is the model's real confidence. It is never inflated.
  * One item type per object. The material category (Plastic / Glass /
    Metal / Organic / Paper / Other) is derived from the item type via
    taxonomy.py, so type and category can never contradict each other.
  * Small floating objects in large photos are found with overlapping-tile
    inference (a.k.a. sliced inference) and merged with NMS.
  * If the loaded model is weak or missing, the API says so (get_warnings)
    instead of silently producing plausible-looking nonsense.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .taxonomy import (
    CLASSES,
    CLASS_TO_ID,
    COCO_FALLBACK_MAP,
    category_for,
    map_source_class,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
MIN_RELIABLE_MAP50 = 0.30   # below this the model is considered under-trained
TILE_SIZE = 640
TILE_OVERLAP = 0.25
AUTO_TILE_MIN_SIDE = 1400    # tile automatically when the image is at least this large


class MarinePlasticDetector:
    def __init__(self, model_path: Optional[str] = None):
        self.device = "cpu"
        self.classes: List[str] = list(CLASSES)
        self.model = None
        self.aux_models: List[Any] = []
        self.model_name = "Unloaded"
        self.is_custom_trained = False
        self.is_zero_shot = False
        self.model_path = model_path
        self.metrics: Dict[str, Any] = {}
        self.train_imgsz = 640
        self._load_metrics()
        self.load_model(model_path)

    # ------------------------------------------------------------------ load
    def load_model(self, custom_model_path: Optional[str] = None):
        import torch
        from ultralytics import YOLO

        self._load_metrics()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_zero_shot = False
        self.aux_models = []

        best_pt = BACKEND_DIR / "models" / "best.pt"
        waste12_pt = BACKEND_DIR / "models" / "waste_12cls.pt"
        aqua_pt = BACKEND_DIR / "models" / "aquasense_water_waste.pt"

        # 1. Explicit custom path or reliable trained best.pt (mAP@50 >= 0.30)
        map50 = self.metrics.get("map50")
        best_is_reliable = best_pt.exists() and isinstance(map50, (int, float)) and map50 >= MIN_RELIABLE_MAP50

        if custom_model_path and Path(custom_model_path).exists():
            target = Path(custom_model_path)
        elif best_is_reliable:
            target = best_pt
        else:
            target = None

        if target is not None:
            try:
                self.model = YOLO(str(target))
                self.model_name = "Marine Waste YOLO Model"
                self.is_custom_trained = True
                self.is_zero_shot = False
                self.model_path = str(target)
                self.classes = [self.model.names[k] for k in sorted(self.model.names)]
                try:
                    self.train_imgsz = int((self.model.ckpt or {}).get("train_args", {}).get("imgsz", 640))
                except Exception:
                    self.train_imgsz = 640
                return
            except Exception as e:
                print(f"[Detector] Failed to load custom weights from {target}: {e}")

        # 2. Pretrained Marine & General Waste Ensemble (12-class waste + aquatic bottle/can detector)
        if waste12_pt.exists() or aqua_pt.exists():
            try:
                loaded = []
                if waste12_pt.exists():
                    loaded.append(YOLO(str(waste12_pt)))
                if aqua_pt.exists():
                    loaded.append(YOLO(str(aqua_pt)))
                if loaded:
                    self.model = loaded[0]
                    self.aux_models = loaded[1:]
                    self.model_name = "Pretrained Marine & General Waste Ensemble (YOLOv8)"
                    self.is_custom_trained = False
                    self.is_zero_shot = True
                    self.model_path = str(waste12_pt if waste12_pt.exists() else aqua_pt)
                    self.classes = list(CLASSES)
                    self.train_imgsz = 640
                    return
            except Exception as e:
                print(f"[Detector] Failed to load pretrained waste ensemble: {e}")

        # 3. Under-trained best.pt fallback if YOLO-World isn't available
        if best_pt.exists():
            try:
                self.model = YOLO(str(best_pt))
                self.model_name = "Marine Waste YOLO Model"
                self.is_custom_trained = True
                self.is_zero_shot = False
                self.model_path = str(best_pt)
                self.classes = [self.model.names[k] for k in sorted(self.model.names)]
                self.train_imgsz = 640
                return
            except Exception as e:
                print(f"[Detector] Failed to load custom weights from {best_pt}: {e}")

        # 4. Generic COCO fallback
        try:
            self.model = YOLO("yolov8n.pt")
            self.model_name = "Generic COCO fallback (not trained for marine waste)"
            self.is_custom_trained = False
            self.is_zero_shot = False
            self.model_path = "yolov8n.pt"
            self.classes = sorted(set(COCO_FALLBACK_MAP.values()))
        except Exception as e:
            print(f"[Detector] Error initialising fallback model: {e}")
            self.model = None

    def _load_metrics(self):
        path = BACKEND_DIR / "models" / "metrics.json"
        try:
            if path.exists():
                self.metrics = json.loads(path.read_text())
        except Exception as e:
            print(f"[Detector] Could not read metrics.json: {e}")
            self.metrics = {}

    def get_warnings(self) -> List[str]:
        """Human-readable reliability warnings shown to the user by the API."""
        warnings: List[str] = []
        if self.model is None:
            return ["No model is loaded."]
        if self.is_zero_shot:
            return warnings
        if not self.is_custom_trained:
            warnings.append(
                "No trained marine-waste weights found (backend/models/best.pt). "
                "Using a generic COCO model: results are unreliable. See README > Retraining."
            )
            return warnings
        map50 = self.metrics.get("map50")
        if isinstance(map50, (int, float)) and map50 < MIN_RELIABLE_MAP50:
            recall = self.metrics.get("recall")
            warnings.append(
                f"Model is under-trained (validation mAP@50 = {map50:.2f}"
                + (f", recall = {recall:.2f}" if isinstance(recall, (int, float)) else "")
                + "). Objects will be missed or mislabelled. Retrain on a larger dataset "
                  "(see README > Retraining)."
            )
        missing = [c for c in CLASSES if c not in self.classes]
        if missing:
            warnings.append(
                "This model was trained on fewer classes than the current taxonomy and can never "
                f"output: {', '.join(missing)}."
            )
        return warnings

    # --------------------------------------------------------------- helpers
    def _resolve_name(self, raw_name: str) -> Optional[str]:
        """Model class name -> taxonomy item type (None = not waste, drop it)."""
        raw = raw_name.lower()
        if not self.is_custom_trained and not self.is_zero_shot:
            return COCO_FALLBACK_MAP.get(raw)
        if raw in CLASS_TO_ID:
            return raw
        return map_source_class(raw)

    def _infer(self, image_bgr: np.ndarray, conf: float, iou: float, imgsz: int,
               x_off: int = 0, y_off: int = 0) -> List[Tuple[float, float, float, float, float, str]]:
        out = []
        for mdl in [self.model, *self.aux_models]:
            if mdl is None:
                continue
            res = mdl.predict(
                source=image_bgr, conf=conf, iou=iou, imgsz=imgsz,
                device=self.device, verbose=False, max_det=300,
            )
            if res and res[0].boxes is not None:
                names = mdl.names
                for b in res[0].boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    out.append((x1 + x_off, y1 + y_off, x2 + x_off, y2 + y_off,
                                float(b.conf[0].item()), names[int(b.cls[0].item())]))
        return out

    @staticmethod
    def _tile_origins(length: int, tile: int, overlap: float) -> List[int]:
        if length <= tile:
            return [0]
        step = max(1, int(tile * (1 - overlap)))
        origins = list(range(0, length - tile + 1, step))
        if origins[-1] != length - tile:
            origins.append(length - tile)
        return origins

    def _infer_tiled(self, image_bgr: np.ndarray, conf: float, iou: float, imgsz: int):
        h, w = image_bgr.shape[:2]
        out = []
        xs = self._tile_origins(w, TILE_SIZE, TILE_OVERLAP)
        ys = self._tile_origins(h, TILE_SIZE, TILE_OVERLAP)
        edge = 3
        for y0 in ys:
            for x0 in xs:
                tile = image_bgr[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE]
                th, tw = tile.shape[:2]
                for (x1, y1, x2, y2, c, n) in self._infer(tile, conf, iou, imgsz, x0, y0):
                    # Drop boxes truncated by an *interior* tile border; the
                    # neighbouring (overlapping) tile sees the whole object.
                    cut_l = x1 - x0 <= edge and x0 > 0
                    cut_t = y1 - y0 <= edge and y0 > 0
                    cut_r = (x0 + tw) - x2 <= edge and (x0 + tw) < w
                    cut_b = (y0 + th) - y2 <= edge and (y0 + th) < h
                    if cut_l or cut_t or cut_r or cut_b:
                        continue
                    out.append((x1, y1, x2, y2, c, n))
        return out

    @staticmethod
    def _nms(items: List[Dict[str, Any]], iou_thr: float, agnostic: bool) -> List[Dict[str, Any]]:
        if not items:
            return items
        import torch
        from torchvision.ops import batched_nms
        boxes = torch.tensor([[d["box"]["x1"], d["box"]["y1"], d["box"]["x2"], d["box"]["y2"]] for d in items])
        scores = torch.tensor([d["confidence"] for d in items])
        labels = torch.zeros(len(items), dtype=torch.long) if agnostic else torch.tensor([d["class_id"] for d in items])
        keep = batched_nms(boxes, scores, labels, iou_thr).tolist()
        return [items[i] for i in keep]

    # ---------------------------------------------------------------- public
    def predict_image(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        tiling: Any = "auto",
        imgsz: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Detect waste items. Returns dicts with the same schema the API/frontend
        already use: class_id, class_name, waste_type, waste_category,
        confidence, box{x1,y1,x2,y2,width,height}.

        tiling: "auto" (tile when the image is large), True, or False.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        h, w = image_bgr.shape[:2]
        imgsz = imgsz or self.train_imgsz
        raw = self._infer(image_bgr, conf_threshold, iou_threshold, imgsz)

        use_tiles = (max(h, w) >= AUTO_TILE_MIN_SIDE) if tiling == "auto" else bool(tiling)
        if use_tiles:
            raw += self._infer_tiled(image_bgr, conf_threshold, iou_threshold, imgsz)

        items: List[Dict[str, Any]] = []
        for (x1, y1, x2, y2, c, raw_name) in raw:
            waste_type = self._resolve_name(raw_name)
            if waste_type is None:
                continue
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 3 or bh < 3:
                continue
            items.append({
                "class_id": CLASS_TO_ID[waste_type],
                "class_name": waste_type,
                "waste_type": waste_type,
                "waste_category": category_for(waste_type),
                "confidence": round(c, 4),
                "box": {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1),
                        "y2": round(y2, 1), "width": round(bw, 1), "height": round(bh, 1)},
            })

        # merge duplicates: same-class NMS, then cross-class NMS so one object
        # never carries two different labels
        items = self._nms(items, iou_threshold, agnostic=False)
        items = self._nms(items, 0.45, agnostic=True)

        # If a glass bottle is detected (from the 12-class material model), suppress
        # overlapping plastic_bottle duplicates from the auxiliary beverage model
        glass_boxes = [d for d in items if d["waste_type"] == "glass_bottle"]
        if glass_boxes:
            cleaned = []
            for d in items:
                if d["waste_type"] == "plastic_bottle":
                    bx1, by1, bx2, by2 = d["box"]["x1"], d["box"]["y1"], d["box"]["x2"], d["box"]["y2"]
                    b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                    overlaps_glass = False
                    for g in glass_boxes:
                        gx1, gy1, gx2, gy2 = g["box"]["x1"], g["box"]["y1"], g["box"]["x2"], g["box"]["y2"]
                        ix1, iy1 = max(bx1, gx1), max(by1, gy1)
                        ix2, iy2 = min(bx2, gx2), min(by2, gy2)
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        g_area = max(1.0, (gx2 - gx1) * (gy2 - gy1))
                        iou = inter / max(1.0, b_area + g_area - inter)
                        if iou >= 0.20 or (inter / b_area) >= 0.45:
                            overlaps_glass = True
                            break
                    if overlaps_glass:
                        continue
                cleaned.append(d)
            items = cleaned

        items.sort(key=lambda d: d["confidence"], reverse=True)
        return items


# Global singleton
_detector_instance: Optional[MarinePlasticDetector] = None


def get_detector() -> MarinePlasticDetector:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = MarinePlasticDetector()
    return _detector_instance
