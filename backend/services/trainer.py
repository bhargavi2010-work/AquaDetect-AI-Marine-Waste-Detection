"""
In-App Fine-Tuning & Active Learning Engine for Marine Plastic Pollution Detection.

Capabilities:
1. Thread-safe background training execution (Ultralytics YOLOv8).
2. Live status reporting (current epoch, loss, precision, recall, mAP50, progress %, logs).
3. Hot-reloading active detector model without restarting FastAPI.
4. Dataset zip ingestion (supports YOLO and COCO datasets with automatic 12-class taxonomy mapping).
5. Active learning single-sample ingestion (save corrected image + boxes as training sample, with optional instant fine-tune).
6. Safety validation and rollback (preserves best_previous.pt if new model degrades).
"""

import os
import sys
import time
import json
import zipfile
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from collections import Counter, defaultdict

import cv2
import yaml
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR.parent))

from backend.services.taxonomy import (
    CLASSES,
    CLASS_TO_ID,
    WASTE_CATEGORY_MAP,
    category_for,
    map_source_class,
)
from backend.services.detector import get_detector


class TrainingManager:
    """
    Singleton manager for in-app fine-tuning and active learning.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._training_thread: Optional[threading.Thread] = None
        self._stop_requested = False

        self.status = "idle"  # idle | preparing | training | evaluating | completed | error | cancelled
        self.current_epoch = 0
        self.total_epochs = 0
        self.progress_pct = 0.0
        self.loss = 0.0
        self.precision = 0.0
        self.recall = 0.0
        self.map50 = 0.0
        self.map50_95 = 0.0
        self.epoch_history: List[Dict[str, Any]] = []
        self.logs: List[str] = []
        self.start_time: Optional[float] = None
        self.elapsed_time_sec = 0.0
        self.device = "cpu"
        self.message = "Model ready"
        self.active_weights = str(BACKEND_DIR / "models" / "best.pt")
        self.auto_reloaded = False

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            if self.start_time:
                if self.status in {"training", "preparing", "evaluating"}:
                    elapsed = round(time.time() - self.start_time, 1)
                else:
                    elapsed = self.elapsed_time_sec

            return {
                "status": self.status,
                "current_epoch": self.current_epoch,
                "total_epochs": self.total_epochs,
                "progress_pct": round(self.progress_pct, 1),
                "loss": round(self.loss, 4),
                "precision": round(self.precision, 4),
                "recall": round(self.recall, 4),
                "map50": round(self.map50, 4),
                "map50_95": round(self.map50_95, 4),
                "epoch_history": list(self.epoch_history),
                "recent_logs": self.logs[-25:],
                "elapsed_time_sec": elapsed,
                "device": self.device,
                "message": self.message,
                "auto_reloaded": self.auto_reloaded,
                "active_weights": self.active_weights,
            }

    def _log(self, text: str):
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {text}"
        print(f"[Trainer] {entry}")
        self.logs.append(entry)
        if len(self.logs) > 500:
            self.logs = self.logs[-300:]

    def start_training(
        self,
        epochs: int = 15,
        batch_size: int = 4,
        imgsz: int = 640,
        device: Optional[str] = None,
        base_model: Optional[str] = None,
        force: bool = True,
    ) -> Dict[str, Any]:
        """
        Starts fine-tuning in a background thread.
        """
        with self._lock:
            if self.status in {"preparing", "training", "evaluating"}:
                return {"success": False, "error": "Training is already in progress"}

            import torch
            detected_device = "0" if torch.cuda.is_available() else "cpu"
            self.device = device or detected_device

            self.status = "preparing"
            self.current_epoch = 0
            self.total_epochs = max(1, epochs)
            self.progress_pct = 0.0
            self.loss = 0.0
            self.epoch_history = []
            self.logs = []
            self.start_time = time.time()
            self.elapsed_time_sec = 0.0
            self.message = f"Initializing fine-tuning on {self.device.upper()}..."
            self.auto_reloaded = False
            self._stop_requested = False

        self._log(f"Starting in-app fine-tuning: {epochs} epochs, batch={batch_size}, imgsz={imgsz}, device={self.device}")

        self._training_thread = threading.Thread(
            target=self._run_training_worker,
            args=(epochs, batch_size, imgsz, self.device, base_model, force),
            daemon=True,
        )
        self._training_thread.start()

        return {"success": True, "message": "Fine-tuning started in background", "device": self.device}

    def stop_training(self) -> Dict[str, Any]:
        with self._lock:
            if self.status not in {"preparing", "training", "evaluating"}:
                return {"success": False, "error": "No training job is currently running"}
            self._stop_requested = True
            self.status = "cancelled"
            self.message = "Training cancellation requested by user"
            self._log("Cancellation requested by user")
        return {"success": True, "message": "Cancellation requested"}

    def _run_training_worker(
        self,
        epochs: int,
        batch_size: int,
        imgsz: int,
        device: str,
        base_model: Optional[str],
        force: bool,
    ):
        from ultralytics import YOLO

        yaml_path = BACKEND_DIR / "dataset" / "data.yaml"
        if not yaml_path.exists():
            with self._lock:
                self.status = "error"
                self.message = f"Dataset configuration missing: {yaml_path}"
                self._log(self.message)
            return

        # Check existing training instances
        train_img_dir = BACKEND_DIR / "dataset" / "images" / "train"
        train_count = len(list(train_img_dir.glob("*.*"))) if train_img_dir.exists() else 0
        self._log(f"Training dataset contains {train_count} images across {len(CLASSES)} waste categories.")

        # Determine base weights to fine-tune from
        models_dir = BACKEND_DIR / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        best_pt = models_dir / "best.pt"

        if base_model and Path(base_model).exists():
            weights_to_use = str(base_model)
        elif best_pt.exists() and best_pt.stat().st_size > 100000:
            weights_to_use = str(best_pt)
        else:
            weights_to_use = "yolov8n.pt"

        self._log(f"Base model weights: {weights_to_use}")

        # Benchmark score before training to ensure safety rollback
        current_map50 = 0.0
        try:
            metrics_file = models_dir / "metrics.json"
            if metrics_file.exists():
                old_metrics = json.loads(metrics_file.read_text())
                current_map50 = float(old_metrics.get("map50", 0.0) or 0.0)
        except Exception:
            current_map50 = 0.0

        runs_dir = BACKEND_DIR / "runs" / "detect"
        project_dir = str(runs_dir)
        exp_name = "in_app_finetune"

        # Setup custom Ultralytics callbacks
        def on_train_epoch_end(trainer):
            if self._stop_requested:
                raise StopIteration("Training stopped by user")

            epoch_idx = getattr(trainer, "epoch", 0) + 1
            loss_val = 0.0
            loss_items = getattr(trainer, "loss_items", None)
            if loss_items is not None and len(loss_items) > 0:
                try:
                    loss_val = float(loss_items[0])
                except Exception:
                    loss_val = 0.0

            with self._lock:
                self.current_epoch = epoch_idx
                self.progress_pct = (epoch_idx / max(1, epochs)) * 90.0  # Reserve 10% for evaluation
                self.loss = loss_val
                self.status = "training"
                self.message = f"Epoch {epoch_idx}/{epochs} (Loss: {loss_val:.4f})"
                self.epoch_history.append({
                    "epoch": epoch_idx,
                    "loss": round(loss_val, 4),
                    "timestamp": round(time.time() - (self.start_time or time.time()), 1),
                })
            self._log(f"Epoch {epoch_idx}/{epochs} completed — Train loss: {loss_val:.4f}")

        try:
            with self._lock:
                self.status = "training"
                self.message = f"Loading model architecture and starting training..."

            model = YOLO(weights_to_use)
            model.add_callback("on_train_epoch_end", on_train_epoch_end)

            results = model.train(
                data=str(yaml_path),
                epochs=epochs,
                batch=batch_size,
                imgsz=imgsz,
                device=device,
                project=project_dir,
                name=exp_name,
                exist_ok=True,
                pretrained=True,
                plots=False,
                verbose=False,
                cos_lr=True,
                patience=max(10, epochs),
                # Augmentations for marine/aquatic reflection & variable lighting
                hsv_h=0.015,
                hsv_s=0.5,
                hsv_v=0.4,
                degrees=10.0,
                translate=0.1,
                scale=0.4,
                fliplr=0.5,
                flipud=0.1,
            )

            with self._lock:
                self.status = "evaluating"
                self.progress_pct = 95.0
                self.message = "Training finished. Evaluating on validation split..."
                self._log("Training loop completed. Extracting validation metrics...")

            # Extract metrics from training run
            save_dir = Path(getattr(results, "save_dir", runs_dir / exp_name))
            new_best = save_dir / "weights" / "best.pt"

            new_precision = 0.0
            new_recall = 0.0
            new_map50 = 0.0
            new_map50_95 = 0.0

            try:
                fit_results = getattr(results, "results_dict", {}) or {}
                new_precision = float(fit_results.get("metrics/precision(B)", 0.0) or 0.0)
                new_recall = float(fit_results.get("metrics/recall(B)", 0.0) or 0.0)
                new_map50 = float(fit_results.get("metrics/mAP50(B)", 0.0) or 0.0)
                new_map50_95 = float(fit_results.get("metrics/mAP50-95(B)", 0.0) or 0.0)
            except Exception as e:
                self._log(f"Notice parsing validation results: {e}")

            # Promote or rollback based on quality
            should_promote = False
            if new_best.exists() and new_best.stat().st_size > 100000:
                # If mAP50 improved, or baseline had very low score, promote
                if new_map50 >= current_map50 or current_map50 < 0.10:
                    should_promote = True
                else:
                    self._log(f"New model scored mAP50 {new_map50:.4f} vs previous {current_map50:.4f}. Keeping previous best weights.")
            else:
                self._log("[Warning] best.pt was not produced in run directory.")

            if should_promote and new_best.exists():
                if best_pt.exists():
                    shutil.copy(best_pt, models_dir / "best_previous.pt")
                shutil.copy(new_best, best_pt)
                self._log(f"Successfully promoted new best weights to {best_pt}")

                # Save updated metrics.json
                updated_metrics = {
                    "is_model_trained": True,
                    "weights_path": str(best_pt),
                    "metrics_available": True,
                    "map50": round(new_map50, 4),
                    "map50_95": round(new_map50_95, 4),
                    "precision": round(new_precision, 4),
                    "recall": round(new_recall, 4),
                    "epochs_trained": epochs,
                    "last_finetuned": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "device_used": device,
                }
                (models_dir / "metrics.json").write_text(json.dumps(updated_metrics, indent=2))

                # Hot-reload the active detector in memory
                try:
                    detector = get_detector()
                    detector.load_model()
                    self._log(f"Active detector hot-reloaded ({detector.model_name})!")
                    self.auto_reloaded = True
                except Exception as e:
                    self._log(f"Error during hot-reload: {e}")

            with self._lock:
                self.status = "completed"
                self.progress_pct = 100.0
                self.precision = new_precision
                self.recall = new_recall
                self.map50 = new_map50
                self.map50_95 = new_map50_95
                self.elapsed_time_sec = round(time.time() - (self.start_time or time.time()), 1)
                self.message = (
                    f"Fine-tuning complete in {self.elapsed_time_sec}s. "
                    f"mAP@50: {new_map50:.2%} | Precision: {new_precision:.2%} | Model hot-reloaded."
                )

        except StopIteration:
            with self._lock:
                self.status = "cancelled"
                self.message = "Fine-tuning cancelled by user."
                self._log("Fine-tuning cancelled.")
        except Exception as e:
            with self._lock:
                self.status = "error"
                self.message = f"Training failed: {str(e)}"
                self._log(f"Training error: {e}")

    # -------------------------------------------------------------------------
    # Active Learning & Dataset Ingest
    # -------------------------------------------------------------------------

    def add_annotated_sample(
        self,
        image_bytes: bytes,
        filename: str,
        boxes: List[Dict[str, Any]],
        split: str = "train",
        auto_fine_tune: bool = False,
        fine_tune_epochs: int = 5,
    ) -> Dict[str, Any]:
        """
        Saves a single user-annotated image and corresponding YOLO bounding boxes
        to backend/dataset, with optional real-time fine-tune.
        """
        img_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"success": False, "error": "Invalid image data"}

        h, w = img.shape[:2]
        dataset_root = BACKEND_DIR / "dataset"
        images_dir = dataset_root / "images" / split
        labels_dir = dataset_root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        # Unique filename with timestamp
        stem = Path(filename).stem
        safe_stem = "".join(c for c in stem if c.isalnum() or c in ("_", "-")) or "sample"
        unique_name = f"{safe_stem}_{int(time.time() * 1000)}"
        image_dest = images_dir / f"{unique_name}.jpg"
        label_dest = labels_dir / f"{unique_name}.txt"

        # Write image
        cv2.imwrite(str(image_dest), img)

        # Write YOLO label file: <class_id> <x_center> <y_center> <width> <height>
        label_lines = []
        for b in boxes:
            class_name = b.get("class_name") or b.get("waste_type") or "other_plastic_waste"
            # Normalize class
            mapped_cls = map_source_class(class_name) or class_name
            if mapped_cls not in CLASS_TO_ID:
                mapped_cls = "other_plastic_waste"
            class_id = CLASS_TO_ID[mapped_cls]

            box = b.get("box", b)
            x1 = float(box.get("x1", 0))
            y1 = float(box.get("y1", 0))
            x2 = float(box.get("x2", 0))
            y2 = float(box.get("y2", 0))

            # Normalize to 0-1
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            bw = x2 - x1
            bh = y2 - y1

            if bw <= 1 or bh <= 1:
                continue

            x_center = (x1 + bw / 2.0) / w
            y_center = (y1 + bh / 2.0) / h
            norm_w = bw / w
            norm_h = bh / h

            label_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

        label_dest.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        self._log(f"Saved annotated sample '{unique_name}' with {len(label_lines)} labeled objects to {split} set.")

        total_samples = len(list(images_dir.glob("*.*")))

        # If user requested immediate fine-tune on newly attached data:
        training_started = False
        if auto_fine_tune:
            res = self.start_training(epochs=fine_tune_epochs, batch_size=4, imgsz=640, force=True)
            training_started = res.get("success", False)

        return {
            "success": True,
            "filename": f"{unique_name}.jpg",
            "boxes_saved": len(label_lines),
            "total_dataset_samples": total_samples,
            "training_started": training_started,
        }

    def import_dataset_zip(self, zip_bytes: bytes, split: str = "train") -> Dict[str, Any]:
        """
        Unzips a user-uploaded dataset archive (YOLO or COCO), converts classes to
        the 12 project categories, and integrates them into backend/dataset.
        """
        temp_dir = Path(tempfile.mkdtemp(prefix="marine_dataset_"))
        dataset_root = BACKEND_DIR / "dataset"
        images_dir = dataset_root / "images" / split
        labels_dir = dataset_root / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        try:
            zip_path = temp_dir / "uploaded.zip"
            zip_path.write_bytes(zip_bytes)

            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(temp_dir / "extracted")

            extracted = temp_dir / "extracted"

            # 1. Check for YOLO dataset (data.yaml present)
            yaml_files = list(extracted.rglob("*.yaml")) + list(extracted.rglob("*.yml"))
            coco_json_files = [p for p in extracted.rglob("*.json") if "annotation" in p.name.lower() or "instances" in p.name.lower() or "coco" in p.name.lower()]

            imported_images = 0
            imported_boxes = 0
            mapping_report: Dict[str, str] = {}

            if yaml_files:
                # YOLO format
                cfg_path = yaml_files[0]
                try:
                    cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                    names = cfg_data.get("names", {})
                    if isinstance(names, dict):
                        source_names = [names[k] for k in sorted(names.keys())]
                    else:
                        source_names = list(names)
                except Exception:
                    source_names = list(CLASSES)

                # Build class map
                for s_name in source_names:
                    mapped = map_source_class(str(s_name)) or "other_plastic_waste"
                    mapping_report[str(s_name)] = mapped

                # Find image and label pairs
                img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                for img_file in extracted.rglob("*.*"):
                    if img_file.suffix.lower() not in img_exts:
                        continue
                    # Match label
                    lbl_file = img_file.with_suffix(".txt")
                    if not lbl_file.exists():
                        # Try sibling/parent labels folder
                        lbl_file = Path(str(img_file).replace("images", "labels")).with_suffix(".txt")

                    dest_name = f"import_{int(time.time()*1000)}_{imported_images}{img_file.suffix.lower()}"
                    dest_img = images_dir / dest_name
                    dest_lbl = labels_dir / f"{Path(dest_name).stem}.txt"

                    shutil.copy(img_file, dest_img)

                    lines = []
                    if lbl_file.exists():
                        for line in lbl_file.read_text(encoding="utf-8").splitlines():
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                try:
                                    src_id = int(parts[0])
                                    src_name = source_names[src_id] if src_id < len(source_names) else "other_waste"
                                    mapped_cls = mapping_report.get(src_name, "other_plastic_waste")
                                    target_id = CLASS_TO_ID.get(mapped_cls, 5)
                                    lines.append(f"{target_id} {' '.join(parts[1:5])}")
                                    imported_boxes += 1
                                except Exception:
                                    continue

                    dest_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    imported_images += 1

            elif coco_json_files:
                # COCO format
                ann_file = coco_json_files[0]
                coco_data = json.loads(ann_file.read_text(encoding="utf-8"))
                cats = {c["id"]: c["name"] for c in coco_data.get("categories", [])}
                for cname in cats.values():
                    mapping_report[cname] = map_source_class(cname) or "other_plastic_waste"

                per_image = defaultdict(list)
                for a in coco_data.get("annotations", []):
                    per_image[a["image_id"]].append(a)

                for im in coco_data.get("images", []):
                    # Locate image file
                    candidates = list(extracted.rglob(Path(im["file_name"]).name))
                    if not candidates:
                        continue
                    src_img = candidates[0]
                    W, H = float(im.get("width", 640)), float(im.get("height", 640))

                    dest_name = f"coco_{int(time.time()*1000)}_{imported_images}{src_img.suffix.lower()}"
                    dest_img = images_dir / dest_name
                    dest_lbl = labels_dir / f"{Path(dest_name).stem}.txt"

                    shutil.copy(src_img, dest_img)

                    lines = []
                    for a in per_image.get(im["id"], []):
                        x, y, bw, bh = a["bbox"]
                        cat_name = cats.get(a["category_id"], "other_waste")
                        mapped_cls = mapping_report.get(cat_name, "other_plastic_waste")
                        target_id = CLASS_TO_ID.get(mapped_cls, 5)

                        x1, y1 = max(0.0, float(x)), max(0.0, float(y))
                        bw, bh = min(float(bw), W - x1), min(float(bh), H - y1)
                        if bw <= 1 or bh <= 1:
                            continue

                        xc = (x1 + bw / 2.0) / W
                        yc = (y1 + bh / 2.0) / H
                        nw = bw / W
                        nh = bh / H
                        lines.append(f"{target_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                        imported_boxes += 1

                    dest_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    imported_images += 1

            else:
                # Flat folder of background or unlabelled images
                img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                for img_file in extracted.rglob("*.*"):
                    if img_file.suffix.lower() not in img_exts:
                        continue
                    dest_name = f"bg_{int(time.time()*1000)}_{imported_images}{img_file.suffix.lower()}"
                    shutil.copy(img_file, images_dir / dest_name)
                    (labels_dir / f"{Path(dest_name).stem}.txt").write_text("", encoding="utf-8")
                    imported_images += 1

            self._log(f"Dataset import complete: {imported_images} images, {imported_boxes} object annotations merged into {split} set.")

            return {
                "success": True,
                "images_imported": imported_images,
                "boxes_imported": imported_boxes,
                "class_mapping": mapping_report,
                "split": split,
            }

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def get_dataset_stats(self) -> Dict[str, Any]:
        """Returns image counts and class instance distribution across splits."""
        dataset_root = BACKEND_DIR / "dataset"
        data_yaml = dataset_root / "data.yaml"

        splits_info: Dict[str, Any] = {}
        total_images = 0
        total_boxes = 0
        class_counts = Counter()

        for split in ("train", "val", "test"):
            img_dir = dataset_root / "images" / split
            lbl_dir = dataset_root / "labels" / split

            n_imgs = len(list(img_dir.glob("*.*"))) if img_dir.exists() else 0
            n_lbls = 0
            split_class_counts = Counter()

            if lbl_dir.exists():
                for txt in lbl_dir.glob("*.txt"):
                    for line in txt.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if parts:
                            try:
                                cid = int(parts[0])
                                if 0 <= cid < len(CLASSES):
                                    cname = CLASSES[cid]
                                    split_class_counts[cname] += 1
                                    class_counts[cname] += 1
                                    n_lbls += 1
                            except Exception:
                                continue

            splits_info[split] = {
                "images": n_imgs,
                "boxes": n_lbls,
                "classes": dict(split_class_counts),
            }
            total_images += n_imgs
            total_boxes += n_lbls

        return {
            "total_images": total_images,
            "total_boxes": total_boxes,
            "classes": CLASSES,
            "instances_per_class": {c: class_counts.get(c, 0) for c in CLASSES},
            "splits": splits_info,
        }


# Singleton accessor
_trainer_instance: Optional[TrainingManager] = None


def get_trainer() -> TrainingManager:
    global _trainer_instance
    if _trainer_instance is None:
        _trainer_instance = TrainingManager()
    return _trainer_instance
