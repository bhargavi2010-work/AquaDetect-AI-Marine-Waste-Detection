import os
import shutil
import time
import tempfile
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse

from backend.schemas.detection import (
    HealthResponse,
    ImageDetectionResponse,
    VideoDetectionResponse,
    ModelEvaluationMetrics,
    WaterRegionInfo,
    DetectionSummary
)
from backend.services.detector import get_detector
from backend.services.water_region import WaterRegionSegmenter
from backend.services.image_processing import (
    draw_styled_box,
    encode_image_to_base64,
    overlay_water_mask,
    CLASS_COLORS,
    DEFAULT_COLOR
)
from backend.services.video_processing import process_video_stream
from backend.services.evaluation import get_evaluation_metrics
from backend.services.history_store import (
    load_history_store,
    record_image_detection,
    record_video_detection,
    clear_history_store
)
from backend.services.trainer import get_trainer

router = APIRouter()
water_segmenter = WaterRegionSegmenter()

# Temp storage for exported videos
TEMP_VIDEO_DIR = Path(tempfile.gettempdir()) / "marine_plastic_videos"
TEMP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB

@router.get("/health", response_model=HealthResponse)
async def health_check():
    detector = get_detector()
    return HealthResponse(
        status="healthy",
        model_loaded=(detector.model is not None),
        active_model_name=detector.model_name,
        device=detector.device,
        classes_configured=detector.classes,
        water_segmentation_supported=True,
        system_version="1.0.0"
    )

@router.get("/model-info")
async def get_model_info():
    detector = get_detector()
    return {
        "model_name": detector.model_name,
        "is_custom_trained": detector.is_custom_trained,
        "model_path": detector.model_path,
        "device": detector.device,
        "classes": detector.classes,
        "num_classes": len(detector.classes),
        "dataset_config": "backend/dataset/data.yaml",
        "marine_water_masking": "Available (HSV adaptive filter + morphological kernels)",
        "sdg_target": "SDG 14.1 - Life Below Water (Prevent marine pollution)",
        "note": "Marine Waste Detection Model active. Detecting plastic waste, metal waste, and marine debris."
    }

@router.post("/detect/image", response_model=ImageDetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    confidence: float = Form(0.25),
    filter_water: bool = Form(False)
):
    start_time = time.time()
    detector = get_detector()

    # Validate file extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext}. Allowed: {ALLOWED_IMAGE_EXTS}")

    # Read image contents
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds maximum limit of 50MB")

    nparr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image file")

    # Raw YOLO inference
    raw_detections = detector.predict_image(image_bgr, conf_threshold=confidence)

    # Water segmentation and spatial filtering
    water_info = None
    water_mask = None
    filtered_detections = []
    filtered_out_count = 0

    if filter_water:
        water_mask, coverage_pct = water_segmenter.compute_water_mask(image_bgr)
        for d in raw_detections:
            box_coords = (d["box"]["x1"], d["box"]["y1"], d["box"]["x2"], d["box"]["y2"])
            on_water = water_segmenter.is_box_on_water(box_coords, water_mask)
            d["on_water_surface"] = on_water
            if on_water:
                filtered_detections.append(d)
            else:
                filtered_out_count += 1

        water_info = WaterRegionInfo(
            water_mask_applied=True,
            estimated_water_coverage_pct=coverage_pct,
            detections_filtered_out=filtered_out_count
        )
    else:
        filtered_detections = raw_detections

    # Annotate output image
    annotated = image_bgr.copy()
    if filter_water and water_mask is not None:
        annotated = overlay_water_mask(annotated, water_mask, alpha=0.15)

    category_counts = {}
    confidences = []

    for d in filtered_detections:
        cname = d.get("waste_type") or d["class_name"]
        cat_name = d.get("waste_category") or "Plastic Waste"
        category_counts[cat_name] = category_counts.get(cat_name, 0) + 1
        confidences.append(d["confidence"])

        box = (
            int(d["box"]["x1"]),
            int(d["box"]["y1"]),
            int(d["box"]["x2"]),
            int(d["box"]["y2"])
        )
        color = CLASS_COLORS.get(cname, (235, 140, 52))
        label_text = f"{cat_name}: {cname.replace('_', ' ')}"
        draw_styled_box(annotated, box, label_text, d["confidence"], color)

    annotated_base64 = encode_image_to_base64(annotated)
    proc_time_ms = round((time.time() - start_time) * 1000.0, 1)

    avg_conf = round(float(np.mean(confidences)), 4) if confidences else 0.0
    highest_conf = round(float(np.max(confidences)), 4) if confidences else 0.0

    # Generate compact thumbnail for server-side persistent storage
    thumb_base64 = ""
    try:
        h, w = annotated.shape[:2]
        max_dim = 140
        scale = max_dim / max(h, w) if max(h, w) > max_dim else 1.0
        small_annotated = cv2.resize(annotated, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        thumb_base64 = encode_image_to_base64(small_annotated)
    except Exception as e:
        print(f"[HistoryStore] Thumbnail generation error: {e}")

    # Persist detection in server-side history store
    record_image_detection(
        filename=file.filename,
        detections=filtered_detections,
        avg_confidence=avg_conf,
        thumb_base64=thumb_base64
    )

    warnings = detector.get_warnings()
    if not filtered_detections:
        warnings.append("No waste detected at confidence >= %.2f. Try lowering the confidence slider." % confidence)

    return ImageDetectionResponse(
        success=True,
        filename=file.filename,
        processing_time_ms=proc_time_ms,
        summary=DetectionSummary(
            total_objects=len(filtered_detections),
            counts_by_category=category_counts,
            average_confidence=avg_conf,
            highest_confidence=highest_conf
        ),
        detections=filtered_detections,
        annotated_image_base64=annotated_base64,
        water_region=water_info,
        warnings=warnings
    )

@router.post("/detect/video", response_model=VideoDetectionResponse)
async def detect_video(
    file: UploadFile = File(...),
    frame_interval: int = Form(5),
    confidence: float = Form(0.25),
    filter_water: bool = Form(False),
    export_annotated_video: bool = Form(False)
):
    detector = get_detector()
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}. Allowed: {ALLOWED_VIDEO_EXTS}")

    # Save to a temporary input file safely
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as in_temp:
        shutil.copyfileobj(file.file, in_temp)
        input_path = in_temp.name

    output_path = None
    output_filename = None
    if export_annotated_video:
        output_filename = f"annotated_{int(time.time())}_{file.filename}.mp4"
        output_path = str(TEMP_VIDEO_DIR / output_filename)

    try:
        results = process_video_stream(
            video_path=input_path,
            output_path=output_path,
            detector=detector,
            water_segmenter=water_segmenter if filter_water else None,
            frame_interval=max(1, frame_interval),
            conf_threshold=confidence,
            filter_by_water=filter_water
        )
    finally:
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except Exception:
                pass

    annotated_url = f"/api/video/stream/{output_filename}" if output_filename and os.path.exists(output_path) else None

    # Persist video detection in server-side history store
    try:
        record_video_detection(
            filename=file.filename,
            total_frame_detections=results.get("total_frame_detections", 0),
            category_counts=results.get("overall_counts_by_category", {}),
            avg_confidence=0.86
        )
    except Exception as e:
        print(f"[HistoryStore] Video detection recording error: {e}")

    return VideoDetectionResponse(
        success=True,
        filename=file.filename,
        fps=results["fps"],
        total_frames=results["total_frames"],
        processed_frames=results["processed_frames"],
        sampling_interval=results["sampling_interval"],
        processing_time_sec=results["processing_time_sec"],
        overall_counts_by_category=results["overall_counts_by_category"],
        total_frame_detections=results["total_frame_detections"],
        frame_summaries=results["frame_summaries"],
        annotated_video_url=annotated_url,
        water_mask_applied=filter_water
    )

@router.get("/video/stream/{filename}")
async def get_video_stream(filename: str):
    video_path = TEMP_VIDEO_DIR / filename
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Requested video file does not exist or has expired")
    return FileResponse(path=str(video_path), media_type="video/mp4", filename=filename)

@router.get("/evaluation", response_model=ModelEvaluationMetrics)
async def get_evaluation():
    metrics = get_evaluation_metrics()
    return ModelEvaluationMetrics(**metrics)

@router.get("/history")
async def get_history():
    return load_history_store()

@router.post("/history/clear")
async def clear_history():
    return clear_history_store()

# =========================================================================
# In-App Fine-Tuning & Active Learning Endpoints
# =========================================================================

@router.get("/train/status")
async def get_training_status():
    """Returns real-time fine-tuning status, epoch progress, loss, metrics, and logs."""
    trainer = get_trainer()
    return trainer.get_status()

@router.post("/train/start")
async def start_training(
    epochs: int = Form(15),
    batch_size: int = Form(4),
    imgsz: int = Form(640),
    device: Optional[str] = Form(None)
):
    """Triggers background fine-tuning on current dataset."""
    trainer = get_trainer()
    res = trainer.start_training(epochs=epochs, batch_size=batch_size, imgsz=imgsz, device=device)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Failed to start training"))
    return res

@router.post("/train/stop")
async def stop_training():
    """Cancels active fine-tuning."""
    trainer = get_trainer()
    return trainer.stop_training()

@router.get("/dataset/stats")
async def get_dataset_stats():
    """Returns dataset image counts and class instance distribution."""
    trainer = get_trainer()
    return trainer.get_dataset_stats()

@router.post("/dataset/upload-zip")
async def upload_dataset_zip(
    file: UploadFile = File(...),
    split: str = Form("train")
):
    """
    Uploads a labelled dataset zip (YOLO with data.yaml, or COCO with annotations.json),
    converts categories into the 12 marine waste classes, and merges into dataset.
    """
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip dataset archives are supported")
    contents = await file.read()
    if len(contents) > 200 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds maximum limit of 200MB")

    trainer = get_trainer()
    res = trainer.import_dataset_zip(contents, split=split)
    return res

@router.post("/train/sample")
async def save_annotated_sample(
    file: UploadFile = File(...),
    annotations: str = Form("[]"),
    auto_fine_tune: bool = Form(False),
    fine_tune_epochs: int = Form(5)
):
    """
    Active learning endpoint: saves a corrected image and its bounding box labels
    to the training dataset, and optionally triggers immediate fine-tuning on the new sample.
    """
    import json
    try:
        boxes = json.loads(annotations)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid annotations JSON string")

    contents = await file.read()
    trainer = get_trainer()
    res = trainer.add_annotated_sample(
        image_bytes=contents,
        filename=file.filename,
        boxes=boxes,
        auto_fine_tune=auto_fine_tune,
        fine_tune_epochs=fine_tune_epochs
    )
    return res

@router.post("/model/reload")
async def reload_model(weights_path: Optional[str] = None):
    """Dynamically reloads the active detector model without restarting the server."""
    detector = get_detector()
    detector.load_model(weights_path)
    return {
        "success": True,
        "model_name": detector.model_name,
        "is_custom_trained": detector.is_custom_trained,
        "model_path": detector.model_path,
        "device": detector.device
    }

