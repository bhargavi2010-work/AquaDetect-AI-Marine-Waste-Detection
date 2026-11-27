from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any

class HealthResponse(BaseModel):
    status: str = "healthy"
    model_loaded: bool
    active_model_name: Optional[str] = None
    device: str
    classes_configured: List[str]
    water_segmentation_supported: bool = True
    system_version: str = "1.0.0"

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float

class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    waste_type: Optional[str] = None
    waste_category: Optional[str] = None
    confidence: float
    box: BoundingBox
    on_water_surface: Optional[bool] = None

class DetectionSummary(BaseModel):
    total_objects: int
    counts_by_category: Dict[str, int]
    average_confidence: float
    highest_confidence: float

class WaterRegionInfo(BaseModel):
    water_mask_applied: bool
    estimated_water_coverage_pct: float
    detections_filtered_out: int

class ImageDetectionResponse(BaseModel):
    success: bool
    filename: str
    processing_time_ms: float
    summary: DetectionSummary
    detections: List[DetectionItem]
    annotated_image_base64: str
    water_region: Optional[WaterRegionInfo] = None
    warnings: List[str] = []

class FrameDetectionSummary(BaseModel):
    frame_index: int
    timestamp_sec: float
    total_objects: int
    counts_by_category: Dict[str, int]
    detections: List[DetectionItem]

class VideoDetectionResponse(BaseModel):
    success: bool
    filename: str
    fps: float
    total_frames: int
    processed_frames: int
    sampling_interval: int
    processing_time_sec: float
    overall_counts_by_category: Dict[str, int]
    total_frame_detections: int
    frame_summaries: List[FrameDetectionSummary]
    annotated_video_url: Optional[str] = None
    water_mask_applied: bool = False
    notes: str = (
        "Counts represent frame-level cumulative detections. "
        "Unique object tracking is not assumed without an active multi-object tracker."
    )

class ModelEvaluationMetrics(BaseModel):
    is_model_trained: bool
    weights_path: Optional[str] = None
    metrics_available: bool
    map50: Optional[float] = None
    map50_95: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    per_class_metrics: Dict[str, Dict[str, float]] = {}
    confusion_matrix_url: Optional[str] = None
    loss_curve_url: Optional[str] = None
    setup_instructions: Optional[str] = None
    error_analysis_notes: Dict[str, str] = {}
