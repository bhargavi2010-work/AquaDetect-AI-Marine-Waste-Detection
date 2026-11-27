import cv2
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
import numpy as np

from .detector import MarinePlasticDetector
from .water_region import WaterRegionSegmenter
from .image_processing import draw_styled_box, CLASS_COLORS, DEFAULT_COLOR

def process_video_stream(
    video_path: str,
    output_path: Optional[str],
    detector: MarinePlasticDetector,
    water_segmenter: Optional[WaterRegionSegmenter] = None,
    frame_interval: int = 5,
    conf_threshold: float = 0.25,
    filter_by_water: bool = False
) -> Dict[str, Any]:
    """
    Processes video frames at configurable sampling intervals, applies waste detection,
    computes frame-level metrics, and optionally exports an annotated video stream.
    Distinguishes frame-level cumulative detections from unique objects.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Video writer if output is requested
    writer = None
    if output_path:
        # Use mp4v or avc1 for maximum browser compatibility
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_fps = fps / frame_interval
        writer = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))

    frame_summaries = []
    category_counts = defaultdict(int)
    total_detections_across_frames = 0
    frame_index = 0
    processed_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_interval == 0:
            timestamp = round(frame_index / fps, 2)
            processed_count += 1

            # Detect objects
            raw_detections = detector.predict_image(frame, conf_threshold=conf_threshold)

            # Optional water filtering
            filtered_detections = []
            water_mask = None
            if filter_by_water and water_segmenter:
                water_mask, _ = water_segmenter.compute_water_mask(frame)

            for d in raw_detections:
                box = (d["box"]["x1"], d["box"]["y1"], d["box"]["x2"], d["box"]["y2"])
                is_on_water = True
                if filter_by_water and water_segmenter and water_mask is not None:
                    is_on_water = water_segmenter.is_box_on_water(box, water_mask)

                d["on_water_surface"] = is_on_water
                if (not filter_by_water) or is_on_water:
                    filtered_detections.append(d)
                    category_counts[d["class_name"]] += 1
                    total_detections_across_frames += 1

            # Annotate frame if exporting
            if writer:
                annotated_frame = frame.copy()
                for d in filtered_detections:
                    box_coords = (
                        int(d["box"]["x1"]),
                        int(d["box"]["y1"]),
                        int(d["box"]["x2"]),
                        int(d["box"]["y2"])
                    )
                    color = CLASS_COLORS.get(d["class_name"], DEFAULT_COLOR)
                    draw_styled_box(
                        annotated_frame,
                        box_coords,
                        d["class_name"],
                        d["confidence"],
                        color
                    )

                # Add timestamp and counter overlay
                overlay_text = f"Frame {frame_index} | T: {timestamp}s | Detections: {len(filtered_detections)}"
                cv2.putText(
                    annotated_frame,
                    overlay_text,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
                writer.write(annotated_frame)

            # Record frame summary
            frame_counts = defaultdict(int)
            for d in filtered_detections:
                frame_counts[d["class_name"]] += 1

            frame_summaries.append({
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "total_objects": len(filtered_detections),
                "counts_by_category": dict(frame_counts),
                "detections": filtered_detections
            })

        frame_index += 1

    cap.release()
    if writer:
        writer.release()

    elapsed = round(time.time() - start_time, 2)

    return {
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "processed_frames": processed_count,
        "sampling_interval": frame_interval,
        "processing_time_sec": elapsed,
        "overall_counts_by_category": dict(category_counts),
        "total_frame_detections": total_detections_across_frames,
        "frame_summaries": frame_summaries
    }
