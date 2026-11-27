import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HISTORY_FILE = DATA_DIR / "history.json"

DEFAULT_STATE = {
    "totalWasteDetected": 0,
    "confidenceSum": 0.0,
    "detectionRunsCount": 0,
    "avgConfidence": 0.0,
    "totalImagesProcessed": 0,
    "totalVideosProcessed": 0,
    "categoryCounts": {
        "Plastic": 0,
        "Metal": 0,
        "Organic": 0,
        "Glass": 0,
        "Other": 0
    },
    "history": []
}

def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

def load_history_store() -> Dict[str, Any]:
    ensure_data_dir()
    if not HISTORY_FILE.exists():
        save_history_store(DEFAULT_STATE)
        return dict(DEFAULT_STATE)
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Ensure all keys exist
            for k, v in DEFAULT_STATE.items():
                if k not in data:
                    data[k] = v
            return data
    except Exception as e:
        print(f"[HistoryStore] Error loading history: {e}")
        return dict(DEFAULT_STATE)

def save_history_store(state: Dict[str, Any]) -> None:
    ensure_data_dir()
    try:
        temp_file = HISTORY_FILE.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        temp_file.replace(HISTORY_FILE)
    except Exception as e:
        print(f"[HistoryStore] Error saving history: {e}")

def record_image_detection(filename: str, detections: List[Dict[str, Any]], avg_confidence: float, thumb_base64: str = "") -> Dict[str, Any]:
    state = load_history_store()
    
    state["totalWasteDetected"] += len(detections)
    state["totalImagesProcessed"] += 1
    state["detectionRunsCount"] += 1
    state["confidenceSum"] += (avg_confidence if avg_confidence > 0 else 0.85)
    state["avgConfidence"] = round((state["confidenceSum"] / state["detectionRunsCount"]) * 100, 1)

    # Category counts
    for d in detections:
        raw_cat = (d.get("waste_category") or "Plastic Waste").replace(" Waste", "")
        if raw_cat in state["categoryCounts"]:
            state["categoryCounts"][raw_cat] += 1
        else:
            state["categoryCounts"]["Other"] += 1

    thumb_src = f"data:image/jpeg;base64,{thumb_base64}" if thumb_base64 else ""
    timestamp = datetime.now().strftime("%b %d, %I:%M %p")

    new_item = {
        "id": int(time.time() * 1000),
        "filename": filename,
        "type": "image",
        "objectsCount": len(detections),
        "avgConfidence": round((avg_confidence if avg_confidence > 0 else 0.85) * 100),
        "date": timestamp,
        "thumb": thumb_src
    }

    # Keep last 50 history entries
    state["history"] = [new_item] + state["history"][:49]
    save_history_store(state)
    return state

def record_video_detection(filename: str, total_frame_detections: int, category_counts: Dict[str, int], avg_confidence: float = 0.86, thumb_url: str = "") -> Dict[str, Any]:
    state = load_history_store()

    state["totalWasteDetected"] += total_frame_detections
    state["totalVideosProcessed"] += 1
    state["detectionRunsCount"] += 1
    state["confidenceSum"] += (avg_confidence if avg_confidence > 0 else 0.86)
    state["avgConfidence"] = round((state["confidenceSum"] / state["detectionRunsCount"]) * 100, 1)

    for cat_name, cnt in category_counts.items():
        raw_cat = cat_name.replace(" Waste", "")
        if raw_cat in state["categoryCounts"]:
            state["categoryCounts"][raw_cat] += cnt
        else:
            state["categoryCounts"]["Other"] += cnt

    timestamp = datetime.now().strftime("%b %d, %I:%M %p")
    new_item = {
        "id": int(time.time() * 1000),
        "filename": filename,
        "type": "video",
        "objectsCount": total_frame_detections,
        "avgConfidence": round((avg_confidence if avg_confidence > 0 else 0.86) * 100),
        "date": timestamp,
        "thumb": thumb_url or "https://images.unsplash.com/photo-1544551763-46a013bb70d5?auto=format&fit=crop&w=120&q=80"
    }

    state["history"] = [new_item] + state["history"][:49]
    save_history_store(state)
    return state

def clear_history_store() -> Dict[str, Any]:
    fresh = dict(DEFAULT_STATE)
    fresh["categoryCounts"] = dict(DEFAULT_STATE["categoryCounts"])
    fresh["history"] = []
    save_history_store(fresh)
    return fresh
