import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "AI-Based Marine Plastic Pollution Detection" in response.json()["message"]

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "classes_configured" in data
    assert len(data["classes_configured"]) == 6
    assert "plastic_bottle" in data["classes_configured"]
    assert data["water_segmentation_supported"] is True

def test_model_info_endpoint():
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "device" in data
    assert "classes" in data
    assert data["num_classes"] == 6

def test_evaluation_endpoint():
    response = client.get("/api/evaluation")
    assert response.status_code == 200
    data = response.json()
    assert "is_model_trained" in data
    assert "metrics_available" in data
    assert "error_analysis_notes" in data

def test_water_segmenter_unit():
    import numpy as np
    from backend.services.water_region import WaterRegionSegmenter

    segmenter = WaterRegionSegmenter()
    # Create blue water synthetic block
    blue_water_img = np.zeros((200, 200, 3), dtype=np.uint8)
    blue_water_img[:, :] = [180, 100, 20]  # BGR ocean blue

    mask, cov = segmenter.compute_water_mask(blue_water_img)
    assert mask.shape == (200, 200)
    assert cov > 50.0  # High water coverage
    assert segmenter.is_box_on_water((10, 10, 50, 50), mask) is True
