# AquaDetect AI — AI-Based Marine Plastic Pollution Detection System

An end-to-end Computer Vision and Deep Learning web platform designed to detect, localize, and classify floating marine and shoreline waste from images, aligned with **UN Sustainable Development Goal 14: Life Below Water (Target 14.1)**.

---

## Key Features

- **Dual-Model YOLOv8 Waste Ensemble**: Combines a pretrained 12-class waste detector (`waste_12cls.pt`) with an aquatic beverage-waste detector (`aquasense_water_waste.pt`), merged with same-class NMS, cross-class NMS, and glass-vs-plastic conflict resolution.
- **Overlapping-Tile (Sliced) Inference**: Automatically slices high-resolution water photos (`>= 1400px`) into overlapping `640x640` tiles to catch small distant floating litter.
- **Unified 12-Class Waste Taxonomy**: Maps detections cleanly into 12 waste types across 6 material categories (*Plastic, Glass, Metal, Organic, Paper, Other*).
- **Interactive Analytics Dashboard**: Real-time waste counts, category distribution donut chart (Chart.js), downloadable annotated images, and persistent analysis history.
- **Human-in-the-Loop Active Learning & In-App Fine-Tuning**:
  - Correct any mislabeled detection directly in the results table and click **Save Sample** or **Save & Fine-Tune**.
  - Upload labelled YOLO or COCO `.zip` datasets directly in the **Model** tab with automatic 12-class taxonomy mapping.
  - Run background YOLOv8 fine-tuning with a live progress bar, metrics, logs terminal, validation-gated promotion, and automatic zero-downtime model hot-reload.

---

## Tech Stack

- **Backend**: Python 3.11, FastAPI, Uvicorn, Pydantic, PyYAML
- **AI & Computer Vision**: PyTorch, Ultralytics YOLOv8, OpenCV (`cv2`), NumPy, Pillow
- **Frontend**: HTML5, CSS3, Vanilla JavaScript, Chart.js, Bootstrap Icons

---

## 12-Class Waste Taxonomy

| ID | Class Name | Material Category |
| :---: | :--- | :--- |
| 0 | `plastic_bottle` | Plastic Waste |
| 1 | `plastic_bag` | Plastic Waste |
| 2 | `food_wrapper` | Plastic Waste |
| 3 | `plastic_container` | Plastic Waste |
| 4 | `fishing_related_plastic` | Plastic Waste |
| 5 | `other_plastic_waste` | Plastic Waste |
| 6 | `glass_bottle` | Glass Waste |
| 7 | `metal_can` | Metal Waste |
| 8 | `other_metal_waste` | Metal Waste |
| 9 | `organic_waste` | Organic Waste |
| 10 | `paper_cardboard` | Paper Waste |
| 11 | `other_waste` | Other Waste |

---

## Project Structure

```text
├── backend/
│   ├── api/
│   │   └── routes.py              # REST API (detection, history, dataset upload, training, hot-reload)
│   ├── dataset/
│   │   └── data.yaml              # 12-class YOLO dataset config
│   ├── models/                    # Pretrained & fine-tuned weights (downloaded via download_models.py)
│   ├── schemas/
│   │   └── detection.py           # Pydantic request/response schemas
│   ├── services/
│   │   ├── detector.py            # YOLOv8 ensemble inference, tiling & NMS
│   │   ├── taxonomy.py            # Single source of truth for 12 waste classes & mapping
│   │   ├── trainer.py             # Background fine-tuning, zip dataset importer & active learning
│   │   ├── water_region.py        # HSV water-surface segmentation
│   │   ├── image_processing.py    # Bounding box rendering & Base64 encoding
│   │   ├── evaluation.py          # Validation metrics loader
│   │   └── history_store.py       # Persistent detection history
│   ├── training/
│   │   ├── prepare_dataset.py     # CLI COCO/YOLO dataset merger
│   │   ├── train.py               # CLI training script
│   │   ├── validate.py            # CLI validation script
│   │   └── predict.py             # CLI prediction script
│   ├── download_models.py         # Downloads pretrained ensemble weights into backend/models/
│   ├── main.py                    # FastAPI server & static frontend mount (/app)
│   └── requirements.txt           # Python dependencies
├── frontend/
│   ├── index.html                 # 5-page web interface (Dashboard, Upload, Model, About, History)
│   ├── css/styles.css             # Responsive ocean-themed UI styles
│   └── js/app.js                  # Detection API calls, Chart.js, active learning & training console
├── sample_media/                  # Sample marine & shoreline test images
├── tests/
│   └── test_api.py                # Automated FastAPI & OpenCV tests
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/bhargavi2010-work/AquaDetect-AI-Marine-Waste-Detection.git
cd AquaDetect-AI-Marine-Waste-Detection
python -m venv venv
```

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r backend/requirements.txt
```

### 3. Download Pretrained Waste Detection Weights
Large `.pt` weights are excluded from Git. Download them automatically with one command:
```bash
python backend/download_models.py
```

### 4. Run the Application
```bash
python -m backend.main
```

Open in your browser:
- **Web App UI**: [http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/)
- **Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check**: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

---

## Testing
```bash
pytest tests/test_api.py -v
```

---

## Team (Group 01)
Built collaboratively by **Monisha S**, **Saeema Shaikh**, **Bhargavi Suthar**, **Vidhi Patel**, **Mahi Patel**, and **Suyog Pandey**.
