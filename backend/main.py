import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router as api_router
from backend.services.detector import get_detector


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes YOLO model once at server startup and handles clean shutdown on Windows."""
    print("[Server] Initializing Marine Plastic Detection Engine...")
    try:
        detector = get_detector()
        print(f"[Server] Model initialized on {detector.device} | Active model: {detector.model_name}")
    except Exception as e:
        print(f"[Server] Startup notice: {e}")

    try:
        yield
    except asyncio.CancelledError:
        # Suppress noisy Windows Ctrl+C CancelledError during Uvicorn lifespan shutdown
        pass
    finally:
        print("[Server] Marine Plastic Detection Engine shut down cleanly.")


app = FastAPI(
    title="AI-Based Marine Plastic Pollution Detection API",
    description="MSc Artificial Intelligence - Detection of visible floating and marine debris on water surfaces",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration for local frontend development and production hosting
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows browser frontend served on any local port (5500, 8000, 3000, etc.)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Router
app.include_router(api_router, prefix="/api")

# Mount frontend directory for single-server direct hosting
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


@app.get("/")
def root():
    return {
        "message": "AI-Based Marine Plastic Pollution Detection System API is running",
        "documentation": "/docs",
        "health_check": "/api/health",
        "frontend_ui": "/app"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["backend/api", "backend/services", "backend/schemas", "frontend"],
    )
