"""
FastAPI application entry point for the
Satellite Disaster Damage Assessment System.
"""

import sys
import os

# Ensure the project root is on sys.path so relative imports work
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.routes.upload import router as upload_router
from backend.routes.predict import router as predict_router

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Satellite Disaster Damage Assessment API",
    description=(
        "End-to-end pipeline: upload a satellite image → semantic segmentation → "
        "geo-tagged severity zones → rescue priority map."
    ),
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API Routes ─────────────────────────────────────────────────────────────────
app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(predict_router, prefix="/api", tags=["Prediction"])

# ── Serve Frontend ─────────────────────────────────────────────────────────────
# Mount frontend assets at both /static and directly at root so that
# relative paths in index.html (style.css, app.js) resolve correctly.
FRONTEND_DIR = os.path.join(ROOT, "frontend")
if os.path.exists(FRONTEND_DIR):

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    @app.get("/style.css", include_in_schema=False)
    async def serve_css():
        return FileResponse(os.path.join(FRONTEND_DIR, "style.css"), media_type="text/css")

    @app.get("/app.js", include_in_schema=False)
    async def serve_js():
        return FileResponse(os.path.join(FRONTEND_DIR, "app.js"), media_type="application/javascript")

    # Also expose full directory under /static for any other assets
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/api/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "service": "Satellite Disaster Assessment API", "version": "1.0.0"}


# ── Dev server ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
