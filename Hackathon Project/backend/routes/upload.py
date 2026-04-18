"""FastAPI route: handles satellite image upload and validation."""

import logging
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/tiff", "image/tif", "image/jpg"}
MAX_SIZE_MB = 50


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Accept a satellite image file and return metadata.
    Actual processing is triggered via /predict.
    """
    content_type = file.content_type or ""
    if not any(ct in content_type for ct in ["image/", "application/octet-stream"]):
        # Be lenient with content type; check extension
        filename = file.filename or ""
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext not in {"png", "jpg", "jpeg", "tif", "tiff"}:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type: {content_type}. Use PNG, JPEG, or TIFF."
            )

    file_bytes = await file.read()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Maximum is {MAX_SIZE_MB} MB."
        )

    logger.info(f"Received upload: {file.filename} ({size_mb:.2f} MB)")

    return JSONResponse({
        "status": "ok",
        "filename": file.filename,
        "size_mb": round(size_mb, 2),
        "content_type": file.content_type,
        "message": "File received successfully. Call /api/predict to run analysis.",
    })
