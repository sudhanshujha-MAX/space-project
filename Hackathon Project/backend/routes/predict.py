"""FastAPI route: orchestrates the full prediction pipeline."""

import sys
import os
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from typing import Optional

from backend.services.preprocessing import (
    load_image_from_bytes,
    resize_image,
    simulate_multispectral_analysis,
)
from backend.services.postprocessing import (
    smooth_mask,
    overlay_mask_on_image,
    ndarray_to_base64_png,
    generate_legend_stats,
    mask_to_rgb,
)
from backend.services.geospatial import mask_to_geojson, build_rescue_priority_report
from models.inference import DisasterInferenceEngine

logger = logging.getLogger(__name__)
router = APIRouter()

_engine: Optional[DisasterInferenceEngine] = None


def get_engine() -> DisasterInferenceEngine:
    global _engine
    if _engine is None:
        weights = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "models", "pretrained", "unet_disaster.pth"
        )
        _engine = DisasterInferenceEngine(
            model_path=weights if os.path.exists(weights) else None
        )
    return _engine


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    min_lat:       float = Form(default=8.17),
    max_lat:       float = Form(default=12.79),
    min_lon:       float = Form(default=74.85),
    max_lon:       float = Form(default=77.37),
    grid_size:     int   = Form(default=4),
    disaster_type: str   = Form(default="generic"),
):
    """
    Full pipeline:
      1. Load & preprocess image
      2. Run spectral/UNet segmentation (disaster-type aware)
      3. Smooth mask
      4. Generate overlay + GeoJSON + priority list
    """
    t0 = time.time()

    file_bytes = await file.read()
    try:
        image = load_image_from_bytes(file_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}")

    image = resize_image(image, max_size=1024)
    spectral_meta = simulate_multispectral_analysis(image)

    engine = get_engine()
    try:
        mask, severity_meta = engine.run(image, disaster_type=disaster_type)
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Model inference failed: {e}")

    mask       = smooth_mask(mask)
    overlay    = overlay_mask_on_image(image, mask, alpha=0.50)
    overlay_b64 = ndarray_to_base64_png(overlay)
    mask_b64   = ndarray_to_base64_png(mask_to_rgb(mask))
    legend_stats = generate_legend_stats(mask)

    bbox = {"min_lat": min_lat, "max_lat": max_lat, "min_lon": min_lon, "max_lon": max_lon}
    geojson, priority_list = mask_to_geojson(
        mask, bbox=bbox, grid_size=grid_size, disaster_type=disaster_type
    )
    report = build_rescue_priority_report(priority_list)

    elapsed = round(time.time() - t0, 2)
    logger.info(f"Prediction done in {elapsed}s | {disaster_type} | sev={severity_meta['severity_level']}")

    return JSONResponse({
        "status":           "success",
        "elapsed_seconds":  elapsed,
        "disaster_type":    disaster_type,
        "severity":         severity_meta,
        "spectral_analysis": spectral_meta,
        "legend":           legend_stats,
        "overlay_image":    overlay_b64,
        "mask_image":       mask_b64,
        "geojson":          geojson,
        "rescue_report":    report,
    })


@router.get("/sample")
async def run_sample_prediction(
    disaster_type: str = "flood",
    region: str = "kerala",
):
    """
    Run demo on a richly synthesized satellite-like image.
    ?disaster_type=flood|earthquake|wildfire|cyclone|generic
    ?region=kerala|turkey|myanmar|california|generic
    """
    import numpy as np
    import math

    REGIONS = {
        "kerala":     {"min_lat": 8.17,  "max_lat": 12.79, "min_lon": 74.85,  "max_lon": 77.37,  "center": [10.5,  76.2]},
        "turkey":     {"min_lat": 36.0,  "max_lat": 42.1,  "min_lon": 25.8,   "max_lon": 44.8,   "center": [39.0,  35.0]},
        "myanmar":    {"min_lat": 15.7,  "max_lat": 28.5,  "min_lon": 92.2,   "max_lon": 101.2,  "center": [20.0,  96.0]},
        "california": {"min_lat": 32.5,  "max_lat": 42.0,  "min_lon": -124.4, "max_lon": -114.1, "center": [37.5, -119.5]},
        "generic":    {"min_lat": 8.17,  "max_lat": 12.79, "min_lon": 74.85,  "max_lon": 77.37,  "center": [10.5,  76.2]},
    }

    def rc(pct, total):
        """Return integer pixel count from percentage — safe for slicing."""
        return max(1, int(round(pct * total)))

    t0  = time.time()
    rng = np.random.default_rng(42)
    
    # Dynamically match aspect ratio of the target region so the overlay isn't stretched
    bbox_data = REGIONS.get(region, REGIONS["generic"])
    lat_diff = bbox_data["max_lat"] - bbox_data["min_lat"]
    lon_diff = bbox_data["max_lon"] - bbox_data["min_lon"]
    center_lat_rad = math.radians(bbox_data["center"][0])
    # Approximate physical aspect ratio at this latitude
    lon_diff_adj = lon_diff * math.cos(center_lat_rad)
    aspect_ratio = lon_diff_adj / lat_diff if lat_diff > 0 else 1.0
    
    w = 768
    h = max(256, int(w / aspect_ratio))

    # Dry scrubland base
    image = np.full((h, w, 3), [100, 90, 75], dtype=np.uint8)

    if disaster_type == "flood":
        # Water body — top-left quadrant
        fh, fw = rc(0.38, h), rc(0.42, w)
        flood = rng.integers(15, 60, (fh, fw, 3), dtype=np.uint8)
        flood[:, :, 2] = rng.integers(140, 210, (fh, fw), dtype=np.uint8)
        flood[:, :, 1] = rng.integers(70,  120, (fh, fw), dtype=np.uint8)
        image[:fh, :fw] = flood

        # Partially flooded extension
        y1, y2 = fh, min(fh + 60, h)
        x1, x2 = fw, min(fw + 80, w)
        image[y1:y2, x1:x2, 2] = rng.integers(100, 160, (y2-y1, x2-x1), dtype=np.uint8)

        # Damaged structures (scattered patches)
        for _ in range(18):
            ry = int(rng.integers(fh // 2, h - 60))
            rx = int(rng.integers(fw // 2, w - 60))
            rs = int(rng.integers(25, 55))
            ry2, rx2 = min(ry + rs, h), min(rx + rs, w)
            image[ry:ry2, rx:rx2] = rng.integers(55, 110, (ry2-ry, rx2-rx, 3), dtype=np.uint8)

        # Intact vegetation — bottom-right
        vy1 = rc(0.55, h); vx1 = rc(0.55, w)
        image[vy1:, vx1:, 1] = rng.integers(110, 175, (h - vy1, w - vx1), dtype=np.uint8)

    elif disaster_type == "earthquake":
        # Rubble-filled urban grid
        for ry in range(0, h, 60):
            for rx in range(0, w, 60):
                bh = min(int(rng.integers(20, 45)), h - ry)
                bw = min(int(rng.integers(20, 45)), w - rx)
                if bh <= 0 or bw <= 0:
                    continue
                br = int(rng.integers(40, 100))
                patch = np.full((bh, bw, 3), [br, max(0, br-10), max(0, br-18)], dtype=np.uint8)
                image[ry:ry+bh, rx:rx+bw] = patch

        # Road grid (darker horizontal and vertical bands)
        for i in range(0, h, 80):
            y2 = min(i + 8, h)
            image[i:y2, :] = rng.integers(55, 85, (y2-i, w, 3), dtype=np.uint8)
        for j in range(0, w, 80):
            x2 = min(j + 8, w)
            image[:, j:x2] = rng.integers(55, 85, (h, x2-j, 3), dtype=np.uint8)

        # Small water pool — bottom-left
        wy1 = rc(0.75, h); wx2 = rc(0.18, w)
        image[wy1:, :wx2, 2] = rng.integers(130, 200, (h - wy1, wx2), dtype=np.uint8)

    elif disaster_type == "wildfire":
        # Burn scar — top 55%
        burn_h = rc(0.55, h)
        burn = rng.integers(20, 70, (burn_h, w, 3), dtype=np.uint8)
        burn[:, :, 0] = rng.integers(80, 140, (burn_h, w), dtype=np.uint8)
        burn[:, :, 2] = rng.integers(10, 30,  (burn_h, w), dtype=np.uint8)
        image[:burn_h, :] = burn

        # Active fire front band
        ff_y = burn_h
        ff_end = min(ff_y + 30, h)
        image[ff_y:ff_end, :, 0] = rng.integers(200, 240, (ff_end - ff_y, w), dtype=np.uint8)
        image[ff_y:ff_end, :, 1] = rng.integers(70,  120, (ff_end - ff_y, w), dtype=np.uint8)
        image[ff_y:ff_end, :, 2] = rng.integers(0,   30,  (ff_end - ff_y, w), dtype=np.uint8)

        # Intact green area — below fire front
        ig_start = ff_end
        if ig_start < h:
            image[ig_start:, :, 1] = rng.integers(100, 170, (h - ig_start, w), dtype=np.uint8)

        # Water body — right side
        wy1 = rc(0.30, h); wy2 = rc(0.60, h); wx1 = rc(0.80, w)
        image[wy1:wy2, wx1:, 2] = rng.integers(140, 200, (wy2 - wy1, w - wx1), dtype=np.uint8)

    elif disaster_type == "cyclone":
        # Flooded coastal strip — left 30%
        cx2 = rc(0.30, w)
        image[:, :cx2, 2] = rng.integers(120, 190, (h, cx2), dtype=np.uint8)
        image[:, :cx2, 1] = rng.integers(60,  100, (h, cx2), dtype=np.uint8)

        # Debris — center band
        dx1, dx2 = rc(0.30, w), rc(0.65, w)
        image[:, dx1:dx2] = rng.integers(55, 115, (h, dx2 - dx1, 3), dtype=np.uint8)

        # Road blockage horizontal strips
        for i in range(0, h, 90):
            rw_end = min(i + 12, h)
            image[i:rw_end, :] = rng.integers(80, 130, (rw_end - i, w, 3), dtype=np.uint8)

        # Intact inland vegetation — bottom-right
        vy1 = rc(0.40, h); vx1 = rc(0.65, w)
        image[vy1:, vx1:, 1] = rng.integers(100, 165, (h - vy1, w - vx1), dtype=np.uint8)

    else:  # generic mixed
        # Water — top-left
        ay2, ax2 = rc(0.30, h), rc(0.35, w)
        image[:ay2, :ax2, 2] = rng.integers(130, 200, (ay2, ax2), dtype=np.uint8)

        # Damage — center
        by1, by2 = rc(0.25, h), rc(0.65, h)
        bx1, bx2 = rc(0.20, w), rc(0.75, w)
        image[by1:by2, bx1:bx2] = rng.integers(55, 120, (by2-by1, bx2-bx1, 3), dtype=np.uint8)

        # Road strip
        cy1, cy2 = rc(0.50, h), rc(0.58, h)
        image[cy1:cy2, :] = rng.integers(85, 130, (cy2-cy1, w, 3), dtype=np.uint8)

        # Wildfire scar — bottom-right
        dy1 = rc(0.60, h); dx1 = rc(0.60, w)
        image[dy1:, dx1:, 0] = rng.integers(130, 190, (h-dy1, w-dx1), dtype=np.uint8)

    spectral_meta = simulate_multispectral_analysis(image)

    engine = get_engine()
    mask, severity_meta = engine.run(image, disaster_type=disaster_type)
    mask        = smooth_mask(mask)
    overlay     = overlay_mask_on_image(image, mask, alpha=0.50)
    overlay_b64 = ndarray_to_base64_png(overlay)
    mask_b64    = ndarray_to_base64_png(mask_to_rgb(mask))
    legend_stats = generate_legend_stats(mask)

    bbox_data = REGIONS.get(region, REGIONS["generic"])
    bbox      = {k: bbox_data[k] for k in ("min_lat", "max_lat", "min_lon", "max_lon")}
    geojson, priority_list = mask_to_geojson(
        mask, bbox=bbox, grid_size=4, disaster_type=disaster_type
    )
    report = build_rescue_priority_report(priority_list)

    elapsed = round(time.time() - t0, 2)

    return JSONResponse({
        "status":            "success",
        "source":            "synthetic_sample",
        "elapsed_seconds":   elapsed,
        "disaster_type":     disaster_type,
        "region":            region,
        "map_center":        bbox_data["center"],
        "severity":          severity_meta,
        "spectral_analysis": spectral_meta,
        "legend":            legend_stats,
        "overlay_image":     overlay_b64,
        "mask_image":        mask_b64,
        "geojson":           geojson,
        "rescue_report":     report,
    })
    """
    Run demo on a richly synthesized satellite-like image.
    Pass ?disaster_type=flood|earthquake|wildfire|cyclone|generic
    Pass ?region=kerala|turkey|myanmar|california|generic
    """
    import numpy as np

    REGIONS = {
        "kerala":     {"min_lat": 8.17,  "max_lat": 12.79, "min_lon": 74.85, "max_lon": 77.37, "center": [10.5, 76.2]},
        "turkey":     {"min_lat": 36.0,  "max_lat": 42.1,  "min_lon": 25.8,  "max_lon": 44.8,  "center": [39.0, 35.0]},
        "myanmar":    {"min_lat": 15.7,  "max_lat": 28.5,  "min_lon": 92.2,  "max_lon": 101.2, "center": [20.0, 96.0]},
        "california": {"min_lat": 32.5,  "max_lat": 42.0,  "min_lon": -124.4,"max_lon": -114.1,"center": [37.5, -119.5]},
        "generic":    {"min_lat": 8.17,  "max_lat": 12.79, "min_lon": 74.85, "max_lon": 77.37, "center": [10.5, 76.2]},
    }

    t0 = time.time()
    rng = np.random.default_rng(42)
    h, w = 768, 768

    image = np.full((h, w, 3), [100, 90, 75], dtype=np.uint8)  # dry scrubland base

    if disaster_type == "flood":
        # Large water body (top-left ~35% of image)
        fh, fw = int(h * 0.38), int(w * 0.42)
        flood = rng.integers(15, 60, (fh, fw, 3))
        flood[:, :, 2] = rng.integers(140, 210, (fh, fw))
        flood[:, :, 1] = rng.integers(70, 120, (fh, fw))
        image[:fh, :fw] = flood
        # Partially flooded urban center
        image[fh:fh+60, fw:fw+80, 2] = rng.integers(100, 160, (60, 80))
        # Damaged structures (gray-brown patches)
        for _ in range(18):
            ry, rx = rng.integers(fh//2, h-60), rng.integers(fw//2, w-60)
            rs = rng.integers(25, 55)
            image[ry:ry+rs, rx:rx+rs] = rng.integers(55, 110, (rs, rs, 3))
        # Intact vegetation (bottom-right)
        image[int(h*0.55):, int(w*0.55):, 1] = rng.integers(110, 175, (int(h*0.45), int(w*0.45)))

    elif disaster_type == "earthquake":
        # Rubble-filled urban grid (dominant)
        for ry in range(0, h, 60):
            for rx in range(0, w, 60):
                bh = min(rng.integers(20, 45), h - ry)
                bw = min(rng.integers(20, 45), w - rx)
                brightness = rng.integers(40, 100)
                image[ry:ry+bh, rx:rx+bw] = [brightness, brightness - rng.integers(0,15), brightness - rng.integers(0,20)]
        # Road grid (darker bands)
        for i in range(0, h, 80):
            image[i:i+8, :] = rng.integers(55, 85, (8, w, 3))
        for j in range(0, w, 80):
            image[:, j:j+8] = rng.integers(55, 85, (h, 8, 3))
        # Small water pool (bottom-left)
        image[int(h*0.75):, :int(w*0.18), 2] = rng.integers(130, 200, (int(h*0.25), int(w*0.18)))

    elif disaster_type == "wildfire":
        # Burn scars (dark reddish-brown, top portion)
        burn_h = int(h * 0.55)
        burn = rng.integers(20, 70, (burn_h, w, 3))
        burn[:, :, 0] = rng.integers(80, 140, (burn_h, w))  # reddish
        burn[:, :, 2] = rng.integers(10, 30, (burn_h, w))   # low blue
        image[:burn_h, :] = burn
        # Active fire front (bright orange band)
        ff_y = burn_h
        image[ff_y:ff_y+30, :] = [220, 100, 30]
        image[ff_y:ff_y+30, :, 0] = rng.integers(200, 240, (30, w))
        image[ff_y:ff_y+30, :, 1] = rng.integers(70, 120, (30, w))
        # Intact green area (bottom)
        intact_h = h - burn_h - 30
        image[ff_y+30:, :, 1] = rng.integers(100, 170, (intact_h, w))
        # Water body (right side)
        image[int(h*0.3):int(h*0.6), int(w*0.8):, 2] = rng.integers(140, 200, (int(h*0.3), int(w*0.2)))

    elif disaster_type == "cyclone":
        # Flooded coastal strip (left)
        image[:, :int(w*0.30), 2] = rng.integers(120, 190, (h, int(w*0.30)))
        image[:, :int(w*0.30), 1] = rng.integers(60, 100, (h, int(w*0.30)))
        # Debris-covered area (center)
        image[:, int(w*0.30):int(w*0.65)] = rng.integers(55, 115, (h, int(w*0.35), 3))
        # Road blockages (diagonal strips)
        for i in range(0, h, 90):
            rw_end = min(i + 12, h)
            image[i:rw_end, :] = rng.integers(80, 130, (rw_end-i, w, 3))
        # Intact inland vegetation
        image[int(h*0.4):, int(w*0.65):, 1] = rng.integers(100, 165, (int(h*0.6), int(w*0.35)))

    else:  # generic
        # Mixed scene
        image[:int(h*0.30), :int(w*0.35), 2] = rng.integers(130, 200, (int(h*0.30), int(w*0.35)))
        image[int(h*0.25):int(h*0.65), int(w*0.20):int(w*0.75)] = rng.integers(55, 120, (int(h*0.40), int(w*0.55), 3))
        image[int(h*0.50):int(h*0.58), :] = rng.integers(85, 130, (int(h*0.08), w, 3))
        image[int(h*0.60):, int(w*0.60):, 0] = rng.integers(130, 190, (int(h*0.40), int(w*0.40)))

    spectral_meta = simulate_multispectral_analysis(image)

    engine = get_engine()
    mask, severity_meta = engine.run(image, disaster_type=disaster_type)
    mask = smooth_mask(mask)
    overlay     = overlay_mask_on_image(image, mask, alpha=0.50)
    overlay_b64  = ndarray_to_base64_png(overlay)
    mask_b64     = ndarray_to_base64_png(mask_to_rgb(mask))
    legend_stats = generate_legend_stats(mask)

    bbox_data = REGIONS.get(region, REGIONS["generic"])
    bbox = {k: bbox_data[k] for k in ("min_lat", "max_lat", "min_lon", "max_lon")}
    geojson, priority_list = mask_to_geojson(
        mask, bbox=bbox, grid_size=4, disaster_type=disaster_type
    )
    report = build_rescue_priority_report(priority_list)

    elapsed = round(time.time() - t0, 2)

    return JSONResponse({
        "status":            "success",
        "source":            "synthetic_sample",
        "elapsed_seconds":   elapsed,
        "disaster_type":     disaster_type,
        "region":            region,
        "map_center":        bbox_data["center"],
        "severity":          severity_meta,
        "spectral_analysis": spectral_meta,
        "legend":            legend_stats,
        "overlay_image":     overlay_b64,
        "mask_image":        mask_b64,
        "geojson":           geojson,
        "rescue_report":     report,
    })
