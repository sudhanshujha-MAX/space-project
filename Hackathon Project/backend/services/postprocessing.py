"""
Postprocessing service: applies morphological smoothing to segmentation masks,
generates the color-coded RGB overlay, and encodes outputs as base64 PNG.

Updated: supports 5-class mask (0=bg, 1=flood, 2=damage, 3=road, 4=wildfire)
"""

import io
import base64
import numpy as np
from PIL import Image
import logging

logger = logging.getLogger(__name__)

NUM_CLASSES = 5

CLASS_COLORS = {
    0: (30,  30,  50),    # Background — dark navy
    1: (30,  144, 255),   # Flood — dodger blue
    2: (220, 50,  50),    # Structural Damage — red
    3: (255, 165, 0),     # Road Blockage — orange
    4: (239, 80,  30),    # Wildfire — fire red-orange
}

CLASS_NAMES_HEX = {
    0: "#1e1e32",
    1: "#1e90ff",
    2: "#dc3232",
    3: "#ffa500",
    4: "#ef501e",
}

CLASS_NAMES = {
    0: "Background",
    1: "Flood / Water",
    2: "Structural Damage",
    3: "Road Blockage",
    4: "Wildfire / Burn",
}


def smooth_mask(mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    """
    Apply morphological closing then opening to smooth class boundaries.
    Falls back silently if scipy is unavailable.
    """
    try:
        from scipy import ndimage
        for class_id in range(1, NUM_CLASSES):
            binary = (mask == class_id).astype(np.uint8)
            if binary.sum() == 0:
                continue
            binary = ndimage.binary_closing(binary, iterations=iterations).astype(np.uint8)
            binary = ndimage.binary_opening(binary, iterations=iterations).astype(np.uint8)
            # Only overwrite pixels that are currently background or this class
            mask = np.where(binary & ((mask == 0) | (mask == class_id)), class_id, mask)
    except Exception as e:
        logger.warning(f"Morphological smoothing skipped: {e}")
    return mask


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert a class-index mask (H,W) to an RGB image (H,W,3)."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in CLASS_COLORS.items():
        rgb[mask == class_id] = color
    return rgb


def overlay_mask_on_image(
    original: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.50,
) -> np.ndarray:
    """
    Blend the color-coded segmentation mask over the original satellite image.
    Non-background pixels are blended; background pixels show original image.
    """
    # Resize original to match mask dimensions
    orig_pil = Image.fromarray(original).resize(
        (mask.shape[1], mask.shape[0]), Image.LANCZOS
    )
    rgb_mask = mask_to_rgb(mask)
    orig_arr = np.array(orig_pil).astype(float)
    mask_arr = rgb_mask.astype(float)

    blended = orig_arr.copy()
    non_bg  = mask > 0
    blended[non_bg] = (1 - alpha) * orig_arr[non_bg] + alpha * mask_arr[non_bg]
    return np.clip(blended, 0, 255).astype(np.uint8)


def ndarray_to_base64_png(image: np.ndarray) -> str:
    """Encode a numpy RGB image as a base64 PNG data URI."""
    pil    = Image.fromarray(image.astype(np.uint8))
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def generate_legend_stats(mask: np.ndarray) -> list:
    """Return per-class pixel percentage stats for the UI legend."""
    total = mask.size
    stats = []
    for cid in range(NUM_CLASSES):
        pct = round(float(np.sum(mask == cid)) / total * 100, 1)
        stats.append({
            "class_id":   cid,
            "name":       CLASS_NAMES[cid],
            "color":      CLASS_NAMES_HEX[cid],
            "percentage": pct,
        })
    return stats
