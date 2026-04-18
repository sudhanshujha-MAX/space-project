"""
Preprocessing service: handles satellite image loading, band extraction,
normalization, and preparation for model inference.
"""

import io
import numpy as np
from PIL import Image, ImageFilter
import logging

logger = logging.getLogger(__name__)


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray:
    """
    Load an image from raw bytes (supports PNG, JPEG, TIFF).
    Returns numpy array (H, W, C) uint8.
    """
    img = Image.open(io.BytesIO(file_bytes))
    img = img.convert("RGB")
    return np.array(img)


def resize_image(image: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """
    Resize image to fit within max_size × max_size while preserving aspect ratio.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    scale = max_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    pil_img = Image.fromarray(image)
    pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
    return np.array(pil_img)


def apply_contrast_enhancement(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE-like contrast enhancement per channel."""
    from PIL import ImageEnhance
    pil = Image.fromarray(image)
    enhancer = ImageEnhance.Contrast(pil)
    enhanced = enhancer.enhance(1.5)
    return np.array(enhanced)


def preprocess_for_display(image: np.ndarray) -> np.ndarray:
    """
    Prepare satellite image for display overlay:
    - Resize to max 1024px
    - Apply slight contrast enhancement
    """
    image = resize_image(image, max_size=1024)
    image = apply_contrast_enhancement(image)
    return image


def simulate_multispectral_analysis(image: np.ndarray) -> dict:
    """
    Simulate spectral index computation from RGB.
    In production this would use actual NIR/SWIR bands.
    
    Returns dict with band statistics for the metadata panel.
    """
    r = image[:, :, 0].astype(float)
    g = image[:, :, 1].astype(float)
    b = image[:, :, 2].astype(float)

    # Proxy NDWI using blue/green ratio (water appears blue-green)
    ndwi_proxy = (b - r) / (b + r + 1e-8)
    water_pct = float(np.mean(ndwi_proxy > 0.1) * 100)

    # Proxy for dark/damaged areas (low luminance)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    damage_proxy = float(np.mean(luminance < 40) * 100)

    # Vegetation proxy (greenness)
    veg_proxy = float(np.mean((g > r) & (g > b)) * 100)

    return {
        "water_pct_proxy": round(water_pct, 2),
        "damage_proxy_pct": round(damage_proxy, 2),
        "vegetation_pct_proxy": round(veg_proxy, 2),
        "mean_luminance": round(float(np.mean(luminance)), 2),
        "image_dims": {"height": image.shape[0], "width": image.shape[1]},
    }
