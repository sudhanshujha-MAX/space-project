"""
Normalization utilities for multi-spectral satellite imagery.
Handles Sentinel-2, Landsat, and generic GeoTIFF normalization.
"""

import numpy as np
from typing import Optional, Tuple


# Sentinel-2 typical reflectance range (Level-2A, BOA)
SENTINEL2_BAND_STATS = {
    "B2": (0, 3000),   # Blue
    "B3": (0, 3000),   # Green
    "B4": (0, 3000),   # Red
    "B8": (0, 5000),   # NIR
    "B11": (0, 5000),  # SWIR1
    "B12": (0, 5000),  # SWIR2
}


def percentile_normalize(image: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """
    Stretch image to [0, 1] using percentile clipping — robust against outliers.

    Args:
        image: (H, W, C) float or int array
        low: lower percentile cutoff
        high: upper percentile cutoff

    Returns:
        normalized image in float32 [0, 1]
    """
    image = image.astype(np.float32)
    result = np.zeros_like(image)
    if image.ndim == 2:
        p_low, p_high = np.percentile(image, [low, high])
        result = np.clip((image - p_low) / (p_high - p_low + 1e-8), 0, 1)
    else:
        for c in range(image.shape[2]):
            band = image[:, :, c]
            p_low, p_high = np.percentile(band, [low, high])
            result[:, :, c] = np.clip((band - p_low) / (p_high - p_low + 1e-8), 0, 1)
    return result.astype(np.float32)


def minmax_normalize(image: np.ndarray, 
                     data_min: Optional[float] = None, 
                     data_max: Optional[float] = None) -> np.ndarray:
    """
    Min-max normalization to [0, 1].
    """
    image = image.astype(np.float32)
    if data_min is None:
        data_min = image.min()
    if data_max is None:
        data_max = image.max()
    return np.clip((image - data_min) / (data_max - data_min + 1e-8), 0, 1).astype(np.float32)


def sentinel2_normalize(image: np.ndarray, quantization_value: int = 10000) -> np.ndarray:
    """
    Normalize Sentinel-2 Level-2A data (divide by 10000, clip to [0, 1]).
    """
    return np.clip(image.astype(np.float32) / quantization_value, 0, 1)


def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Vegetation Index.
    NDVI = (NIR - Red) / (NIR + Red)
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    return (nir - red) / (nir + red + 1e-8)


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Water Index — highlights water bodies / flooding.
    NDWI = (Green - NIR) / (Green + NIR)
    """
    green = green.astype(np.float32)
    nir = nir.astype(np.float32)
    return (green - nir) / (green + nir + 1e-8)


def compute_ndbi(swir: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Built-up Index — highlights urban / built-up areas.
    NDBI = (SWIR - NIR) / (SWIR + NIR)
    """
    swir = swir.astype(np.float32)
    nir = nir.astype(np.float32)
    return (swir - nir) / (swir + nir + 1e-8)


def prepare_model_input(image: np.ndarray, 
                        mean: Tuple = (0.485, 0.456, 0.406),
                        std: Tuple = (0.229, 0.224, 0.225)) -> np.ndarray:
    """
    Apply ImageNet-style mean/std normalization (used by pretrained backbones).
    Expects image in float32 [0, 1] with shape (H, W, C).
    Returns (C, H, W) for PyTorch.
    """
    image = image.astype(np.float32)
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)
    normalized = (image - mean_arr) / (std_arr + 1e-8)
    return np.transpose(normalized, (2, 0, 1))  # (C, H, W)
