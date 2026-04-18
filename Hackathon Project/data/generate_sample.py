"""
Generate a synthetic satellite image for testing without real data.
Creates a 512×512 PNG that simulates:
  - A water/flood region (top-left, bluish)
  - A damaged urban area (center, gray-brown)
  - Vegetation (bottom-right, greenish)
  - Road blockage strip (horizontal band)
"""

import numpy as np
from PIL import Image, ImageFilter, ImageDraw
import os

def generate_synthetic_satellite(output_path: str = "data/raw/sample_scene.png",
                                  size: int = 512) -> str:
    rng = np.random.default_rng(2024)
    h = w = size
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # ── Background: dry scrubland (tan/ochre) ─────────────────────────────
    img[:, :] = [120, 105, 85]
    noise = rng.integers(-15, 15, (h, w, 3))
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)

    # ── Water/Flood region (top-left quadrant) ─────────────────────────────
    fw = int(w * 0.40)
    fh = int(h * 0.38)
    flood_base = rng.integers(20, 60, (fh, fw, 3))
    flood_base[:, :, 2] = rng.integers(140, 200, (fh, fw))   # strong blue
    flood_base[:, :, 1] = rng.integers(80, 130, (fh, fw))    # some green (turbid)
    img[:fh, :fw] = flood_base

    # Add ripple texture
    for i in range(0, fh, 12):
        img[i:i+2, :fw, 2] = np.clip(img[i:i+2, :fw, 2].astype(int) + 25, 0, 255)

    # ── Damaged buildings (center) ─────────────────────────────────────────
    dr, dc = int(h * 0.28), int(w * 0.22)
    dh, dw = int(h * 0.40), int(w * 0.48)
    urban = rng.integers(60, 130, (dh, dw, 3))
    # Add building-like dark patches
    for _ in range(35):
        by = rng.integers(0, dh - 15)
        bx = rng.integers(0, dw - 15)
        bsize_y = rng.integers(8, 20)
        bsize_x = rng.integers(10, 28)
        brightness = rng.integers(25, 80)
        urban[by:by+bsize_y, bx:bx+bsize_x] = brightness
    # Add rubble (red-brown tint)
    rubble_mask = rng.random((dh, dw)) > 0.75
    urban[rubble_mask, 0] = np.clip(urban[rubble_mask, 0].astype(int) + 50, 0, 255)
    urban[rubble_mask, 1] = np.clip(urban[rubble_mask, 1].astype(int) - 20, 0, 255)
    img[dr:dr+dh, dc:dc+dw] = urban

    # ── Vegetation (bottom-right) ──────────────────────────────────────────
    vr, vc = int(h * 0.60), int(w * 0.55)
    vh, vw_ = h - vr, w - vc
    veg = rng.integers(30, 90, (vh, vw_, 3))
    veg[:, :, 1] = rng.integers(100, 165, (vh, vw_))   # strong green
    veg[:, :, 0] = rng.integers(20, 60, (vh, vw_))
    img[vr:, vc:] = veg

    # ── Road blockage band (horizontal) ───────────────────────────────────
    road_y = int(h * 0.52)
    road_h = int(h * 0.05)
    road = rng.integers(90, 140, (road_h, w, 3))
    # Add debris patches
    for _ in range(12):
        dx = rng.integers(0, w - 30)
        dw2 = rng.integers(15, 40)
        road[:, dx:dx+dw2, 0] = rng.integers(140, 180, (road_h, min(dw2, w-dx)))
    img[road_y:road_y+road_h, :] = road

    # ── Apply slight Gaussian blur for realism ─────────────────────────────
    pil = Image.fromarray(img)
    pil = pil.filter(ImageFilter.GaussianBlur(radius=1.2))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pil.save(output_path)
    print(f"[OK] Synthetic satellite image saved: {output_path}  ({size}x{size}px)")
    return output_path


if __name__ == "__main__":
    generate_synthetic_satellite()
