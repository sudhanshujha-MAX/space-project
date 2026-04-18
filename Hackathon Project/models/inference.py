"""
Inference engine: runs the UNet on a satellite image and returns
a full-resolution segmentation mask using tiled inference.

Key fix: when no pretrained weights are available (demo mode), we use
a deterministic rule-based segmentation based on spectral proxies instead
of random UNet outputs — giving realistic, spatially coherent results.

Classes:
  0 = Background
  1 = Flood / Water
  2 = Structural Damage
  3 = Road Blockage
  4 = Wildfire / Burn
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Tuple, Optional

from models.segmentation_model import UNet, build_model
from utils.tiling import tile_image, stitch_tiles
from utils.normalization import percentile_normalize, prepare_model_input


# ── Class definitions ──────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "Background",
    1: "Flood / Water",
    2: "Structural Damage",
    3: "Road Blockage",
    4: "Wildfire / Burn",
}

CLASS_COLORS = {
    0: (30, 30, 50),      # Dark navy
    1: (30, 144, 255),    # Dodger blue — flood
    2: (220, 50, 50),     # Red — structural damage
    3: (255, 165, 0),     # Orange — road blockage
    4: (239, 80, 30),     # Fire orange-red — wildfire
}

SEVERITY_WEIGHTS = {
    "flood":    {"flood": 0.50, "damage": 0.30, "road": 0.15, "wildfire": 0.05},
    "earthquake": {"flood": 0.10, "damage": 0.60, "road": 0.25, "wildfire": 0.05},
    "wildfire": {"flood": 0.05, "damage": 0.25, "road": 0.20, "wildfire": 0.50},
    "cyclone":  {"flood": 0.40, "damage": 0.35, "road": 0.20, "wildfire": 0.05},
    "generic":  {"flood": 0.35, "damage": 0.45, "road": 0.15, "wildfire": 0.05},
}

TILE_SIZE  = 256
OVERLAP    = 32
NUM_CLASSES = 5


# ── Rule-based spectral segmentation (demo mode) ───────────────────────────────
def _spectral_segmentation(image: np.ndarray, disaster_type: str = "generic") -> np.ndarray:
    """
    Produce a spatially coherent, visually meaningful segmentation mask
    from RGB image using spectral proxies — used when no model weights exist.

    This gives far better results than random UNet outputs.
    """
    img = image.astype(np.float32)
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    eps = 1e-6

    # Normalise to [0,1]
    r_n = r / 255.0
    g_n = g / 255.0
    b_n = b / 255.0

    luminance = 0.299 * r_n + 0.587 * g_n + 0.114 * b_n

    # ── Spectral indices (RGB proxies) ─────────────────────────────────────────
    # Water/flood: high blue, low red, low-mid green
    ndwi_proxy = (b_n - r_n) / (b_n + r_n + eps)

    # Vegetation: high green relative to red and blue
    ndvi_proxy = (g_n - r_n) / (g_n + r_n + eps)

    # Burn scar / wildfire: high red-green, low blue, dark (post-fire) OR bright orange/red
    burn_proxy = ((r_n - b_n) / (r_n + b_n + eps)) * (1 - g_n)

    # Bare soil / rubble (damage): medium luminance, low saturation
    sat = np.max(img / 255.0, axis=2) - np.min(img / 255.0, axis=2)
    damage_proxy = (1 - sat) * luminance  # low-sat, moderate brightness = concrete/rubble

    # Road / asphalt: uniform dark-grey (all channels similar and low-mid)
    grey_diff = (np.abs(r_n - g_n) + np.abs(g_n - b_n) + np.abs(r_n - b_n)) / 3
    road_proxy = (1 - grey_diff) * (1 - luminance)  # uniform AND dark

    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)  # default: background

    # ── Disaster-type tuned thresholds ────────────────────────────────────────
    # Extra water heuristic: strong blue channel dominance (catches synthetic images)
    obvious_water = (b_n > 0.50) & (b_n > r_n + 0.08) & (b_n > g_n - 0.05)

    if disaster_type == "flood":
        mask[ndwi_proxy > 0.08] = 1                    # NDWI water
        mask[obvious_water] = 1                         # absolute blue heuristic
        # Damaged structures: dark, non-water, low vegetation
        mask[(luminance < 0.38) & (mask == 0) & (ndvi_proxy < 0.08)] = 2
        mask[(road_proxy > 0.22) & (mask == 0)] = 3    # road blockage
        mask[(ndvi_proxy > 0.22) & (mask != 1)] = 0    # healthy vegetation → bg

    elif disaster_type == "earthquake":
        mask[(damage_proxy > 0.18) & (ndwi_proxy <= 0.10)] = 2   # rubble
        mask[(road_proxy > 0.18) & (mask == 0)] = 3               # roads
        mask[ndwi_proxy > 0.12] = 1                                # water
        mask[obvious_water & (mask == 0)] = 1
        mask[(ndvi_proxy > 0.25) & (mask != 1)] = 0                # vegetation → bg

    elif disaster_type == "wildfire":
        mask[burn_proxy > 0.15] = 4                                # burn scar
        # Dark, reddish areas = char
        mask[(r_n > g_n + 0.05) & (b_n < 0.20) & (luminance < 0.35) & (mask == 0)] = 4
        mask[(road_proxy > 0.22) & (mask == 0)] = 3               # roads
        mask[ndwi_proxy > 0.12] = 1                                # water
        mask[obvious_water & (mask == 0)] = 1
        mask[(ndvi_proxy > 0.28) & (mask == 0)] = 0                # intact veg

    elif disaster_type == "cyclone":
        mask[ndwi_proxy > 0.08] = 1                                # flooding
        mask[obvious_water & (mask == 0)] = 1
        mask[(luminance < 0.35) & (mask == 0) & (ndvi_proxy < 0.05)] = 2  # damage
        mask[(road_proxy > 0.18) & (mask == 0)] = 3               # roads

    else:  # generic
        mask[ndwi_proxy > 0.10] = 1
        mask[obvious_water & (mask == 0)] = 1
        mask[(damage_proxy > 0.22) & (mask == 0)] = 2
        mask[(road_proxy > 0.20) & (mask == 0)] = 3
        mask[(burn_proxy > 0.18) & (mask == 0)] = 4

    return mask.astype(np.uint8)


class DisasterInferenceEngine:
    """
    Full inference pipeline:
      1. Load & preprocess image
      2. Route to UNet (if weights available) or spectral segmentation (demo mode)
      3. Compute per-tile predictions, stitch together
      4. Return mask + severity metadata
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = device
        self.has_weights = False

        try:
            self.model = build_model(n_channels=3, n_classes=NUM_CLASSES, device=device)
            if model_path and os.path.exists(model_path):
                state = torch.load(model_path, map_location=device, weights_only=True)
                self.model.load_state_dict(state)
                self.has_weights = True
                print(f"[Inference] Loaded weights from {model_path}")
            else:
                print("[Inference] No pretrained weights found — using spectral segmentation (demo mode).")
            self.model.eval()
        except Exception as e:
            print(f"[Inference] Model init warning: {e} — using spectral mode.")
            self.model = None

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to float32 [0,1] with exactly 3 channels."""
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] > 3:
            image = image[:, :, :3]
        elif image.shape[2] < 3:
            pad = np.stack([image[:, :, 0]] * (3 - image.shape[2]), axis=-1)
            image = np.concatenate([image, pad], axis=-1)
        return percentile_normalize(image)

    @torch.no_grad()
    def _predict_tile_model(self, tile: np.ndarray) -> np.ndarray:
        """Run UNet on a single 256×256 tile."""
        inp    = prepare_model_input(tile)
        tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=1)
        pred   = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        return pred

    def run(self, image: np.ndarray,
            disaster_type: str = "generic") -> Tuple[np.ndarray, dict]:
        """
        Full inference on a full-resolution image.

        Returns:
            mask:     (H, W) uint8 segmentation mask
            metadata: dict with per-class pixel counts and severity score
        """
        h, w = image.shape[:2]

        if self.has_weights and self.model is not None:
            # ── UNet tiled inference ───────────────────────────────────────────
            norm_image = self.preprocess(image)
            tiles, positions = tile_image(norm_image, tile_size=TILE_SIZE, overlap=OVERLAP)
            pred_tiles = [self._predict_tile_model(t) for t in tiles]
            mask = stitch_tiles(pred_tiles, positions, (h, w), num_classes=NUM_CLASSES)
        else:
            # ── Spectral rule-based segmentation ──────────────────────────────
            mask = _spectral_segmentation(image, disaster_type=disaster_type)

        metadata = self._compute_severity(mask, h, w, disaster_type)
        return mask, metadata

    def _compute_severity(self, mask: np.ndarray, h: int, w: int,
                           disaster_type: str = "generic") -> dict:
        total  = h * w
        counts = {i: int(np.sum(mask == i)) for i in range(NUM_CLASSES)}
        pcts   = {CLASS_NAMES[i]: round(counts[i] / total * 100, 2) for i in range(NUM_CLASSES)}

        weights = SEVERITY_WEIGHTS.get(disaster_type, SEVERITY_WEIGHTS["generic"])
        flood_r    = counts[1] / total
        damage_r   = counts[2] / total
        road_r     = counts[3] / total
        wildfire_r = counts[4] / total

        severity_score = (
            weights["flood"]    * flood_r +
            weights["damage"]   * damage_r +
            weights["road"]     * road_r +
            weights["wildfire"] * wildfire_r
        )
        severity_score = round(min(severity_score * 100, 100), 1)

        if severity_score >= 60:
            level = "HIGH";   color = "#dc2626"
        elif severity_score >= 30:
            level = "MEDIUM"; color = "#f97316"
        else:
            level = "LOW";    color = "#16a34a"

        return {
            "severity_score":    severity_score,
            "severity_level":    level,
            "severity_color":    color,
            "disaster_type":     disaster_type,
            "class_percentages": pcts,
            "pixel_counts":      {CLASS_NAMES[i]: counts[i] for i in range(NUM_CLASSES)},
            "image_size":        {"height": h, "width": w},
        }

    def mask_to_rgb(self, mask: np.ndarray) -> np.ndarray:
        """Convert class mask to RGB visualization image."""
        rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for class_id, color in CLASS_COLORS.items():
            rgb[mask == class_id] = color
        return rgb


# ── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    engine = DisasterInferenceEngine()
    for dt in ["flood", "earthquake", "wildfire"]:
        mask, meta = engine.run(test_img, disaster_type=dt)
        print(f"{dt}: severity={meta['severity_score']}% ({meta['severity_level']})")
        print(f"  classes: {meta['class_percentages']}")
