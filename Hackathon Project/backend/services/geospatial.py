"""
Geospatial service: converts segmentation masks to GeoJSON,
generates geo-tagged severity zones per disaster type, and builds rescue priority list.

Fixes:
- Proper coordinate mapping (no encoding issues)
- Zone IDs that scale beyond 26 (Zone-A1, Zone-A2...)
- Disaster-type-aware severity weights (flood vs earthquake vs wildfire)
- Class counts include 'wildfire' class (4)
"""

import uuid
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


# ── Class definitions ──────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "Background",
    1: "Flood / Water",
    2: "Structural Damage",
    3: "Road Blockage",
    4: "Wildfire / Burn",
}

CLASS_COLORS_HEX = {
    0: "#1e1e32",
    1: "#1e90ff",
    2: "#dc2626",
    3: "#f97316",
    4: "#ef4444",
}

NUM_CLASSES = 5  # 0–4

# Default bounding box: Kerala, India
DEFAULT_BBOX = {
    "min_lat": 8.17,
    "max_lat": 12.79,
    "min_lon": 74.85,
    "max_lon": 77.37,
}

# ── Disaster-type severity weight profiles ────────────────────────────────────
DISASTER_WEIGHTS = {
    "flood": {
        "flood":    0.50,
        "damage":   0.30,
        "road":     0.15,
        "wildfire": 0.05,
    },
    "earthquake": {
        "flood":    0.10,
        "damage":   0.60,
        "road":     0.25,
        "wildfire": 0.05,
    },
    "wildfire": {
        "flood":    0.05,
        "damage":   0.25,
        "road":     0.20,
        "wildfire": 0.50,
    },
    "cyclone": {
        "flood":    0.40,
        "damage":   0.35,
        "road":     0.20,
        "wildfire": 0.05,
    },
    "generic": {
        "flood":    0.35,
        "damage":   0.45,
        "road":     0.15,
        "wildfire": 0.05,
    },
}

DISASTER_LABELS = {
    "flood":      "Flood",
    "earthquake": "Earthquake",
    "wildfire":   "Wildfire",
    "cyclone":    "Cyclone",
    "generic":    "Multi-Hazard",
}


def _zone_label(index: int) -> str:
    """
    Generate scalable zone labels: A, B, ..., Z, AA, AB, ...
    Works for any grid size up to 676 zones (26x26).
    """
    if index < 26:
        return chr(65 + index)
    first = chr(65 + (index // 26) - 1)
    second = chr(65 + (index % 26))
    return first + second


def _compute_zone_severity(counts: Dict[int, int], total: int,
                            weights: Dict[str, float]) -> float:
    """Compute weighted severity score [0–1] for a grid cell."""
    flood_r    = counts.get(1, 0) / max(total, 1)
    damage_r   = counts.get(2, 0) / max(total, 1)
    road_r     = counts.get(3, 0) / max(total, 1)
    wildfire_r = counts.get(4, 0) / max(total, 1)

    score = (
        weights["flood"]    * flood_r +
        weights["damage"]   * damage_r +
        weights["road"]     * road_r +
        weights["wildfire"] * wildfire_r
    )
    return min(score, 1.0)


def _generate_logistics_plan(feat_props: Dict) -> str:
    """Generate actionable rescue directives based on damage composition."""
    f_pct = feat_props["flood_pct"]
    d_pct = feat_props["damage_pct"]
    r_pct = feat_props["road_pct"]
    w_pct = feat_props["wildfire_pct"]
    dtype = feat_props["disaster_type"]
    score = feat_props["severity_score"]

    if score < 20:
        return "Area relatively clear. Ground routes viable. Dispatch standard emergency medical vehicles."

    directives = []
    
    # Analyze by primary blockers
    if w_pct > 25:
        directives.append("ACTIVE BURN ZONE. Deploy aerial retardant drops. Ground teams require full respiratory gear. Execute immediate perimeter evacuation.")
    elif w_pct > 10:
        directives.append("High fire risk. Establish firebreaks and stage ground suppression teams.")

    if f_pct > 30:
        directives.append("Severe flooding. Submerged hazards likely. Deploy shallow draft boats and pontoon rescue teams.")
    elif f_pct > 15:
        directives.append("Moderate flooding. High-clearance tactical vehicles required for ground access.")

    if r_pct > 25:
        directives.append("Ground access completely blocked. Dispatch heavy earth-moving equipment. Use HELICOPTER AIRLIFT for critical medevac.")
    elif r_pct > 10:
        directives.append("Roads partially blocked. Route clearance teams needed.")

    if d_pct > 30:
        directives.append("Massive structural failure. Deploy Urban Search and Rescue (USAR) with K9 units and thermal imaging.")
    elif d_pct > 15:
        directives.append("Structural damage detected. Stage triage centers away from unstable buildings.")

    if not directives:
        return "Proceed with caution. Multi-hazard environment. Stage rapid-response units at zone perimeter."

    return " ".join(directives)

def mask_to_geojson(
    mask: np.ndarray,
    bbox: Optional[Dict] = None,
    grid_size: int = 4, # ignored now, kept for backward compatibility
    disaster_type: str = "generic",
) -> Tuple[Dict, List[Dict]]:
    """
    Convert a segmentation mask to a GeoJSON FeatureCollection using a spread (polygon) system.
    
    Instead of an artificial grid, this creates organic boundary polygons around 
    areas of high, medium, and low danger.
    """
    import skimage.measure
    
    if bbox is None:
        bbox = DEFAULT_BBOX

    min_lat = float(bbox["min_lat"])
    max_lat = float(bbox["max_lat"])
    min_lon = float(bbox["min_lon"])
    max_lon = float(bbox["max_lon"])

    if min_lat > max_lat:
        min_lat, max_lat = max_lat, min_lat
    if min_lon > max_lon:
        min_lon, max_lon = max_lon, min_lon

    lat_range = max_lat - min_lat
    lon_range = max_lon - min_lon

    weights = DISASTER_WEIGHTS.get(disaster_type, DISASTER_WEIGHTS["generic"])
    h, w = mask.shape
    
    # 1. Create a downsampled severity map
    BLOCK_SIZE = 16
    hs, ws = h // BLOCK_SIZE, w // BLOCK_SIZE
    
    # Levels: 0=none, 1=LOW, 2=MEDIUM, 3=HIGH
    sev_map = np.zeros((hs, ws), dtype=np.uint8)
    
    # Also keep track of counts to aggregate for the final polygon
    block_counts = []
    
    for r in range(hs):
        row_counts = []
        for c in range(ws):
            y1, y2 = r * BLOCK_SIZE, (r + 1) * BLOCK_SIZE
            x1, x2 = c * BLOCK_SIZE, (c + 1) * BLOCK_SIZE
            cell = mask[y1:y2, x1:x2]
            
            counts = {i: int(np.sum(cell == i)) for i in range(NUM_CLASSES)}
            row_counts.append(counts)
            
            total = cell.size if cell.size > 0 else 1
            severity_raw = _compute_zone_severity(counts, total, weights)
            severity_pct = severity_raw * 100
            
            if severity_pct >= 60:
                sev_map[r, c] = 3 # HIGH
            elif severity_pct >= 30:
                sev_map[r, c] = 2 # MEDIUM
            elif severity_pct >= 5:
                sev_map[r, c] = 1 # LOW
        block_counts.append(row_counts)

    features = []
    zone_scores = []
    zone_counter = 1
    
    # 2. Extract contours for each severity level
    for level_val, sev_level, fill_color in [(3, "HIGH", "#dc2626"), (2, "MEDIUM", "#f97316"), (1, "LOW", "#1e90ff")]:
        binary_map = (sev_map == level_val).astype(np.uint8)
        contours = skimage.measure.find_contours(binary_map, 0.5)
        
        for contour in contours:
            # Skip very small polygons
            if len(contour) < 6:
                continue
                
            # Convert contour coordinates (r, c) to lat/lon
            polygon_coords = []
            poly_counts = {i: 0 for i in range(NUM_CLASSES)}
            total_poly_pixels = 0
            
            # Keep track of min/max for center calculation
            min_r, max_r = hs, 0
            min_c, max_c = ws, 0
            
            for pt in contour:
                # pt is [row, col] in the downsampled grid
                r, c = pt[0], pt[1]
                
                # Update bounds for aggregation
                min_r = min(min_r, int(r))
                max_r = max(max_r, int(r))
                min_c = min(min_c, int(c))
                max_c = max(max_c, int(c))
                
                # Normalize to 0-1
                nx = c / ws
                ny = r / hs
                
                # Convert to lat/lon
                lon = min_lon + (nx * lon_range)
                lat = max_lat - (ny * lat_range) # row 0 is max_lat
                polygon_coords.append([lon, lat])
                
            if len(polygon_coords) < 3:
                continue
                
            # Close the polygon
            polygon_coords.append(polygon_coords[0])
            
            # Aggregate stats for this polygon bounding box
            min_r = max(0, min_r)
            max_r = min(hs - 1, max_r)
            min_c = max(0, min_c)
            max_c = min(ws - 1, max_c)
            
            for rr in range(min_r, max_r + 1):
                for cc in range(min_c, max_c + 1):
                    # Only aggregate if the block actually belongs to this level
                    if sev_map[rr, cc] == level_val:
                        for i in range(NUM_CLASSES):
                            poly_counts[i] += block_counts[rr][cc][i]
                        total_poly_pixels += (BLOCK_SIZE * BLOCK_SIZE)
            
            if total_poly_pixels == 0:
                total_poly_pixels = 1
                
            dominant_class = max(poly_counts, key=poly_counts.get)
            
            # Calculate final severity for this specific polygon
            severity_raw  = _compute_zone_severity(poly_counts, total_poly_pixels, weights)
            severity_pct  = round(severity_raw * 100, 1)
            
            # Find center of polygon for coordinates
            center_lon = sum(pt[0] for pt in polygon_coords[:-1]) / (len(polygon_coords) - 1)
            center_lat = sum(pt[1] for pt in polygon_coords[:-1]) / (len(polygon_coords) - 1)
            coord_str = f"{center_lat:.4f}N, {center_lon:.4f}E"
            
            zone_id = f"DangerZone-{zone_counter}"
            zone_counter += 1
            
            flood_pct    = round(poly_counts[1] / total_poly_pixels * 100, 1)
            damage_pct   = round(poly_counts[2] / total_poly_pixels * 100, 1)
            road_pct     = round(poly_counts[3] / total_poly_pixels * 100, 1)
            wildfire_pct = round(poly_counts[4] / total_poly_pixels * 100, 1)
            
            feature = {
                "type": "Feature",
                "id": str(uuid.uuid4()),
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [polygon_coords]
                },
                "properties": {
                    "zone_id":        zone_id,
                    "severity_score": severity_pct,
                    "severity_level": sev_level,
                    "fill_color":     fill_color,
                    "dominant_class": CLASS_NAMES[dominant_class],
                    "disaster_type":  disaster_type,
                    "disaster_label": DISASTER_LABELS.get(disaster_type, "Multi-Hazard"),
                    "flood_pct":      flood_pct,
                    "damage_pct":     damage_pct,
                    "road_pct":       road_pct,
                    "wildfire_pct":   wildfire_pct,
                    "center_lat":     center_lat,
                    "center_lon":     center_lon,
                    "coordinates":    coord_str,
                }
            }
            feature["properties"]["rescue_directive"] = _generate_logistics_plan(feature["properties"])
            features.append(feature)
            zone_scores.append((zone_id, severity_pct, sev_level, feature))

    # ── Sort by severity desc → assign rescue priority ─────────────────────────
    zone_scores.sort(key=lambda x: x[1], reverse=True)
    priority_list = []
    for rank, (zone_id, score, level, feat) in enumerate(zone_scores, start=1):
        feat["properties"]["rescue_priority"] = rank
        priority_list.append({
            "rank":           rank,
            "zone_id":        zone_id,
            "severity_score": score,
            "severity_level": level,
            "coordinates":    feat["properties"]["coordinates"],
            "dominant_class": feat["properties"]["dominant_class"],
            "disaster_type":  feat["properties"]["disaster_type"],
            "flood_pct":      feat["properties"]["flood_pct"],
            "damage_pct":     feat["properties"]["damage_pct"],
            "road_pct":       feat["properties"]["road_pct"],
            "wildfire_pct":   feat["properties"]["wildfire_pct"],
            "rescue_directive": feat["properties"]["rescue_directive"],
        })

    geojson = {
        "type": "FeatureCollection",
        "features": [f for _, _, _, f in zone_scores],
        "metadata": {
            "disaster_type":  disaster_type,
            "disaster_label": DISASTER_LABELS.get(disaster_type, "Multi-Hazard"),
            "grid_size":      grid_size,
            "total_zones":    len(features),
            "bbox": {
                "min_lat": min_lat, "max_lat": max_lat,
                "min_lon": min_lon, "max_lon": max_lon,
            },
        },
    }
    return geojson, priority_list


def build_rescue_priority_report(priority_list: List[Dict]) -> Dict:
    """Build a structured rescue priority report from the ranked zone list."""
    high   = [z for z in priority_list if z["severity_level"] == "HIGH"]
    medium = [z for z in priority_list if z["severity_level"] == "MEDIUM"]
    low    = [z for z in priority_list if z["severity_level"] == "LOW"]

    disaster_type  = priority_list[0]["disaster_type"]  if priority_list else "generic"
    disaster_label = DISASTER_LABELS.get(disaster_type, "Multi-Hazard")

    return {
        "total_zones":            len(priority_list),
        "high_priority_count":    len(high),
        "medium_priority_count":  len(medium),
        "low_priority_count":     len(low),
        "disaster_type":          disaster_type,
        "disaster_label":         disaster_label,
        "top_3_zones":            priority_list[:3],
        "full_ranking":           priority_list,
    }
