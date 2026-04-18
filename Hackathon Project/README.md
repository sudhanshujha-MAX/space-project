# SatelliteAI — Satellite Imagery-Based Disaster Damage Assessment System

A full-stack AI pipeline that ingests satellite imagery, runs semantic segmentation,
and produces an interactive rescue priority map with geo-tagged severity zones.

---

## Quick Start

```bash
# Windows
start.bat

# Linux / macOS
chmod +x start.sh && ./start.sh
```

Then open **http://localhost:8000** in your browser.

---

## Project Structure

```
project/
├── data/
│   ├── raw/                   # Satellite images (Sentinel-2/Landsat/PNG)
│   ├── processed/             # Tiled & normalized data
│   ├── labels/                # Segmentation masks (optional)
│   └── generate_sample.py     # Synthetic demo image generator
│
├── models/
│   ├── segmentation_model.py  # Lightweight UNet (PyTorch)
│   ├── inference.py           # Tiled inference engine
│   └── pretrained/            # Drop .pth weights here
│
├── backend/
│   ├── main.py                # FastAPI application
│   ├── routes/
│   │   ├── upload.py          # POST /api/upload
│   │   └── predict.py         # POST /api/predict, GET /api/sample
│   └── services/
│       ├── preprocessing.py   # Image loading & normalization
│       ├── geospatial.py      # GeoJSON generation & priority ranking
│       └── postprocessing.py  # Mask smoothing & overlay rendering
│
├── frontend/
│   ├── index.html             # Single-page dashboard
│   ├── style.css              # Dark-mode design system
│   └── app.js                 # Leaflet map, API calls, layer controls
│
├── utils/
│   ├── tiling.py              # 256×256 patch splitting/stitching
│   └── normalization.py       # Percentile, min-max, spectral indices
│
├── requirements.txt
├── start.bat                  # Windows launcher
└── start.sh                   # Linux/macOS launcher
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Serve frontend dashboard |
| `GET`  | `/api/health` | Health check |
| `POST` | `/api/upload` | Validate & receive satellite image |
| `POST` | `/api/predict` | Full ML pipeline → GeoJSON + overlay |
| `GET`  | `/api/sample` | Run demo on synthetic scene |
| `GET`  | `/api/docs` | Interactive API documentation |

---

## ML Pipeline

### Model: Lightweight UNet

- **Input**: 256×256 RGB (or multi-spectral) patches
- **Output**: 4-class segmentation mask
- **Classes**:
  - `0` = Background
  - `1` = Flood / Water (blue)
  - `2` = Damaged Buildings (red)
  - `3` = Road Blockage (orange)

### Pipeline Steps

1. **Ingest** → Load GeoTIFF/PNG/JPEG satellite image
2. **Preprocess** → Resize to ≤1024px, percentile normalize
3. **Tile** → Split into overlapping 256×256 patches (32px overlap)
4. **Infer** → UNet forward pass on each tile
5. **Stitch** → Weighted-average reassembly of tile predictions
6. **Smooth** → Morphological closing/opening on binary class masks
7. **Overlay** → Alpha-blend mask onto original image
8. **GeoJSON** → Grid zones with severity scoring
9. **Rank** → Priority list sorted by severity score

### Severity Score

```
severity = 0.35 × flood_pct + 0.45 × damage_pct + 0.20 × road_pct

HIGH   ≥ 60%  →  🔴
MEDIUM ≥ 30%  →  🟠
LOW    < 30%  →  🟢
```

---

## Using Real Satellite Data

### Sentinel-2 (ESA Copernicus)
1. Download from [Copernicus Open Access Hub](https://scihub.copernicus.eu)
2. Select Level-2A product (BOA reflectance)
3. Export RGB composite (B4, B3, B2) as GeoTIFF
4. Upload via the dashboard or place in `data/raw/`

### Landsat (USGS EarthExplorer)
1. Download from [USGS EarthExplorer](https://earthexplorer.usgs.gov)
2. Export natural color composite as GeoTIFF
3. Upload via the dashboard

### xBD Dataset (Pre-labelled disaster imagery)
1. Request access: [xview2.org](https://xview2.org)
2. Use pre/post disaster pairs for training
3. Convert labels to 4-class masks using `utils/` tools

---

## Training a Custom Model

Place your training data in `data/raw/` and `data/labels/`, then:

```python
from models.segmentation_model import build_model
import torch

model = build_model(n_channels=3, n_classes=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

# Training loop (implement in notebooks/)
# Save weights to models/pretrained/unet_disaster.pth
```

The backend auto-loads `models/pretrained/unet_disaster.pth` if present.
If not found, random weights are used (still demonstrates the full pipeline).

---

## UI Features

| Feature | Description |
|---------|-------------|
| **Upload Panel** | Drag-and-drop satellite image upload |
| **Region Presets** | Kerala (flood), Turkey (earthquake), Myanmar (cyclone) |
| **Map Modes** | Satellite / Street / Overlay toggle |
| **Layer Toggle** | Show/hide flood, damage, road layers independently |
| **Zone Popups** | Click any zone → severity score, damage breakdown, coordinates |
| **Priority Ranking** | 16-zone ranked rescue list with HIGH/MEDIUM/LOW badges |
| **Spectral Bar** | Water index, damage index, vegetation, luminance, inference time |
| **Export** | Download GeoJSON zones, segmentation mask PNG, priority report TXT |
| **Keyboard Shortcuts** | `D` = Run Demo, `U` = Upload Image |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI + Uvicorn |
| ML | PyTorch (UNet) |
| Geospatial | NumPy + SciPy (morphological ops) |
| Image Processing | Pillow + scikit-image |
| Frontend | Vanilla HTML/CSS/JS |
| Map | Leaflet.js + Esri satellite tiles |
| Visualization | Base64 PNG overlays + GeoJSON polygons |
