#!/usr/bin/env bash
set -e

echo ""
echo "  ╔══════════════════════════════════════════════════════════╗"
echo "  ║   SatelliteAI — Disaster Damage Assessment System       ║"
echo "  ╚══════════════════════════════════════════════════════════╝"
echo ""

echo "[1/4] Installing dependencies..."
python -m pip install -r requirements.txt --quiet

echo "[2/4] Generating synthetic satellite sample..."
python data/generate_sample.py

echo "[3/4] Starting FastAPI backend on http://localhost:8000 ..."
echo "      API docs: http://localhost:8000/api/docs"
echo ""
echo "[4/4] Open your browser to: http://localhost:8000"
echo "      Press Ctrl+C to stop."
echo ""

python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
