@echo off
echo.
echo  ╔══════════════════════════════════════════════════════════╗
echo  ║   SatelliteAI — Disaster Damage Assessment System       ║
echo  ║   Hackathon Edition                                      ║
echo  ╚══════════════════════════════════════════════════════════╝
echo.

REM ── Check Python ──────────────────────────────────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.9+
    pause
    exit /b 1
)

REM ── Install dependencies ───────────────────────────────────────────────────────
echo [1/4] Installing dependencies...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [WARN] Some packages may have failed. Continuing...
)

REM ── Generate sample data ───────────────────────────────────────────────────────
echo [2/4] Generating synthetic satellite sample...
python data\generate_sample.py

REM ── Launch backend ─────────────────────────────────────────────────────────────
echo [3/4] Starting FastAPI backend on http://localhost:8000 ...
echo       API docs: http://localhost:8000/api/docs
echo.
echo [4/4] Open your browser to: http://localhost:8000
echo       Press Ctrl+C to stop.
echo.
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
