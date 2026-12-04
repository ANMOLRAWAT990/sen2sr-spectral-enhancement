# Sentinel-2 4x Live Earth Explorer (Localhost Prototype)

Self-contained React (Vite + Leaflet) + FastAPI (`ResidualSR` 04c / 04d / 04f) web app.

## 1. Start Backend (FastAPI on `http://127.0.0.1:8000`)
```powershell
cd sentinel2_sr_app/backend
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

## 2. Start Frontend (React + Vite on `http://localhost:5173`)
```powershell
cd sentinel2_sr_app/frontend
npm run dev
```

## Features Included
- **Offline Indian Presets** (Graphic Era, Parade Ground, Jollygrant, Delhi) pre-rendered in `frontend/public/presets/` (works with zero backend & zero Wi-Fi).
- **Copernicus `.zip` Upload** (`/api/enhance-zip`) with L2A PB 04.00+ (`-1000` offset) calibration & `64×64` Hann-window tiling.
- **Live Earth Map (STAC + COG)** (`/api/stac/enhance`) with `≤ 1.25 km` box guard and `EPSG:4326` `ImageOverlay`.
- **Client-Side `α` Crossfade (`04c ↔ 04f`)**, **Before/After Swipe Slider**, **RGB / False-Color NIR / Native 10m NDVI / Diff Map**, and honest input-consistency metrics.
