# Sentinel-2 4× Live Earth Explorer (`10 m → 2.5 m`)

Interactive **React (Vite + MapLibre GL 3D Globe)** + **FastAPI (`ResidualSR` 04c / 04d / 04f)** web application for live Copernicus Sentinel-2 L2A `4×` multispectral super-resolution (`10 m → 2.5 m`).

---

## Features
- **3D Earth Globe (MapLibre GL v5):** Toggle between **Sentinel-2 10m Globe** (`s2cloudless`) and **High-Res Satellite** (`Esri World Imagery`) with optional road/place labels and Google-Maps-style Nominatim search.
- **Copernicus-Style 5-Day STAC Pass Selector:** Automatically lists recent cloud-filtered Sentinel-2 L2A passes (`earth-search.aws.element84.com/v1`) for the centered `~1 km × 1 km` target box using `rasterio` + `WarpedVRT` COG windowed streaming and PB `04.00+` (`-1000` DN offset) calibration.
- **Multi-Model & `α` Crossfade Comparison:** Switch instantaneously inside the `1 km` box or **Before/After Swipe** between:
  - `Normal (10m)` native bicubic baseline
  - `04c (Spectral)` — maximum spectral fidelity
  - `04d (Balanced)` — perceptual + spectral balance
  - `04f (Sharpest)` — `RaGAN + FFT` high-frequency edge sharpness
  - `α Crossfade` — continuous client-side blend (`04c ↔ 04f`)
  - `High-Res Ref` — synchronous `Esri World Imagery` crop inside the target box
- **Multispectral & Quantitative Views:** True-Color **RGB**, **False-Color NIR**, native 10m **NDVI Heatmap**, **Residual Diff Map**, live **LR-Consistency L1 / SAM (°) / HF Ratio / Latency**, and **2.5m PNG export**.
- **Offline Indian Presets & `.zip` GeoTIFF Upload:** Precomputed presets (`graphic_era`, `parade_ground`, `jollygrant`, `delhi`) work with zero backend, and `/api/enhance-zip` supports custom Copernicus Browser `.zip` exports with automatic WGS84 GeoTIFF bounds extraction.

---

## 1. Localhost Quickstart

### Start Backend (`http://127.0.0.1:8000`)
```powershell
cd sentinel2_sr_app/backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### Start Frontend (`http://localhost:5173`)
```powershell
cd sentinel2_sr_app/frontend
npm install
npm run dev
```

---

## 2. Cloud Deployment (Render + Vercel)

### Backend on Render (`sentinel2_sr_app/backend`)
Configured via `backend/render.yaml`:
- **Root Directory:** `sentinel2_sr_app/backend`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Environment Variable:** `FRONTEND_ORIGIN=https://<your-vercel-domain>.vercel.app`
- **Note:** PyTorch + `rasterio` (GDAL) + 3 models exceed Render Free's `512 MB` RAM limit; use Render **Standard (`2 GB` RAM)** or a **Hugging Face Spaces Docker (`16 GB` RAM free)** instance.

### Frontend on Vercel (`sentinel2_sr_app/frontend`)
Configured via `frontend/vercel.json`:
- **Root Directory:** `sentinel2_sr_app/frontend`
- **Framework Preset:** `Vite` (`npm run build` → `dist`)
- **Environment Variable:** `VITE_API_BASE=https://<your-backend-url>` (no trailing slash)
