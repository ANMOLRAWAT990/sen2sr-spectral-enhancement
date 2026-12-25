"""
FastAPI backend for Live Sentinel-2 Earth Explorer (Localhost + Render-ready).
"""

import os
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import SREngine, extract_zip_bounds, parse_copernicus_zip
from stac_fetcher import fetch_stac_s2_window, list_stac_scenes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
PRESETS_DIR = os.path.join(BASE_DIR, "presets")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB guard

extra_origins = [o.strip() for o in os.environ.get("FRONTEND_ORIGIN", "").split(",") if o.strip()]
app = FastAPI(title="Sentinel-2 4x Super-Resolution API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        *extra_origins,
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

engine = SREngine(WEIGHTS_DIR)

PRESET_META = [
    {"id": "graphic_era", "name": "Graphic Era University, Dehradun", "file": "Browser_images_new1.zip", "center": [30.2686, 77.9949]},
    {"id": "parade_ground", "name": "Parade Ground, Dehradun", "file": "Parade ground.zip", "center": [30.3242, 78.0437]},
    {"id": "jollygrant", "name": "Jolly Grant Airport, Dehradun", "file": "Jollygrant.zip", "center": [30.1897, 78.1803]},
    {"id": "delhi", "name": "Delhi Urban Sample", "file": "delhi_sample 1.zip", "center": [28.6139, 77.2090]},
]


class StacRequest(BaseModel):
    bbox: List[float]  # [west, south, east, north]
    max_cloud: float = 30.0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    scene_id: Optional[str] = None
    include_mamba: bool = False


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(engine.device),
        "loaded_models": list(engine.models.keys()),
        "mamba_ready": bool(engine.mamba_path),
    }


@app.get("/api/presets")
def list_presets():
    avail = []
    for p in PRESET_META:
        fp = os.path.join(PRESETS_DIR, p["file"])
        if os.path.exists(fp):
            avail.append(p)
    return {"presets": avail}


@app.post("/api/presets/{preset_id}")
def run_preset(preset_id: str, include_mamba: bool = False):
    meta = next((p for p in PRESET_META if p["id"] == preset_id), None)
    if meta is None:
        raise HTTPException(status_code=404, detail="Unknown preset ID")
    fp = os.path.join(PRESETS_DIR, meta["file"])
    if not os.path.exists(fp):
        raise HTTPException(status_code=404, detail=f"Preset file missing: {meta['file']}")
    with open(fp, "rb") as f:
        raw_bytes = f.read()
    cube = parse_copernicus_zip(raw_bytes)
    bounds = extract_zip_bounds(raw_bytes)
    res = engine.process_cube(cube, include_mamba=include_mamba, bounds=bounds)
    res["source"] = {
        "type": "preset",
        "id": preset_id,
        "name": meta["name"],
        "center": meta["center"],
        "bounds": bounds,
    }
    return res


@app.post("/api/enhance-zip")
async def enhance_zip(file: UploadFile = File(...), include_mamba: bool = False):
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a Copernicus Sentinel-2 .zip archive.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Zip exceeds 50 MB limit.")
    try:
        cube = parse_copernicus_zip(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    bounds = extract_zip_bounds(data)
    res = engine.process_cube(cube, include_mamba=include_mamba, bounds=bounds)
    res["source"] = {"type": "upload", "name": file.filename, "bounds": bounds}
    return res


@app.post("/api/stac/scenes")
def stac_scenes(req: StacRequest):
    if len(req.bbox) != 4:
        raise HTTPException(status_code=400, detail="bbox must be [west, south, east, north]")
    try:
        scenes = list_stac_scenes(
            req.bbox,
            max_cloud=req.max_cloud,
            start_date=req.start_date,
            end_date=req.end_date,
        )
        return {"scenes": scenes}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STAC search error: {e}")


@app.post("/api/stac/enhance")
def enhance_stac(req: StacRequest):
    if len(req.bbox) != 4:
        raise HTTPException(status_code=400, detail="bbox must be [west, south, east, north]")
    try:
        stac_data = fetch_stac_s2_window(
            req.bbox,
            max_cloud=req.max_cloud,
            start_date=req.start_date,
            end_date=req.end_date,
            scene_id=req.scene_id,
        )
        res = engine.process_cube(
            stac_data["cube"],
            include_mamba=req.include_mamba,
            bounds=stac_data["bounds"],
            lr6_np=stac_data.get("cube6"),
        )
        res["source"] = {
            "type": "stac",
            "scene_id": stac_data["scene_id"],
            "datetime": stac_data["datetime"],
            "cloud_cover": stac_data["cloud_cover"],
            "mt_unique_frames": stac_data.get("mt_unique_frames", 1),
            "bounds": stac_data["bounds"],
        }
        return res
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STAC fetch error: {e}")


@app.post("/api/stac/enhance-mamba")
def enhance_stac_mamba(req: StacRequest):
    if len(req.bbox) != 4:
        raise HTTPException(status_code=400, detail="bbox must be [west, south, east, north]")
    if not engine.mamba_path:
        raise HTTPException(status_code=503, detail="06c MambaSR requires local PyTorch backend + mambaSR_06c_phase1.pth.")
    try:
        stac_data = fetch_stac_s2_window(
            req.bbox,
            max_cloud=req.max_cloud,
            start_date=req.start_date,
            end_date=req.end_date,
            scene_id=req.scene_id,
        )
        entry = engine.run_mamba_only(stac_data["cube"])
        return {"key": "06c", "model": entry}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MambaSR STAC error: {e}")
