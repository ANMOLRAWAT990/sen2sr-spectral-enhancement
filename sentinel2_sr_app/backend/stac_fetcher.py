"""
Live Sentinel-2 L2A STAC + COG windowed reader (Element84 Earth Search AWS).
Enforces <= 1.2 km bounding-box cap and handles PB >= 04.00 (-1000 offset) via STAC metadata.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

STAC_URL = "https://earth-search.aws.element84.com/v1"
MAX_BOX_KM = 1.25


def bbox_km(bbox: List[float]) -> Tuple[float, float]:
    """Returns approximate (width_km, height_km) for [west, south, east, north]."""
    w, s, e, n = bbox
    lat_mid = 0.5 * (s + n)
    h_km = abs(n - s) * 111.32
    w_km = abs(e - w) * 111.32 * max(0.1, math.cos(math.radians(lat_mid)))
    return w_km, h_km


def _build_datetime_range(start_date: Optional[str], end_date: Optional[str]) -> Optional[str]:
    if not start_date and not end_date:
        return None
    s = f"{start_date}T00:00:00Z" if start_date else ".."
    e = f"{end_date}T23:59:59Z" if end_date else ".."
    return f"{s}/{e}"


def list_stac_scenes(
    bbox: List[float],
    max_cloud: float = 35.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 25,
) -> List[Dict]:
    """Lists available Sentinel-2 L2A scenes over bbox sorted newest-first."""
    w_km, h_km = bbox_km(bbox)
    if w_km > MAX_BOX_KM or h_km > MAX_BOX_KM:
        raise ValueError(f"Viewport too large ({w_km:.2f} x {h_km:.2f} km). Zoom in to <= {MAX_BOX_KM} km.")

    client = Client.open(STAC_URL)
    kwargs = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
        "max_items": limit,
    }
    dt_range = _build_datetime_range(start_date, end_date)
    if dt_range:
        kwargs["datetime"] = dt_range

    search = client.search(**kwargs)
    scenes = []
    seen_dates = set()
    for item in search.items():
        nodata_pct = float(item.properties.get("s2:nodata_pixel_percentage") or 0.0)
        if nodata_pct >= 70.0:
            continue
        dt_str = item.properties.get("datetime", "")
        day = dt_str[:10]
        if day in seen_dates:
            continue
        seen_dates.add(day)
        scenes.append(
            {
                "scene_id": item.id,
                "datetime": dt_str,
                "cloud_cover": item.properties.get("eo:cloud_cover", None),
            }
        )
    return scenes


def fetch_stac_s2_window(
    bbox: List[float],
    max_cloud: float = 20.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    scene_id: Optional[str] = None,
) -> Dict:
    """
    Fetches a cloud-free Sentinel-2 L2A 4-band [B04, B03, B02, B08] window
    over bbox = [west, south, east, north] in EPSG:4326.
    """
    w_km, h_km = bbox_km(bbox)
    if w_km > MAX_BOX_KM or h_km > MAX_BOX_KM:
        raise ValueError(f"Viewport too large ({w_km:.2f} x {h_km:.2f} km). Zoom in to <= {MAX_BOX_KM} km.")

    client = Client.open(STAC_URL)
    if scene_id:
        search = client.search(collections=["sentinel-2-l2a"], ids=[scene_id], max_items=1)
    else:
        kwargs = {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "sortby": [{"field": "properties.datetime", "direction": "desc"}],
            "max_items": 8,
        }
        dt_range = _build_datetime_range(start_date, end_date)
        if dt_range:
            kwargs["datetime"] = dt_range
        search = client.search(**kwargs)
    items = list(search.items())
    if not items:
        raise ValueError(f"No Sentinel-2 L2A scene found with < {max_cloud}% cloud cover for this area.")

    band_keys = ["red", "green", "blue", "nir"]  # B04, B03, B02, B08 in Earth Search STAC
    for item in items:
        raw_bands, scales, offsets = [], [], []
        target_hw = None
        valid_tile = True
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            AWS_NO_SIGN_REQUEST="YES",
            GDAL_CACHEMAX="16",
            CPL_VSIL_CURL_CHUNK_SIZE="131072",
        ):
            for bk in band_keys:
                asset = item.assets[bk]
                href = asset.href
                raster_meta = (asset.extra_fields.get("raster:bands") or [{}])[0]
                scales.append(float(raster_meta.get("scale", 0.0001)))
                offsets.append(float(raster_meta.get("offset", 0.0)))

                with rasterio.open(href) as src:
                    with WarpedVRT(src, crs="EPSG:4326") as vrt:
                        win = from_bounds(*bbox, transform=vrt.transform)
                        if target_hw is None:
                            raw_arr = vrt.read(1, window=win).astype(np.float32)
                            target_hw = raw_arr.shape
                        else:
                            raw_arr = vrt.read(1, window=win, out_shape=target_hw).astype(np.float32)

                        if raw_arr.size == 0 or float(np.mean(raw_arr > 0.0)) < 0.95:
                            valid_tile = False
                            break
                        raw_bands.append(raw_arr)

        if not valid_tile or len(raw_bands) < 4:
            continue

        # Decide PB 04.00 (+1000 DN) offset consistently across ALL 4 bands using visible bands' 5th percentile
        vis_p5 = min(float(np.percentile(raw_bands[i], 5)) for i in range(3))
        apply_pb04_offset = vis_p5 >= 800.0

        bands = []
        for raw_arr, scale, offset in zip(raw_bands, scales, offsets):
            if apply_pb04_offset and offset != 0.0:
                arr = np.maximum(0.0, raw_arr * scale + offset)
            elif apply_pb04_offset and raw_arr.max() > 255.0:
                arr = np.maximum(0.0, raw_arr - 1000.0) / 10000.0
            elif raw_arr.max() > 2.0:
                arr = raw_arr * scale
            else:
                arr = raw_arr
            bands.append(np.clip(arr, 0.0, 1.0))

        cube = np.stack(bands, axis=0)
        if cube.shape[1] < 16 or cube.shape[2] < 16:
            continue

        return {
            "cube": cube,
            "scene_id": item.id,
            "datetime": item.properties.get("datetime", ""),
            "cloud_cover": item.properties.get("eo:cloud_cover", None),
            "bounds": [[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
        }

    raise ValueError("Found Sentinel-2 scenes, but they were nodata borders or too small for this box. Pan slightly and retry.")
