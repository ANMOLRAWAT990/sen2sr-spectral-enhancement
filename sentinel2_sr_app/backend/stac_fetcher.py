"""
Live Sentinel-2 L2A STAC + COG windowed reader (Element84 Earth Search AWS).
Enforces <= 1.2 km bounding-box cap and handles PB >= 04.00 (-1000 offset) via STAC metadata.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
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


def _read_item_window(
    item,
    bbox: List[float],
    band_keys: List[str],
    target_hw: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """Reads and calibrates [B04, B03, B02, B08] over bbox for one STAC item."""
    raw_bands, scales, offsets = [], [], []
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        AWS_NO_SIGN_REQUEST="YES",
        GDAL_CACHEMAX=16,
        CPL_VSIL_CURL_CHUNK_SIZE="131072",
    ):
        for bk in band_keys:
            asset = item.assets[bk]
            raster_meta = (asset.extra_fields.get("raster:bands") or [{}])[0]
            scales.append(float(raster_meta.get("scale", 0.0001)))
            offsets.append(float(raster_meta.get("offset", 0.0)))

            with rasterio.open(asset.href) as src:
                with WarpedVRT(src, crs="EPSG:4326", resampling=Resampling.bilinear) as vrt:
                    win = from_bounds(*bbox, transform=vrt.transform)
                    if target_hw is None:
                        raw_arr = vrt.read(1, window=win).astype(np.float32)
                        target_hw = raw_arr.shape
                    else:
                        raw_arr = vrt.read(1, window=win, out_shape=target_hw).astype(np.float32)

                    if raw_arr.size == 0 or float(np.mean(raw_arr > 0.0)) < 0.95:
                        return None
                    raw_bands.append(raw_arr)

    if len(raw_bands) < 4:
        return None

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
        return None
    return cube


def _edge_mag(cube_rgb: np.ndarray) -> np.ndarray:
    lum = cube_rgb.mean(axis=0)
    gx = np.diff(lum, axis=1, prepend=lum[:, :1])
    gy = np.diff(lum, axis=0, prepend=lum[:1, :])
    return np.hypot(gx, gy)


def _subpix_shift_lr(target_e: np.ndarray, moving_e: np.ndarray, max_s: int = 4, upsample: int = 40) -> Tuple[float, float]:
    h, w = target_e.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    a = (target_e - target_e.mean()) * win
    b = (moving_e - moving_e.mean()) * win
    prod = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    cc = np.fft.fftshift(np.fft.irfft2(prod, s=(h, w)))
    cy, cx = h // 2, w // 2
    ms_y, ms_x = min(max_s, cy - 1), min(max_s, cx - 1)
    if ms_y < 1 or ms_x < 1:
        return 0.0, 0.0
    sub = cc[cy - ms_y : cy + ms_y + 1, cx - ms_x : cx + ms_x + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    dy0, dx0 = iy - ms_y, ix - ms_x
    r = 1.1
    m = int(round(2 * r * upsample)) + 1
    offs_y = np.linspace(dy0 - r, dy0 + r, m)
    offs_x = np.linspace(dx0 - r, dx0 + r, m)
    ky, kx = np.fft.fftfreq(h), np.fft.rfftfreq(w)
    w_r = np.ones_like(kx) * 2.0
    w_r[0] = 1.0
    if w % 2 == 0:
        w_r[-1] = 1.0
    loc = np.real(
        np.exp(2j * math.pi * np.outer(offs_y, ky))
        @ (prod * w_r[None, :])
        @ np.exp(2j * math.pi * np.outer(kx, offs_x))
    )
    ry, rx = np.unravel_index(np.argmax(loc), loc.shape)
    return float(offs_y[ry]), float(offs_x[rx])


def _fourier_shift_cube(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    if abs(dy) < 0.015 and abs(dx) < 0.015:
        return arr
    pad = 12
    _, h, w = arr.shape
    ap = np.pad(arr, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    hp, wp = ap.shape[1], ap.shape[2]
    ky = np.fft.fftfreq(hp)[:, None]
    kx = np.fft.rfftfreq(wp)[None, :]
    ramp = np.exp(-2j * math.pi * (ky * dy + kx * dx))
    out = np.fft.irfft2(np.fft.rfft2(ap, axes=(1, 2)) * ramp[None], s=(hp, wp), axes=(1, 2))
    return np.clip(out[:, pad : pad + h, pad : pad + w], 0.0, 1.0).astype(np.float32)


def _is_locally_cloud_free(cube: np.ndarray) -> bool:
    """Rejects local 1 km boxes with bright cloud pixels (visible p95 >= 0.42)."""
    return float(np.percentile(cube[:3], 95)) < 0.42


def fetch_stac_s2_window(
    bbox: List[float],
    max_cloud: float = 20.0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    scene_id: Optional[str] = None,
    k_frames: int = 6,
) -> Dict:
    """
    Fetches a cloud-free Sentinel-2 L2A anchor [B04, B03, B02, B08] window AND up to
    k_frames (6) distinct-date locally cloud-free revisits for Multi-Temporal SR.
    """
    w_km, h_km = bbox_km(bbox)
    if w_km > MAX_BOX_KM or h_km > MAX_BOX_KM:
        raise ValueError(f"Viewport too large ({w_km:.2f} x {h_km:.2f} km). Zoom in to <= {MAX_BOX_KM} km.")

    client = Client.open(STAC_URL)
    band_keys = ["red", "green", "blue", "nir"]  # B04, B03, B02, B08 in Earth Search STAC

    # Always also query low-cloud recent pool so Multi-Temporal gets ~0% cloud helper frames
    pool_kwargs = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "query": {"eo:cloud_cover": {"lt": max(max_cloud, 15.0)}},
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
        "max_items": 30,
    }
    dt_range = _build_datetime_range(start_date, end_date)
    if dt_range:
        pool_kwargs["datetime"] = dt_range

    if scene_id:
        anchor_items = list(client.search(collections=["sentinel-2-l2a"], ids=[scene_id], max_items=1).items())
        pool_items = list(client.search(**pool_kwargs).items())
        items = anchor_items + [it for it in pool_items if it.id != scene_id]
    else:
        items = list(client.search(**pool_kwargs).items())
        # Prefer lowest cloud cover first when auto-selecting anchor, keeping newest tie-break
        items.sort(key=lambda it: (round(float(it.properties.get("eo:cloud_cover") or 99.0), 1), it.properties.get("datetime", "")))

    if not items:
        raise ValueError(f"No Sentinel-2 L2A scene found with < {max_cloud}% cloud cover for this area.")

    anchor_item, anchor_cube = None, None
    for item in items:
        c = _read_item_window(item, bbox, band_keys)
        if c is not None and (scene_id or _is_locally_cloud_free(c)):
            anchor_item, anchor_cube = item, c
            break
    if anchor_cube is None:
        # Fallback without local cloud check if all candidates had bright roofs
        for item in items:
            c = _read_item_window(item, bbox, band_keys)
            if c is not None:
                anchor_item, anchor_cube = item, c
                break
    if anchor_cube is None:
        raise ValueError("Found Sentinel-2 scenes, but they were nodata borders or too small for this box. Pan slightly and retry.")

    target_hw = (anchor_cube.shape[1], anchor_cube.shape[2])
    anchor_day = anchor_item.properties.get("datetime", "")[:10]

    # Collect up to k_frames - 1 distinct-date locally cloud-free helper frames (lowest cloud first)
    helper_cands = [
        it for it in items
        if it.id != anchor_item.id and it.properties.get("datetime", "")[:10] != anchor_day
    ]
    helper_cands.sort(key=lambda it: float(it.properties.get("eo:cloud_cover") or 99.0))
    seen_days = {anchor_day}
    dedup_helpers = []
    for it in helper_cands:
        day = it.properties.get("datetime", "")[:10]
        if day not in seen_days:
            seen_days.add(day)
            dedup_helpers.append(it)
        if len(dedup_helpers) >= (k_frames + 4):
            break

    frames = [anchor_cube]
    if dedup_helpers and k_frames > 1:
        def _fetch_helper(it):
            try:
                c = _read_item_window(it, bbox, band_keys, target_hw=target_hw)
                if c is not None and _is_locally_cloud_free(c):
                    return c
            except Exception:
                return None
            return None

        need = k_frames - 1
        with ThreadPoolExecutor(max_workers=5) as ex:
            # Fetch exact needed count first so we don't waste S3 reads on extra dates
            for c in ex.map(_fetch_helper, dedup_helpers[:need]):
                if c is not None:
                    frames.append(c)
            if len(frames) < k_frames and len(dedup_helpers) > need:
                for c in ex.map(_fetch_helper, dedup_helpers[need:]):
                    if c is not None:
                        frames.append(c)
                    if len(frames) >= k_frames:
                        break

    unique_count = len(frames)
    if unique_count > 1:
        ref_e = _edge_mag(frames[0][:3])
        for idx in range(1, unique_count):
            dy, dx = _subpix_shift_lr(ref_e, _edge_mag(frames[idx][:3]))
            frames[idx] = _fourier_shift_cube(frames[idx], dy, dx)
    while len(frames) < k_frames:
        frames.append(anchor_cube)

    return {
        "cube": anchor_cube,
        "cube6": np.stack(frames[:k_frames], axis=0),
        "mt_unique_frames": unique_count,
        "scene_id": anchor_item.id,
        "datetime": anchor_item.properties.get("datetime", ""),
        "cloud_cover": anchor_item.properties.get("eo:cloud_cover", None),
        "bounds": [[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
    }
