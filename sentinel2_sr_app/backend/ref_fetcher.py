"""Fetches 2.5m ESRI World Imagery RGB tiles (T0) for a geographic bounding box and aligns to Sentinel-2 (T1)."""

import io
import math
import urllib.request
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def _deg2num_float(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[float, float]:
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat_deg)))
    n = 2.0 ** zoom
    xtile = (lon_deg + 180.0) / 360.0 * n
    ytile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return xtile, ytile


def fetch_esri_t0_rgb(
    bounds: Optional[List[List[float]]],
    target_hw: Tuple[int, int],
    zoom: int = 16,
    timeout: float = 6.0,
) -> Optional[np.ndarray]:
    """Fetches ESRI World Imagery RGB mosaic for [[south, west], [north, east]] and resizes to (3, H, W) in [0, 1]."""
    if not bounds or len(bounds) != 2:
        return None
    try:
        south, west = float(bounds[0][0]), float(bounds[0][1])
        north, east = float(bounds[1][0]), float(bounds[1][1])
        x0_f, y1_f = _deg2num_float(south, west, zoom)
        x1_f, y0_f = _deg2num_float(north, east, zoom)

        x_min, x_max = int(math.floor(min(x0_f, x1_f))), int(math.floor(max(x0_f, x1_f)))
        y_min, y_max = int(math.floor(min(y0_f, y1_f))), int(math.floor(max(y0_f, y1_f)))
        if (x_max - x_min + 1) * (y_max - y_min + 1) > 36:
            return None  # Guard against oversized tile grids

        tile_sz = 256
        canvas = Image.new("RGB", ((x_max - x_min + 1) * tile_sz, (y_max - y_min + 1) * tile_sz))
        for tx in range(x_min, x_max + 1):
            for ty in range(y_min, y_max + 1):
                req = urllib.request.Request(
                    ESRI_TILE_URL.format(z=zoom, y=ty, x=tx),
                    headers={"User-Agent": "Sentinel2-SR-Research/1.0"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    tile = Image.open(io.BytesIO(resp.read())).convert("RGB")
                canvas.paste(tile, ((tx - x_min) * tile_sz, (ty - y_min) * tile_sz))

        left = (min(x0_f, x1_f) - x_min) * tile_sz
        top = (min(y0_f, y1_f) - y_min) * tile_sz
        right = (max(x0_f, x1_f) - x_min) * tile_sz
        bottom = (max(y0_f, y1_f) - y_min) * tile_sz
        cropped = canvas.crop((left, top, right, bottom))
        resized = cropped.resize((target_hw[1], target_hw[0]), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return np.clip(arr, 0.0, 1.0)
    except Exception:
        return None


def _grad_mag_2d(img_2d: np.ndarray) -> np.ndarray:
    gx = np.diff(img_2d, axis=1, prepend=img_2d[:, :1])
    gy = np.diff(img_2d, axis=0, prepend=img_2d[:1, :])
    return np.hypot(gx, gy)


def _int_shift_rgb(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Zero-blur integer pixel shift of (3, H, W) array with edge clamping."""
    if dy == 0 and dx == 0:
        return arr
    _, H, W = arr.shape
    out = np.empty_like(arr)
    ys = np.clip(np.arange(H) - dy, 0, H - 1)
    xs = np.clip(np.arange(W) - dx, 0, W - 1)
    for c in range(arr.shape[0]):
        out[c] = arr[c][ys[:, None], xs[None, :]]
    return out


def align_t0_to_t1_fft(ref_rgb: np.ndarray, bic_rgb: np.ndarray, max_shift: int = 12) -> np.ndarray:
    """Hann-windowed gradient phase correlation with zero-blur integer shift (preserves 2.5m edge crispness)."""
    g_ref = _grad_mag_2d(ref_rgb.mean(axis=0))
    g_bic = _grad_mag_2d(bic_rgb.mean(axis=0))
    H, W = g_bic.shape

    win = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
    g1 = (g_bic - g_bic.mean()) * win
    g2 = (g_ref - g_ref.mean()) * win

    f1 = np.fft.rfft2(g1)
    f2 = np.fft.rfft2(g2)
    cross = f1 * np.conj(f2)
    corr = np.fft.irfft2(cross / (np.abs(cross) + 1e-8), s=(H, W))

    corr_c = np.fft.fftshift(corr)
    cy, cx = H // 2, W // 2
    y_lo, y_hi = max(0, cy - max_shift), min(H, cy + max_shift + 1)
    x_lo, x_hi = max(0, cx - max_shift), min(W, cx + max_shift + 1)
    sub = corr_c[y_lo:y_hi, x_lo:x_hi]
    sy, sx = np.unravel_index(np.argmax(sub), sub.shape)
    dy = int((y_lo + sy) - cy)
    dx = int((x_lo + sx) - cx)
    return _int_shift_rgb(ref_rgb, dy, dx)
