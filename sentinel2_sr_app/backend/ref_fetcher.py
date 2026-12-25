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


def _subpixel_shift_rgb(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Bilinear sub-pixel shift of (3, H, W) array with edge clamping (no wrap-around)."""
    _, H, W = arr.shape
    ys = np.clip(np.arange(H, dtype=np.float32) - dy, 0.0, H - 1.0)
    xs = np.clip(np.arange(W, dtype=np.float32) - dx, 0.0, W - 1.0)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    out = np.empty_like(arr)
    for c in range(arr.shape[0]):
        ch = arr[c]
        out[c] = (
            (1.0 - wy) * (1.0 - wx) * ch[y0[:, None], x0[None, :]]
            + (1.0 - wy) * wx * ch[y0[:, None], x1[None, :]]
            + wy * (1.0 - wx) * ch[y1[:, None], x0[None, :]]
            + wy * wx * ch[y1[:, None], x1[None, :]]
        )
    return out


def align_t0_to_t1_fft(ref_rgb: np.ndarray, bic_rgb: np.ndarray, max_shift: int = 16) -> np.ndarray:
    """Hann-windowed gradient phase correlation with sub-pixel parabolic refinement (pure NumPy)."""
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

    # Restrict search to [-max_shift, +max_shift]
    corr_c = np.fft.fftshift(corr)
    cy, cx = H // 2, W // 2
    y_lo, y_hi = max(1, cy - max_shift), min(H - 1, cy + max_shift + 1)
    x_lo, x_hi = max(1, cx - max_shift), min(W - 1, cx + max_shift + 1)
    sub = corr_c[y_lo:y_hi, x_lo:x_hi]
    sy, sx = np.unravel_index(np.argmax(sub), sub.shape)
    py, px = y_lo + sy, x_lo + sx

    # Parabolic sub-pixel peak interpolation
    def _parab(v_m, v_0, v_p):
        denom = 2.0 * (v_m - 2.0 * v_0 + v_p)
        return float(np.clip((v_m - v_p) / denom, -0.5, 0.5)) if abs(denom) > 1e-8 else 0.0

    dy = (py - cy) + _parab(corr_c[py - 1, px], corr_c[py, px], corr_c[py + 1, px])
    dx = (px - cx) + _parab(corr_c[py, px - 1], corr_c[py, px], corr_c[py, px + 1])
    if abs(dy) < 0.05 and abs(dx) < 0.05:
        return ref_rgb
    return _subpixel_shift_rgb(ref_rgb, dy, dx)
