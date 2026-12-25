"""Fetches z=17 ESRI World Imagery RGB tiles (T0) and registers sub-pixel smoothly to Sentinel-2 (T1)."""

import io
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def _deg2num_float(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[float, float]:
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat_deg)))
    n = 2.0 ** zoom
    xtile = (lon_deg + 180.0) / 360.0 * n
    ytile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return xtile, ytile


def _lum_edges(rgb: np.ndarray) -> np.ndarray:
    lum = rgb.mean(axis=0)
    gx = np.diff(lum, axis=1, prepend=lum[:, :1])
    gy = np.diff(lum, axis=0, prepend=lum[:1, :])
    return np.hypot(gx, gy)


def _gblur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast 3-pass separable float32 box approximation to Gaussian smoothing."""
    w = max(1, int(round(radius)) // 2)
    out = arr.astype(np.float32, copy=True)
    for _ in range(3):
        p = np.pad(out, ((0, 0), (w, w)), mode="edge")
        cs = np.cumsum(np.pad(p, ((0, 0), (1, 0)), mode="constant"), axis=1)
        out = (cs[:, 2 * w + 1 :] - cs[:, : -2 * w - 1]) / (2 * w + 1)
        p = np.pad(out, ((w, w), (0, 0)), mode="edge")
        cs = np.cumsum(np.pad(p, ((1, 0), (0, 0)), mode="constant"), axis=0)
        out = (cs[2 * w + 1 :, :] - cs[: -2 * w - 1, :]) / (2 * w + 1)
    return out.astype(np.float32)


def _dft_subpix_shift(
    target_e: np.ndarray,
    moving_e: np.ndarray,
    max_shift: int = 20,
    upsample: int = 40,
) -> Tuple[float, float]:
    h, w = target_e.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    a = (target_e - target_e.mean()) * win
    b = (moving_e - moving_e.mean()) * win
    prod = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    cc = np.fft.fftshift(np.fft.irfft2(prod, s=(h, w)))
    cy, cx = h // 2, w // 2
    ms_y, ms_x = min(max_shift, cy - 1), min(max_shift, cx - 1)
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


def _bilinear_warp_2d(img: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xs = np.clip(xx - dx, 0.0, w - 1.001)
    ys = np.clip(yy - dy, 0.0, h - 1.001)
    x0, y0 = np.floor(xs).astype(np.int32), np.floor(ys).astype(np.int32)
    fx, fy = xs - x0, ys - y0
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    return (
        img[y0, x0] * (1.0 - fy) * (1.0 - fx)
        + img[y0, x1] * (1.0 - fy) * fx
        + img[y1, x0] * fy * (1.0 - fx)
        + img[y1, x1] * fy * fx
    )


def _cr_weights(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    return (
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    )


def _sample_canvas_catmull_rom(
    canvas_im: Image.Image, xs_src: np.ndarray, ys_src: np.ndarray, preblur: float
) -> np.ndarray:
    src_im = canvas_im.filter(ImageFilter.GaussianBlur(radius=preblur)) if preblur > 0.05 else canvas_im
    arr = np.asarray(src_im, dtype=np.float32) / 255.0
    hc, wc, _ = arr.shape
    h, w = ys_src.shape
    y0, x0 = np.floor(ys_src).astype(np.int32), np.floor(xs_src).astype(np.int32)
    wy, wx = _cr_weights(ys_src - y0), _cr_weights(xs_src - x0)
    out = np.zeros((h, w, 3), dtype=np.float32)
    for j, wyj in enumerate(wy, start=-1):
        yj = np.clip(y0 + j, 0, hc - 1)
        row_acc = np.zeros((h, w, 3), dtype=np.float32)
        for i, wxi in enumerate(wx, start=-1):
            row_acc += arr[yj, np.clip(x0 + i, 0, wc - 1)] * wxi[..., None]
        out += row_acc * wyj[..., None]
    return np.clip(out.transpose(2, 0, 1), 0.0, 1.0)


def _lk_smooth_flow(target_e: np.ndarray, moving_e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tikhonov-regularized dense Lucas-Kanade flow capturing smooth sub-pixel terrain parallax."""
    h, w = target_e.shape
    mt, m0 = _gblur_2d(target_e, 18), _gblur_2d(moving_e, 18)
    vt = np.sqrt(np.maximum(_gblur_2d(target_e * target_e, 18) - mt * mt, 1e-6))
    vm = np.sqrt(np.maximum(_gblur_2d(moving_e * moving_e, 18) - m0 * m0, 1e-6))
    tn = (target_e - mt) / (vt + 1e-4)
    mn = (moving_e - m0) / (vm + 1e-4)

    dx_flow = np.zeros((h, w), dtype=np.float32)
    dy_flow = np.zeros((h, w), dtype=np.float32)
    for it in range(4):
        mw = _bilinear_warp_2d(mn, dx_flow, dy_flow)
        ix = 0.5 * (np.roll(mw, -1, axis=1) - np.roll(mw, 1, axis=1))
        iy = 0.5 * (np.roll(mw, -1, axis=0) - np.roll(mw, 1, axis=0))
        ix[:, 0] = ix[:, -1] = 0.0
        iy[0, :] = iy[-1, :] = 0.0
        it_diff = mw - tn
        win_r = 28 if it < 2 else 18
        sxx, syy = _gblur_2d(ix * ix, win_r), _gblur_2d(iy * iy, win_r)
        sxy = _gblur_2d(ix * iy, win_r)
        sxt, syt = _gblur_2d(ix * it_diff, win_r), _gblur_2d(iy * it_diff, win_r)
        lam = float(np.median(sxx + syy)) * 0.25 + 1e-3
        sxx_l, syy_l = sxx + lam, syy + lam
        det = sxx_l * syy_l - sxy * sxy + 1e-8
        ddx = (syy_l * sxt - sxy * syt) / det
        ddy = (sxx_l * syt - sxy * sxt) / det
        dx_flow = np.clip(_gblur_2d(dx_flow + np.clip(ddx, -0.6, 0.6), 14), -2.2, 2.2)
        dy_flow = np.clip(_gblur_2d(dy_flow + np.clip(ddy, -0.6, 0.6), 14), -2.2, 2.2)

    dx_flow -= float(dx_flow.mean())
    dy_flow -= float(dy_flow.mean())
    return dx_flow, dy_flow


def fetch_esri_t0_rgb(
    bounds: Optional[List[List[float]]],
    target_hw: Tuple[int, int],
    zoom: int = 17,
    timeout: float = 6.0,
    bic_rgb: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Fetches ESRI World Imagery RGB mosaic and performs single-pass sub-pixel alignment to S2."""
    if not bounds or len(bounds) != 2:
        return None
    try:
        south, west = float(bounds[0][0]), float(bounds[0][1])
        north, east = float(bounds[1][0]), float(bounds[1][1])
        h_hr, w_hr = int(target_hw[0]), int(target_hw[1])

        chosen_zoom = zoom
        while chosen_zoom >= 15:
            x0_f, y1_f = _deg2num_float(south, west, chosen_zoom)
            x1_f, y0_f = _deg2num_float(north, east, chosen_zoom)
            x_min, x_max = int(math.floor(min(x0_f, x1_f))), int(math.floor(max(x0_f, x1_f)))
            y_min, y_max = int(math.floor(min(y0_f, y1_f))), int(math.floor(max(y0_f, y1_f)))
            if (x_max - x_min + 1) * (y_max - y_min + 1) <= 42:
                break
            chosen_zoom -= 1
        if (x_max - x_min + 1) * (y_max - y_min + 1) > 49:
            return None

        tile_sz = 256
        coords = [(tx, ty) for tx in range(x_min, x_max + 1) for ty in range(y_min, y_max + 1)]

        def _get_tile(tx_ty: Tuple[int, int]) -> Tuple[int, int, Image.Image]:
            tx, ty = tx_ty
            req = urllib.request.Request(
                ESRI_TILE_URL.format(z=chosen_zoom, y=ty, x=tx),
                headers={"User-Agent": "Sentinel2-SR-Research/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return tx, ty, Image.open(io.BytesIO(resp.read())).convert("RGB")

        canvas = Image.new("RGB", ((x_max - x_min + 1) * tile_sz, (y_max - y_min + 1) * tile_sz))
        with ThreadPoolExecutor(max_workers=8) as ex:
            for tx, ty, im in ex.map(_get_tile, coords):
                canvas.paste(im, ((tx - x_min) * tile_sz, (ty - y_min) * tile_sz))

        left = (min(x0_f, x1_f) - x_min) * tile_sz
        top = (min(y0_f, y1_f) - y_min) * tile_sz
        right = (max(x0_f, x1_f) - x_min) * tile_sz
        bottom = (max(y0_f, y1_f) - y_min) * tile_sz
        sx0 = (right - left) / max(1, w_hr)
        sy0 = (bottom - top) / max(1, h_hr)
        preblur = 0.65 if sx0 > 1.6 else 0.0

        if bic_rgb is None:
            im_out = canvas.transform(
                (w_hr, h_hr), Image.Transform.AFFINE, (sx0, 0.0, left, 0.0, sy0, top), resample=Image.Resampling.BICUBIC
            )
            return np.clip(np.asarray(im_out, dtype=np.float32).transpose(2, 0, 1) / 255.0, 0.0, 1.0)

        e_bic = _lum_edges(bic_rgb)
        im0 = canvas.transform(
            (w_hr, h_hr), Image.Transform.AFFINE, (sx0, 0.0, left, 0.0, sy0, top), resample=Image.Resampling.BICUBIC
        )
        blur0 = np.asarray(im0.filter(ImageFilter.GaussianBlur(radius=1.8)), dtype=np.float32).transpose(2, 0, 1) / 255.0
        gdy, gdx = _dft_subpix_shift(e_bic, _lum_edges(blur0), max_shift=20, upsample=40)

        im1 = canvas.transform(
            (w_hr, h_hr),
            Image.Transform.AFFINE,
            (sx0, 0.0, left - sx0 * gdx, 0.0, sy0, top - sy0 * gdy),
            resample=Image.Resampling.BICUBIC,
        )
        blur1 = np.asarray(im1.filter(ImageFilter.GaussianBlur(radius=1.8)), dtype=np.float32).transpose(2, 0, 1) / 255.0
        dx_flow, dy_flow = _lk_smooth_flow(e_bic, _lum_edges(blur1))

        yy, xx = np.mgrid[0:h_hr, 0:w_hr].astype(np.float32)
        xs_pre = left + sx0 * (xx - gdx - dx_flow)
        ys_pre = top + sy0 * (yy - gdy - dy_flow)
        ref_pre = _sample_canvas_catmull_rom(canvas, xs_pre, ys_pre, preblur=preblur)

        blur_pre = (
            np.asarray(
                Image.fromarray((ref_pre.transpose(1, 2, 0) * 255.0).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(radius=1.8)
                ),
                dtype=np.float32,
            ).transpose(2, 0, 1)
            / 255.0
        )
        pdy, pdx = _dft_subpix_shift(e_bic, _lum_edges(blur_pre), max_shift=6, upsample=40)
        if abs(pdy) < 0.04 and abs(pdx) < 0.04:
            return ref_pre

        xs_fin = left + sx0 * (xx - gdx - dx_flow - pdx)
        ys_fin = top + sy0 * (yy - gdy - dy_flow - pdy)
        return _sample_canvas_catmull_rom(canvas, xs_fin, ys_fin, preblur=preblur)
    except Exception:
        return None


def align_t0_to_t1_fft(ref_rgb: np.ndarray, bic_rgb: np.ndarray, max_shift: int = 12) -> np.ndarray:
    """Backward-compatible global sub-pixel helper (not used per-tile to avoid seam ghosting)."""
    dy, dx = _dft_subpix_shift(_lum_edges(bic_rgb), _lum_edges(ref_rgb), max_shift=max_shift, upsample=20)
    im = Image.fromarray((np.clip(ref_rgb.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8))
    aligned = im.transform((im.width, im.height), Image.Transform.AFFINE, (1.0, 0.0, -dx, 0.0, 1.0, -dy), resample=Image.Resampling.BICUBIC)
    return np.clip(np.asarray(aligned, dtype=np.float32).transpose(2, 0, 1) / 255.0, 0.0, 1.0)
