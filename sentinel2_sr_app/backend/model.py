"""
ResidualSR inference engine, Copernicus .zip/.tif L2A calibrator,
64x64 Hann-window tiled inference, and input-consistency metrics.
"""

import base64
import gc
import io
import math
import os
import re
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image


def calibrate_s2_cube(cube_raw: np.ndarray, has_pb04_offset: Optional[bool] = None) -> np.ndarray:
    """
    Calibrates [R, G, B, NIR] raw Sentinel-2 cube to float32 [0, 1].
    Handles PB >= 04.00 (-1000 DN offset), legacy L2A (/10000), and 8-bit exports (/255).
    """
    cal = np.zeros_like(cube_raw, dtype=np.float32)
    for c in range(4):
        ch = cube_raw[c].astype(np.float32)
        if has_pb04_offset is True:
            r = np.maximum(0.0, ch - 1000.0) / 10000.0
        elif has_pb04_offset is False:
            r = ch / 10000.0 if ch.max() > 2.0 else ch
        else:
            if ch.max() > 255.0 and ch.min() >= 800.0:
                r = np.maximum(0.0, ch - 1000.0) / 10000.0
            elif ch.max() > 255.0:
                r = ch / 10000.0
            elif ch.max() > 2.0:
                r = ch / 255.0
            else:
                r = ch
        cal[c] = np.clip(r, 0.0, 1.0)
    return cal


def parse_copernicus_zip(zip_bytes: bytes) -> np.ndarray:
    """Extracts [B04, B03, B02, B08] from a Copernicus Browser .zip and calibrates to [0, 1]."""
    raw: Dict[str, np.ndarray] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as z:
        for nm in z.namelist():
            if nm.endswith("/") or ".." in nm:
                continue
            for b in ("B04", "B03", "B02", "B08"):
                if re.search(r"(^|[-_.])" + b + r"([-._]|$)", os.path.basename(nm).upper()):
                    with z.open(nm) as f:
                        arr = np.array(Image.open(io.BytesIO(f.read())), dtype=np.float32)
                        if arr.ndim == 3:
                            arr = arr[:, :, 0]
                        raw[b] = arr
    if len(raw) < 4:
        missing = [b for b in ("B04", "B03", "B02", "B08") if b not in raw]
        raise ValueError(f"Missing Sentinel-2 bands in zip: {missing}")
    cube = np.stack([raw["B04"], raw["B03"], raw["B02"], raw["B08"]], axis=0)
    return calibrate_s2_cube(cube)


def extract_zip_bounds(zip_bytes: bytes) -> Optional[list]:
    """Extracts WGS84 [[south, west], [north, east]] from a georeferenced GeoTIFF inside the zip, if present."""
    try:
        import rasterio
        from rasterio.warp import transform_bounds
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as z:
            for nm in z.namelist():
                if nm.endswith("/") or ".." in nm:
                    continue
                if not nm.lower().endswith((".tif", ".tiff")):
                    continue
                with z.open(nm) as f:
                    with rasterio.MemoryFile(f.read()) as mem:
                        with mem.open() as ds:
                            if ds.crs:
                                w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
                                return [[round(float(s), 6), round(float(w), 6)], [round(float(n), 6), round(float(e), 6)]]
    except Exception:
        pass
    return None


def _hann_2d(h: int, w: int) -> np.ndarray:
    wy = np.clip(np.hanning(h), 0.05, None).astype(np.float32)
    wx = np.clip(np.hanning(w), 0.05, None).astype(np.float32)
    return np.outer(wy, wx)


def _bicubic_4x(lr_np: np.ndarray) -> np.ndarray:
    _, H, W = lr_np.shape
    out = np.empty((4, H * 4, W * 4), dtype=np.float32)
    for c in range(4):
        im = Image.fromarray(lr_np[c].astype(np.float32), mode="F")
        out[c] = np.asarray(im.resize((W * 4, H * 4), Image.Resampling.BICUBIC), dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def _grad_l1(arr: np.ndarray) -> float:
    dx = np.abs(arr[:, :, 1:] - arr[:, :, :-1]).mean()
    dy = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean()
    return float(dx + dy)


def run_tiled_sr(
    sess: ort.InferenceSession,
    lr_np: np.ndarray,
    patch: int = 64,
    stride: int = 48,
    lr6_np: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reflect-padded Hann-window 4x ONNX SR inference for arbitrary HxW tiles (4D single or 5D multi-temp)."""
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    is_5d = len(in_meta.shape) == 5
    t_frames = in_meta.shape[1] if (is_5d and isinstance(in_meta.shape[1], int)) else 6
    out_name = sess.get_outputs()[0].name

    if is_5d and lr6_np is not None:
        _, H, W = lr_np.shape
        pad_h = max(0, patch - H)
        pad_w = max(0, patch - W)
        inp6 = lr6_np[:t_frames].astype(np.float32, copy=False)
        if pad_h or pad_w:
            inp6 = np.pad(inp6, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if False else np.pad(
                inp6, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="reflect"
            )
        _, _, Hp, Wp = inp6.shape
        if H <= 96 and W <= 96 and not (pad_h or pad_w):
            return np.clip(sess.run([out_name], {in_name: inp6[None]})[0].squeeze(0), 0.0, 1.0)
        out_acc = np.zeros((4, Hp * 4, Wp * 4), dtype=np.float32)
        w_acc = np.zeros((1, Hp * 4, Wp * 4), dtype=np.float32)
        win = _hann_2d(patch * 4, patch * 4)[None]
        ys = list(range(0, Hp - patch + 1, stride))
        xs = list(range(0, Wp - patch + 1, stride))
        if ys[-1] != Hp - patch:
            ys.append(Hp - patch)
        if xs[-1] != Wp - patch:
            xs.append(Wp - patch)
        for y in ys:
            for x in xs:
                tile6 = inp6[None, :, :, y : y + patch, x : x + patch]
                sr_t = np.clip(sess.run([out_name], {in_name: tile6})[0].squeeze(0), 0.0, 1.0)
                out_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += sr_t * win
                w_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += win
        return np.clip(out_acc / np.maximum(w_acc, 1e-6), 0.0, 1.0)[:, : H * 4, : W * 4]

    def _run_tile(tile_4d: np.ndarray) -> np.ndarray:
        feed = np.repeat(tile_4d[:, None], t_frames, axis=1) if is_5d else tile_4d
        return np.clip(sess.run([out_name], {in_name: feed})[0].squeeze(0), 0.0, 1.0)

    _, H, W = lr_np.shape
    if H <= 96 and W <= 96:
        inp = lr_np[None].astype(np.float32, copy=False)
        return _run_tile(inp)

    pad_h = max(0, patch - H)
    pad_w = max(0, patch - W)
    inp = lr_np.astype(np.float32, copy=False)
    if pad_h or pad_w:
        inp = np.pad(inp, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, Hp, Wp = inp.shape

    out_acc = np.zeros((4, Hp * 4, Wp * 4), dtype=np.float32)
    w_acc = np.zeros((1, Hp * 4, Wp * 4), dtype=np.float32)
    win = _hann_2d(patch * 4, patch * 4)[None]

    ys = list(range(0, max(1, Hp - patch + 1), stride))
    if ys[-1] != Hp - patch:
        ys.append(Hp - patch)
    xs = list(range(0, max(1, Wp - patch + 1), stride))
    if xs[-1] != Wp - patch:
        xs.append(Wp - patch)

    for y in ys:
        for x in xs:
            tile = inp[None, :, y : y + patch, x : x + patch]
            sr_t = _run_tile(tile)
            out_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += sr_t * win
            w_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += win

    out = np.clip(out_acc / np.maximum(w_acc, 1e-6), 0.0, 1.0)
    return out[:, : H * 4, : W * 4]


def compute_input_consistency(sr_np: np.ndarray, lr_np: np.ndarray, bic_grad: float, eps: float = 1e-6) -> Dict[str, float]:
    """Computes honest input-consistency & HF-energy metrics (NOT ground-truth accuracy)."""
    _, H, W = lr_np.shape
    lr_dn = sr_np[:, : H * 4, : W * 4].reshape(4, H, 4, W, 4).mean(axis=(2, 4))
    lrc = float(np.abs(lr_dn - lr_np).mean())
    dot = (lr_dn * lr_np).sum(axis=0)
    den = np.linalg.norm(lr_dn, axis=0) * np.linalg.norm(lr_np, axis=0) + eps
    cos = np.clip(dot / den, -1.0 + 1e-6, 1.0 - 1e-6)
    sam = float((np.arccos(cos).mean() * 180.0 / math.pi))
    sr_grad = _grad_l1(sr_np)
    return {
        "lr_cons_l1": round(lrc, 4),
        "down_sam_deg": round(sam, 3),
        "hf_energy_ratio": round(sr_grad / max(bic_grad, eps), 3),
    }


def _arr_to_b64_png(rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _shared_display_bounds(bic_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes shared haze-floor and highlight ceiling once from bicubic L2A so all models render fairly."""
    rgb_lo = float(np.clip(np.percentile(bic_np[:3], 0.5) * 0.55, 0.0, 0.012))
    rgb_hi = float(np.clip(np.percentile(bic_np[:3], 99.5) * 1.15, 0.28, 0.45))
    nir_cube = bic_np[[3, 0, 1]]
    nir_lo = float(np.clip(np.percentile(nir_cube, 0.5) * 0.55, 0.0, 0.012))
    nir_hi = float(np.clip(np.percentile(nir_cube, 99.5) * 1.15, 0.34, 0.55))
    return (
        np.full(3, rgb_lo, dtype=np.float32),
        np.full(3, rgb_hi, dtype=np.float32),
        np.full(3, nir_lo, dtype=np.float32),
        np.full(3, nir_hi, dtype=np.float32),
    )


def _smooth3_delta(arr: np.ndarray) -> np.ndarray:
    """Zero-lag [0.25, 0.5, 0.25] binomial 2D filter to suppress 1-pixel checkerboard ripple."""
    px = np.pad(arr, ((0, 0), (0, 0), (1, 1)), mode="edge")
    hx = 0.25 * px[:, :, :-2] + 0.5 * px[:, :, 1:-1] + 0.25 * px[:, :, 2:]
    py = np.pad(hx, ((0, 0), (1, 1), (0, 0)), mode="edge")
    return 0.25 * py[:, :-2, :] + 0.5 * py[:, 1:-1, :] + 0.25 * py[:, 2:, :]


def _tone_map_l2a(hwc: np.ndarray, lo: np.ndarray, hi: np.ndarray, min_span: float) -> np.ndarray:
    lin = np.clip((hwc - lo) / np.maximum(hi - lo, min_span), 0.0, 1.0)
    g = np.power(lin, 1.0 / 2.2)
    return np.clip(0.85 * g + 0.15 * (g * g * (3.0 - 2.0 * g)), 0.0, 1.0)


def render_views_b64(
    arr_4b: np.ndarray,
    lo_rgb: np.ndarray,
    hi_rgb: np.ndarray,
    lo_nir: np.ndarray,
    hi_nir: np.ndarray,
    bic_4b: Optional[np.ndarray] = None,
    already_srgb: bool = False,
) -> Dict[str, str]:
    """Renders True Color RGB, False Color NIR, and Diff PNGs (handles both linear L2A and 8-bit sRGB zips)."""
    if already_srgb:
        rgb = np.clip(arr_4b[:3].transpose(1, 2, 0), 0.0, 1.0)
        nir_fc = np.clip(arr_4b[[3, 0, 1]].transpose(1, 2, 0), 0.0, 1.0)
    else:
        rgb = _tone_map_l2a(arr_4b[:3].transpose(1, 2, 0), lo_rgb, hi_rgb, 0.15)
        nir_fc = _tone_map_l2a(arr_4b[[3, 0, 1]].transpose(1, 2, 0), lo_nir, hi_nir, 0.20)
    ndvi = (arr_4b[3] - arr_4b[0]) / (arr_4b[3] + arr_4b[0] + 1e-6)
    tv = np.clip((ndvi + 0.2) / 1.0, 0.0, 1.0)
    ndvi_rgb = np.stack([
        np.clip(1.4 * (1.0 - tv), 0.0, 1.0),
        np.clip(1.2 * tv + 0.15, 0.0, 1.0),
        np.clip(0.35 * (1.0 - np.abs(2.0 * tv - 1.0)), 0.0, 1.0),
    ], axis=-1)

    ndwi = (arr_4b[1] - arr_4b[3]) / (arr_4b[1] + arr_4b[3] + 1e-6)
    tw = np.clip((ndwi + 0.5) / 1.0, 0.0, 1.0)  # [-0.5, 0.5] -> [0, 1] (water > 0 -> blue/cyan)
    ndwi_rgb = np.stack([
        np.clip(0.75 * (1.0 - tw), 0.0, 1.0),
        np.clip(0.35 + 0.55 * tw, 0.0, 1.0),
        np.clip(0.15 + 0.85 * tw, 0.0, 1.0),
    ], axis=-1)

    out = {
        "rgb": _arr_to_b64_png((rgb * 255.0).astype(np.uint8)),
        "nir": _arr_to_b64_png((nir_fc * 255.0).astype(np.uint8)),
        "ndvi_sr": _arr_to_b64_png((ndvi_rgb * 255.0).astype(np.uint8)),
        "ndwi": _arr_to_b64_png((ndwi_rgb * 255.0).astype(np.uint8)),
    }
    if bic_4b is not None:
        diff = np.clip(np.mean(np.abs(arr_4b - bic_4b), axis=0) / 0.05, 0.0, 1.0)
        # Clean inferno-like warm heatmap without matplotlib dependency
        r = np.clip(diff * 2.2, 0.0, 1.0)
        g = np.clip((diff - 0.35) * 1.8, 0.0, 1.0)
        b = np.clip(np.sin(diff * math.pi) * 0.65, 0.0, 1.0)
        heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
        out["diff"] = _arr_to_b64_png(heat)
    return out


def render_native_ndvi_b64(lr_4b: np.ndarray, target_hw: Tuple[int, int]) -> str:
    """Computes NDVI strictly from native 10m bands (upsampled visually for overlay)."""
    ndvi = (lr_4b[3] - lr_4b[0]) / (lr_4b[3] + lr_4b[0] + 1e-6)
    ndvi_up = np.asarray(
        Image.fromarray(ndvi.astype(np.float32), mode="F").resize((target_hw[1], target_hw[0]), Image.Resampling.NEAREST),
        dtype=np.float32,
    )
    t = np.clip((ndvi_up + 0.2) / 1.0, 0.0, 1.0)  # [-0.2, 0.8] -> [0, 1]
    r = np.clip(1.4 * (1.0 - t), 0.0, 1.0)
    g = np.clip(1.2 * t + 0.15, 0.0, 1.0)
    b = np.clip(0.35 * (1.0 - np.abs(2.0 * t - 1.0)), 0.0, 1.0)
    return _arr_to_b64_png((np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8))


try:
    from ref_fetcher import align_t0_to_t1_fft, fetch_esri_t0_rgb
except ImportError:
    def fetch_esri_t0_rgb(*args, **kwargs):
        return None
    def align_t0_to_t1_fft(ref_rgb, *_args, **_kwargs):
        return ref_rgb

try:
    from mamba_engine import MAMBA_WEIGHT_FILE, mamba_available, run_mamba_tiled
except ImportError:
    MAMBA_WEIGHT_FILE = "mambaSR_06c_phase1.pth"
    def mamba_available(_weights_dir: str) -> bool:
        return False
    def run_mamba_tiled(*args, **kwargs):
        raise RuntimeError("06c MambaSR requires mamba_engine.py and local PyTorch.")

MODEL_LABELS = {
    "pretrained": "Pretrained SEN2SR Lite",
    "04c": "04c Spectral Faithful",
    "04d": "04d Balanced LSGAN",
    "04f": "04f Sharpest RaGAN+FFT",
    "india_urban": "India Urban (WorldStrat)",
    "unet_ldl": "UNetGAN + LDL (Urban)",
    "multitemp": "Multi-Temporal (K=6)",
    "changeguided": "ChangeGuided RefSR (T0+T1)",
    "06c": "06c MambaSR (Phase 1)",
}


def _render_change_b64(m_chg: np.ndarray) -> str:
    v = np.clip(m_chg.squeeze(), 0.0, 1.0)
    r = np.clip(v * 2.4, 0.0, 1.0)
    g = np.clip((v - 0.35) * 2.0, 0.0, 1.0)
    b = np.clip(0.2 + np.sin(v * math.pi) * 0.6, 0.0, 1.0)
    return _arr_to_b64_png((np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8))


def run_tiled_changeguided(
    sess: ort.InferenceSession,
    lr_np: np.ndarray,
    hr_ref_rgb: np.ndarray,
    bic_rgb: Optional[np.ndarray] = None,
    patch: int = 64,
    stride: int = 48,
    lr6_np: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reflect-padded Hann-window 4x ChangeGuidedRefSR inference with 6-frame lr6 + per-tile local T0 alignment."""
    _, H, W = lr_np.shape
    pad_h = max(0, patch - H)
    pad_w = max(0, patch - W)
    inp = lr_np.astype(np.float32, copy=False)
    inp6 = lr6_np.astype(np.float32, copy=False) if lr6_np is not None else np.repeat(inp[None], 6, axis=0)
    ref = hr_ref_rgb.astype(np.float32, copy=False)
    bic = bic_rgb.astype(np.float32, copy=False) if bic_rgb is not None else None
    if pad_h or pad_w:
        inp6 = np.pad(inp6, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        ref = np.pad(ref, ((0, 0), (0, pad_h * 4), (0, pad_w * 4)), mode="reflect")
        if bic is not None:
            bic = np.pad(bic, ((0, 0), (0, pad_h * 4), (0, pad_w * 4)), mode="reflect")
    _, _, Hp, Wp = inp6.shape

    out_acc = np.zeros((4, Hp * 4, Wp * 4), dtype=np.float32)
    chg_acc = np.zeros((1, Hp * 4, Wp * 4), dtype=np.float32)
    w_acc = np.zeros((1, Hp * 4, Wp * 4), dtype=np.float32)
    win = _hann_2d(patch * 4, patch * 4)[None]

    ys = list(range(0, Hp - patch + 1, stride))
    xs = list(range(0, Wp - patch + 1, stride))
    if ys[-1] != Hp - patch:
        ys.append(Hp - patch)
    if xs[-1] != Wp - patch:
        xs.append(Wp - patch)

    for y in ys:
        for x in xs:
            tile_lr6 = inp6[None, :, :, y : y + patch, x : x + patch]
            tile_ref_3d = ref[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4]
            if bic is not None:
                tile_bic_3d = bic[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4]
                tile_ref_3d = align_t0_to_t1_fft(tile_ref_3d, tile_bic_3d, max_shift=8)
            tile_ref = tile_ref_3d[None]
            sr_t, chg_t = sess.run(["sr_final", "m_change"], {"lr6": tile_lr6, "hr_ref": tile_ref})
            out_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += np.clip(sr_t.squeeze(0), 0.0, 1.0) * win
            chg_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += np.clip(chg_t.squeeze(0), 0.0, 1.0) * win
            w_acc[:, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += win

    w_safe = np.maximum(w_acc, 1e-6)
    sr_out = np.clip(out_acc / w_safe, 0.0, 1.0)[:, : H * 4, : W * 4]
    chg_out = np.clip(chg_acc / w_safe, 0.0, 1.0)[:, : H * 4, : W * 4]
    return sr_out, chg_out


class SREngine:
    def __init__(self, weights_dir: str):
        self.weights_dir = weights_dir
        self.model_paths: Dict[str, str] = {}
        self.models: Dict[str, str] = {}
        for key, fn in [
            ("pretrained", "sen2sr_pretrained.onnx"),
            ("04c", "resSR_04c.onnx"),
            ("04d", "resSR_04d.onnx"),
            ("04f", "resSR_04f.onnx"),
            ("india_urban", "resSR_india_urban.onnx"),
            ("unet_ldl", "resSR_unet_ldl.onnx"),
            ("multitemp", "resSR_multitemp.onnx"),
        ]:
            p = os.path.join(weights_dir, fn)
            if os.path.exists(p):
                self.model_paths[key] = p
                self.models[key] = fn
        cg_p = os.path.join(weights_dir, "resSR_changeguided.onnx")
        self.changeguided_path: Optional[str] = cg_p if os.path.exists(cg_p) else None
        if self.changeguided_path:
            self.models["changeguided"] = "resSR_changeguided.onnx"
        self.mamba_path: Optional[str] = None
        self._mamba_model = None
        if mamba_available(weights_dir):
            self.mamba_path = os.path.join(weights_dir, MAMBA_WEIGHT_FILE)
            self.models["06c"] = MAMBA_WEIGHT_FILE
        self.device = "cpu (onnx + mamba)" if self.mamba_path else "cpu (onnx)"

    def _open_session(self, path: str) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
        return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])

    def _anchor_and_package(
        self,
        key: str,
        sr_np: np.ndarray,
        lr_np: np.ndarray,
        bic_np: np.ndarray,
        bic_grad: float,
        lo_rgb: np.ndarray,
        hi_rgb: np.ndarray,
        lo_nir: np.ndarray,
        hi_nir: np.ndarray,
        already_srgb: bool,
        elapsed_ms: float,
    ) -> Dict:
        _, H_lr, W_lr = lr_np.shape
        # Anchor low-frequency radiometry to native 10m bicubic so GAN models (04d/04f/06c) never wash out/lighten
        sr_dn = sr_np[:, : H_lr * 4, : W_lr * 4].reshape(4, H_lr, 4, W_lr, 4).mean(axis=(2, 4))
        sr_np = np.clip(sr_np + (bic_np - _bicubic_4x(sr_dn)), 0.0, 1.0)
        # Luminance + per-band shadow floor: prevents individual bands collapsing below lo_rgb into navy/black holes
        sr_lum_raw = sr_np[:3].mean(axis=0)
        sr_lum = np.maximum(sr_lum_raw, 1e-6)
        bic_lum = bic_np[:3].mean(axis=0)
        scale = np.where(sr_lum < bic_lum * 0.58, (bic_lum * 0.58) / sr_lum, 1.0)
        sr_np = np.where(sr_lum_raw[None] <= 1e-4, bic_np * 0.58, sr_np * scale[None])
        sr_np = np.maximum(sr_np, bic_np * 0.62)
        sr_np = np.clip(sr_np, 0.0, 1.0)
        return {
            "label": MODEL_LABELS[key],
            "images": render_views_b64(sr_np, lo_rgb, hi_rgb, lo_nir, hi_nir, bic_np, already_srgb=already_srgb),
            "metrics": compute_input_consistency(sr_np, lr_np, bic_grad),
            "latency_ms": round(elapsed_ms, 1),
        }

    def run_mamba_only(self, lr_np: np.ndarray) -> Dict:
        if not self.mamba_path:
            raise RuntimeError("06c MambaSR requires local PyTorch and weights/mambaSR_06c_phase1.pth.")
        bic_np = _bicubic_4x(lr_np)
        bic_grad = _grad_l1(bic_np)
        already_srgb = float(np.median(bic_np[:3])) > 0.25
        lo_rgb, hi_rgb, lo_nir, hi_nir = _shared_display_bounds(bic_np)
        tm0 = time.perf_counter()
        sr_np, self._mamba_model = run_mamba_tiled(self.mamba_path, lr_np, cached_model=self._mamba_model)
        ms = (time.perf_counter() - tm0) * 1000.0
        entry = self._anchor_and_package(
            "06c", sr_np, lr_np, bic_np, bic_grad, lo_rgb, hi_rgb, lo_nir, hi_nir, already_srgb, ms
        )
        del sr_np
        gc.collect()
        return entry

    def process_cube(
        self,
        lr_np: np.ndarray,
        include_mamba: bool = False,
        bounds: Optional[List[List[float]]] = None,
        lr6_np: Optional[np.ndarray] = None,
    ) -> Dict:
        t0 = time.perf_counter()
        bic_np = _bicubic_4x(lr_np)
        bic_grad = _grad_l1(bic_np)

        # Detect 8-bit pre-stretched Copernicus Browser exports (median > 0.25) vs linear 16-bit L2A reflectance
        already_srgb = float(np.median(bic_np[:3])) > 0.25
        lo_rgb, hi_rgb, lo_nir, hi_nir = _shared_display_bounds(bic_np)

        results = {
            "shape_lr": [int(lr_np.shape[1]), int(lr_np.shape[2])],
            "shape_sr": [int(bic_np.shape[1]), int(bic_np.shape[2])],
            "device": self.device,
            "native_ndvi": render_native_ndvi_b64(lr_np, (bic_np.shape[1], bic_np.shape[2])),
            "models": {
                "normal": {
                    "label": "Native 10m (Bicubic 4x)",
                    "images": render_views_b64(bic_np, lo_rgb, hi_rgb, lo_nir, hi_nir, None, already_srgb=already_srgb),
                    "metrics": compute_input_consistency(bic_np, lr_np, bic_grad),
                    "latency_ms": 0.0,
                }
            },
        }

        sr_mt_cache: Optional[np.ndarray] = None
        for key, path in self.model_paths.items():
            tm0 = time.perf_counter()
            sess = self._open_session(path)
            sr_np = run_tiled_sr(sess, lr_np, lr6_np=lr6_np)
            del sess
            gc.collect()
            if key == "multitemp":
                sr_mt_cache = sr_np.copy()
            ms = (time.perf_counter() - tm0) * 1000.0
            results["models"][key] = self._anchor_and_package(
                key, sr_np, lr_np, bic_np, bic_grad, lo_rgb, hi_rgb, lo_nir, hi_nir, already_srgb, ms
            )
            del sr_np
            gc.collect()

        if self.changeguided_path:
            tm0 = time.perf_counter()
            H_hr, W_hr = bic_np.shape[1], bic_np.shape[2]
            ref_rgb = fetch_esri_t0_rgb(bounds, (H_hr, W_hr), bic_rgb=bic_np[:3])
            if ref_rgb is not None:
                for b in range(3):
                    hl, hh = np.percentile(ref_rgb[b], [2, 98])
                    ll, lh = np.percentile(bic_np[b], [2, 98])
                    if hh - hl > 1e-4:
                        ref_rgb[b] = np.clip((ref_rgb[b] - hl) / (hh - hl) * (lh - ll) + ll, 0.0, 1.0)
                has_real_ref = True
            else:
                ref_rgb = bic_np[:3]
                has_real_ref = False
            sess = self._open_session(self.changeguided_path)
            # Global/smooth LK flow already aligns ref_rgb seamlessly; pass bic_rgb=None to prevent per-tile seam jumps
            sr_cg, chg_np = run_tiled_changeguided(sess, lr_np, ref_rgb, bic_rgb=None, lr6_np=lr6_np)
            del sess
            # Prioritize active 6-frame STAC base (sr_mt_cache) and engrave ChangeGuided walls cleanly without canopy grain
            if sr_mt_cache is not None and has_real_ref:
                delta = (1.0 - chg_np) * (sr_cg - sr_mt_cache)
                delta_clean = 0.75 * delta + 0.25 * _smooth3_delta(delta)
                ndvi_mt = (sr_mt_cache[3] - sr_mt_cache[0]) / (sr_mt_cache[3] + sr_mt_cache[0] + 1e-6)
                urban_w = np.clip((0.50 - ndvi_mt) / 0.16, 0.18, 1.0)[None]
                sr_np = np.clip(sr_mt_cache + 1.20 * delta_clean * urban_w, 0.0, 1.0)
            else:
                sr_np = sr_cg
            del sr_cg, sr_mt_cache
            gc.collect()
            ms = (time.perf_counter() - tm0) * 1000.0
            entry = self._anchor_and_package(
                "changeguided", sr_np, lr_np, bic_np, bic_grad, lo_rgb, hi_rgb, lo_nir, hi_nir, already_srgb, ms
            )
            entry["images"]["change"] = _render_change_b64(chg_np)
            results["models"]["changeguided"] = entry
            del sr_np, chg_np
            gc.collect()

        if include_mamba and self.mamba_path:
            tm0 = time.perf_counter()
            sr_np, self._mamba_model = run_mamba_tiled(self.mamba_path, lr_np, cached_model=self._mamba_model)
            ms = (time.perf_counter() - tm0) * 1000.0
            results["models"]["06c"] = self._anchor_and_package(
                "06c", sr_np, lr_np, bic_np, bic_grad, lo_rgb, hi_rgb, lo_nir, hi_nir, already_srgb, ms
            )
            del sr_np
            gc.collect()

        gc.collect()
        results["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return results
