"""
ResidualSR inference engine, Copernicus .zip/.tif L2A calibrator,
64x64 Hann-window tiled inference, and input-consistency metrics.
"""

import base64
import io
import math
import os
import re
import time
import zipfile
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class RDB(nn.Module):
    def __init__(self, nf: int = 48, gc: int = 24):
        super().__init__()
        self.c1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.c2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.c3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.c4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.c5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.a = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.a(self.c1(x))
        x2 = self.a(self.c2(torch.cat([x, x1], 1)))
        x3 = self.a(self.c3(torch.cat([x, x1, x2], 1)))
        x4 = self.a(self.c4(torch.cat([x, x1, x2, x3], 1)))
        return x + 0.2 * self.c5(torch.cat([x, x1, x2, x3, x4], 1))


class RRDB(nn.Module):
    def __init__(self, nf: int = 48, gc: int = 24):
        super().__init__()
        self.b = nn.Sequential(RDB(nf, gc), RDB(nf, gc), RDB(nf, gc))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.b(x)


class ResidualSR(nn.Module):
    """out = bicubic(x) + learned residual (1.71M params, nearest-neighbor upsampling)."""

    def __init__(self, in_ch: int = 4, nf: int = 48, gc: int = 24, nb: int = 4):
        super().__init__()
        self.head = nn.Conv2d(in_ch, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.body_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.out = nn.Conv2d(nf, in_ch, 3, 1, 1)
        self.a = nn.LeakyReLU(0.2, True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)
        f = self.head(x)
        f = f + self.body_conv(self.body(f))
        f = self.a(self.up1(F.interpolate(f, scale_factor=2, mode="nearest")))
        f = self.a(self.up2(F.interpolate(f, scale_factor=2, mode="nearest")))
        return base + self.out(self.a(self.hr(f)))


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


def _hann_2d(h: int, w: int, device: torch.device) -> torch.Tensor:
    wy = torch.hann_window(h, periodic=False, device=device).clamp(min=0.05)
    wx = torch.hann_window(w, periodic=False, device=device).clamp(min=0.05)
    return wy[:, None] * wx[None, :]


@torch.no_grad()
def run_tiled_sr(model: nn.Module, lr_np: np.ndarray, device: torch.device, patch: int = 64, stride: int = 48) -> np.ndarray:
    """Reflect-padded Hann-window 4x SR inference for arbitrary HxW tiles."""
    _, H, W = lr_np.shape
    if H <= 96 and W <= 96:
        inp = torch.from_numpy(lr_np)[None].to(device)
        return model(inp).clamp(0.0, 1.0).squeeze(0).cpu().numpy()

    pad_h = max(0, patch - H)
    pad_w = max(0, patch - W)
    inp = torch.from_numpy(lr_np)[None].to(device)
    if pad_h or pad_w:
        inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")
    _, _, Hp, Wp = inp.shape

    out_acc = torch.zeros((1, 4, Hp * 4, Wp * 4), device=device)
    w_acc = torch.zeros((1, 1, Hp * 4, Wp * 4), device=device)
    win = _hann_2d(patch * 4, patch * 4, device)[None, None]

    ys = list(range(0, max(1, Hp - patch + 1), stride))
    if ys[-1] != Hp - patch:
        ys.append(Hp - patch)
    xs = list(range(0, max(1, Wp - patch + 1), stride))
    if xs[-1] != Wp - patch:
        xs.append(Wp - patch)

    for y in ys:
        for x in xs:
            tile = inp[:, :, y : y + patch, x : x + patch]
            sr_t = model(tile).clamp(0.0, 1.0)
            out_acc[:, :, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += sr_t * win
            w_acc[:, :, y * 4 : (y + patch) * 4, x * 4 : (x + patch) * 4] += win

    out = (out_acc / w_acc.clamp(min=1e-6)).clamp(0.0, 1.0)
    return out[:, :, : H * 4, : W * 4].squeeze(0).cpu().numpy()


def compute_input_consistency(sr_np: np.ndarray, lr_np: np.ndarray, bic_grad: float, eps: float = 1e-6) -> Dict[str, float]:
    """Computes honest input-consistency & HF-energy metrics (NOT ground-truth accuracy)."""
    sr_t = torch.from_numpy(sr_np)[None]
    lr_t = torch.from_numpy(lr_np)[None]
    lr_dn = F.avg_pool2d(sr_t, 4)
    lrc = float(F.l1_loss(lr_dn, lr_t).item())
    dot = (lr_dn * lr_t).sum(1)
    den = lr_dn.norm(dim=1) * lr_t.norm(dim=1) + eps
    sam = float((torch.acos((dot / den).clamp(-1 + 1e-6, 1 - 1e-6)).mean() * 180.0 / math.pi).item())
    sr_grad = float((torch.abs(sr_t[:, :, :, 1:] - sr_t[:, :, :, :-1]).mean() + torch.abs(sr_t[:, :, 1:, :] - sr_t[:, :, :-1, :]).mean()).item())
    return {
        "lr_cons_l1": round(lrc, 4),
        "down_sam_deg": round(sam, 3),
        "hf_energy_ratio": round(sr_grad / max(bic_grad, eps), 3),
    }


def _arr_to_b64_png(rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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
        rgb_lin = np.clip(arr_4b[:3].transpose(1, 2, 0) / 0.30, 0.0, 1.0)
        rgb = np.power(rgb_lin, 1.0 / 2.2)
        nir_lin = np.clip(arr_4b[[3, 0, 1]].transpose(1, 2, 0) / 0.35, 0.0, 1.0)
        nir_fc = np.power(nir_lin, 1.0 / 2.2)
    out = {
        "rgb": _arr_to_b64_png((rgb * 255.0).astype(np.uint8)),
        "nir": _arr_to_b64_png((nir_fc * 255.0).astype(np.uint8)),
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
    ndvi_t = torch.from_numpy(ndvi)[None, None]
    ndvi_up = F.interpolate(ndvi_t, size=target_hw, mode="nearest").squeeze().numpy()
    t = np.clip((ndvi_up + 0.2) / 1.0, 0.0, 1.0)  # [-0.2, 0.8] -> [0, 1]
    r = np.clip(1.4 * (1.0 - t), 0.0, 1.0)
    g = np.clip(1.2 * t + 0.15, 0.0, 1.0)
    b = np.clip(0.35 * (1.0 - np.abs(2.0 * t - 1.0)), 0.0, 1.0)
    return _arr_to_b64_png((np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8))


class SREngine:
    def __init__(self, weights_dir: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: Dict[str, nn.Module] = {}
        for key, fn in [("04c", "resSR_04c.pth"), ("04d", "resSR_04d.pth"), ("04f", "resSR_04f.pth")]:
            p = os.path.join(weights_dir, fn)
            if os.path.exists(p):
                m = ResidualSR().to(self.device).eval()
                ck = torch.load(p, map_location=self.device)
                m.load_state_dict(ck.get("ema", ck.get("G", ck)) if isinstance(ck, dict) else ck)
                self.models[key] = m

    def process_cube(self, lr_np: np.ndarray) -> Dict:
        t0 = time.perf_counter()
        lr_t = torch.from_numpy(lr_np)[None].to(self.device)
        with torch.no_grad():
            bic_t = F.interpolate(lr_t, scale_factor=4, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            bic_np = bic_t.squeeze(0).cpu().numpy()
        bic_grad = float((torch.abs(bic_t[:, :, :, 1:] - bic_t[:, :, :, :-1]).mean() + torch.abs(bic_t[:, :, 1:, :] - bic_t[:, :, :-1, :]).mean()).item())

        # Detect 8-bit pre-stretched Copernicus Browser exports (mean > 0.25) vs linear 16-bit L2A reflectance
        already_srgb = float(np.median(bic_np[:3])) > 0.25
        lo_rgb = np.zeros(3, dtype=np.float32)
        hi_rgb = np.ones(3, dtype=np.float32)
        lo_nir = np.zeros(3, dtype=np.float32)
        hi_nir = np.ones(3, dtype=np.float32)

        results = {
            "shape_lr": [int(lr_np.shape[1]), int(lr_np.shape[2])],
            "shape_sr": [int(bic_np.shape[1]), int(bic_np.shape[2])],
            "device": str(self.device),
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

        for key, mod in self.models.items():
            tm0 = time.perf_counter()
            sr_np = run_tiled_sr(mod, lr_np, self.device)
            ms = round((time.perf_counter() - tm0) * 1000.0, 1)
            results["models"][key] = {
                "label": {"04c": "04c Spectral Faithful", "04d": "04d Balanced LSGAN", "04f": "04f Sharpest RaGAN+FFT"}[key],
                "images": render_views_b64(sr_np, lo_rgb, hi_rgb, lo_nir, hi_nir, bic_np, already_srgb=already_srgb),
                "metrics": compute_input_consistency(sr_np, lr_np, bic_grad),
                "latency_ms": ms,
            }

        results["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return results
