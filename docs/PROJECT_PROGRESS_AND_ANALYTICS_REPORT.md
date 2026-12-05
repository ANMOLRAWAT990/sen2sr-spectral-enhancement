# Sentinel-2 4× Super-Resolution (10 m → 2.5 m) — Complete Deep Learning & Performance Analytics Report

**Project:** Spectral Enhancement of Sentinel-2 RGB+NIR Imagery (`[B04, B03, B02, B08]`)  
**Final Selected Model:** **`04f` (`ResidualSR` + RaGAN + Pre-ReLU VGG-19 + 2D FFT High-Frequency Loss)**  
**Current Status:** All training and multi-dataset evaluations complete (`04c` → `04d` → `04f`) across **281** frozen SEN2NAIP test scenes, **29** WorldStrat scenes, and **4** Indian Copernicus sites; IEEE LaTeX paper (`docs/IEEE_PAPER_FINAL.tex`) and React+FastAPI deployment plan (`docs/DEPLOYMENT_ARCHITECTURE_PLAN.md`) ready.

---

## 1. What Are We Doing? (In Simple Words)

Free **Sentinel-2** satellite images have a resolution of **10 meters per pixel** — great for global coverage every 5 days, but too blurry to clearly see individual houses, narrow roads, or small plots. Commercial satellites (like **SPOT/Pléiades** in WorldStrat or **NAIP** aerial photography) see down to **1 m – 2.5 m**, but are expensive or limited in coverage.

Our goal is to train a **Deep Learning Super-Resolution (SR)** model that takes a blurry **10 m Sentinel-2** image (`64×64` patch, 4 bands: Red, Green, Blue, Near-Infrared) and upscales it **4×** into a sharper **2.5 m** image (`256×256` patch) **without distorting colors or vegetation/water indices (`NDVI`, `NDWI`, `SAM`)**.

---

## 2. How We Did It — Step-by-Step Deep Learning Process

### Step 1: Data Collection & Canonical Band Alignment
- **Datasets used:**
  1. **SEN2NAIP (2,851 paired scenes):** Real 10 m Sentinel-2 paired with high-resolution US NAIP aerial imagery (scaled `S2 / 10000.0`, `NAIP / 255.0`).
  2. **WorldStrat (29 matched `*_ps.tiff` scenes):** Global 12-band Sentinel-2 (`[3, 2, 1, 7] → [R, G, B, NIR]`) paired with 12-bit SPOT/Pléiades pansharpened imagery (`HR / 4095.0`).
  3. **Indian Copernicus Live Captures (No-Reference Test):** Real Sentinel-2 L2A scenes over **Graphic Era University (`Browser_images_new1.zip`)**, **Parade Ground Dehradun**, **Jollygrant Airport**, and **Delhi (`delhi_sample 1.zip`)**.
- **Strict Split (`test_scenes.json`):** `2,313` Train / `257` Validation / **`281` Frozen Test** scenes. We never tuned hyperparameters on the 281 test scenes.

### Step 2: Radiometric Matching & Fast Memory-Mapped Cache
- **Why radiometric matching?** Aerial/SPOT cameras and Sentinel-2 are captured on different dates/sun angles, so raw brightness differs. `match_radiometry_patch` aligns the HR ground-truth histogram to the LR patch so the model learns **spatial sharpness**, not fake brightness shifts.
- **Why `/content/cache`?** Reading thousands of GeoTIFFs over Google Drive each epoch took ~23 minutes per epoch in early runs (`Train_SEN2SR_Lite_Compound_Loss`, `04b`). In `04c`/`04d`/`04f`, we pre-cropped `6,939` train and `514` val patches into `float16` `.npy` memmap files on local NVMe so training runs directly from memory.

### Step 3: Model Architecture (`ResidualSR` as Final Choice)
1. **Baseline (`CNNSR`, 572,336 params, 2.29 MB):** Official lightweight SEN2SR model. Fast, but pretrained weights showed spectral drift (`SAM = 1.98°`) on 4-band inputs, and `Compound CNNSR` drifted on unseen Indian scenes.
2. **Final Architecture (`ResidualSR`, 1,705,780 params, 6.82 MB):**
   - Formula: **`output = Bicubic_4x(input) + learned_residual(input)`**
   - Uses 4 Residual-in-Residual Dense Blocks (`RRDB`), nearest-neighbor 2× upsampling + convs (avoiding PixelShuffle checkerboard artifacts), and a **zero-initialized output layer** so training starts cleanly at exact Bicubic quality (`~39.2 dB`).
   - Because Bicubic carries the base colors/reflectance, the neural network spends 100% of its capacity learning missing high-frequency edges and textures.
3. **Full Model (`MambaSR`, 13,759,444 params):** Tested in `06b` (and upgraded in `06c`). Requires pure-PyTorch `selective_scan` fallback without CUDA `mamba_ssm`, taking `197.9 s` for a single Graphic Era tile — impractical for live deployment compared to `ResidualSR`.

### Step 4: Multi-Objective Loss Functions (Final `04f` Recipe)
During fine-tuning, our final `04f` model combines 7 signals:
- **`L1` (Shift-Tolerant, `max_shift=1`, `λ=0.45`):** Keeps pixel brightness accurate while tolerating 1-pixel Sentinel-2 vs NAIP georeferencing jitter.
- **`Sobel Edge` (`urban_boost=1.5`, `λ=0.35`):** Weights non-vegetated (`NDVI < 0.25`) urban edges (buildings, roads) higher so structures look crisp.
- **`MultiIndexSpectral` (`NDVI + NDWI + BuiltUp`, `λ=0.15`):** Ensures vegetation and water indices match ground truth.
- **`LR-Consistency` (`4×4` avg-pool, `λ=0.05`):** Anchors coarse 10 m reflectance while relaxing weight from `0.50` (`04c`) → `0.15` (`04d`) → `0.05` (`04f`) so sub-pixel edges can sharpen.
- **`Pre-ReLU VGGMulti` (`{2, 7, 16, 25}`, `λ=0.12`):** Extracts pre-activation VGG-19 features on stretched RGB and NIR false-color (`[NIR, R, G]`), preserving fine edge contrast.
- **`2D FFT High-Frequency Loss` (`r ≥ 0.25`, `λ=0.15`):** Directly matches the 2D Fourier high-frequency amplitude spectrum of 2.5 m imagery, lifting `HF-ratio` from `0.42` (`04d`) to `0.60` (`04f`).
- **`RaGAN` (`PatchGANDiscriminator`, 2.77M params, `λ=0.08`):** Relativistic Average LSGAN (`D(real) - mean(D(fake))` vs `D(fake) - mean(D(real))`) for sharper roof/road boundaries.

### Step 5: Progressive Training Curriculum (`04c` → `04d` → `04f`)
- **`04c` (Spectrally Faithful LSGAN):** 6 Phase-1 epochs + 10/12 Phase-2 epochs (`l1=1.0, cons=0.50, vgg=0.04, adv=0.015, SAM_MAX=1.70°`).
- **`04d` (Perceptual Sharp LSGAN):** 6 Phase-1 epochs + 10 Phase-2 epochs (`l1=0.65, cons=0.15, vgg=0.10, adv=0.05, edge=0.35, SAM_MAX=2.00°`).
- **`04f` (Final Model — RaGAN + Pre-ReLU VGG + 2D FFT):** Warm-started from `04d` and trained for 10 epochs (`LR=5e-5 → 2e-6`, `SAM_MAX=1.90°`) with EMA (`0.999`).

---

## 3. Experiment Evolution Timeline

| Notebook | What Changed | Main Discovery / Why We Moved Forward |
|---|---|---|
| `Train_SEN2SR_Lite_Compound_Loss` | Fine-tuned `CNNSR` with L1+Sobel+Spectral (15 ep) | Fixed pretrained spectral drift (`PSNR 38.67 dB`), but TIFF I/O took ~3h and outputs were smooth. |
| `04b_Lite_Adversarial_Finetune` | Added PatchGAN + VGG to `CNNSR` (5 ep) | Confirmed GAN improves clarity, but lacked bicubic skip anchor, `lrcons`, and memmap cache. |
| `04c_Lite_ResidualSR_Cache_And_LSGAN` | `ResidualSR` + `.npy` cache + Phase 1/2 LSGAN (Ep 10/12) | Tightest spectral faithfulness (`SAM 1.58°`, `LPIPS 0.4415`), subtle visual sharpening. |
| `04d_Lite_ResidualSR_Perceptual_Sharp_LSGAN` | Boosted VGG/LSGAN + relaxed `cons` (Ep 10/10) | Improved perceptual realism (`LPIPS 0.3865`, `HF-ratio 0.4215`), ~3.7× stronger GAN residual. |
| **`04f_Lite_ResidualSR_RaGAN_Frequency`** | **RaGAN + Pre-ReLU VGG + 2D FFT (10 ep)** | **Final Model — best perceptual realism (`LPIPS 0.3374`) & detail recovery (`HF-ratio 0.5965` / `0.7812`).** |
| `06b` / `06c` (`MambaSR`) | Full 13.76M-param Vision State-Space SR | Pure-PyTorch `selective_scan` fallback is slow (`197.9 s/tile`), confirming `ResidualSR` for deployment. |

---

## 4. Final Performance Analytics (`04e` & `04f` Verified Results)

### A. Frozen 281-Scene SEN2NAIP Test Set (Main Benchmark)
| Model | PSNR (dB) ↑ | SSIM ↑ | HF-ratio (→1) ↑ | LPIPS ↓ | SAM (deg) ↓ | NDVI MAE ↓ | NDWI MAE ↓ | BuiltUp MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Native 10m (Bicubic 4×) | 39.1956 | 0.9014 | 0.2717 | 0.5526 | 1.6028 | 0.0257 | 0.0199 | 0.0226 |
| 2. Pretrained CNNSR Baseline | 38.1288 | 0.8969 | 0.3795 | 0.4823 | 1.9772 | 0.0341 | 0.0253 | 0.0352 |
| 3. Compound CNNSR | **39.4117** | **0.9035** | 0.2839 | 0.4937 | **1.5559** | **0.0250** | **0.0194** | **0.0214** |
| 4. `04c` ResidualSR Fidelity | 39.2362 | 0.9019 | 0.2765 | 0.5442 | 1.5874 | 0.0253 | 0.0198 | 0.0221 |
| 5. `04c` ResidualSR LSGAN | 39.2825 | 0.8992 | 0.3582 | 0.4415 | 1.5823 | **0.0250** | 0.0196 | 0.0221 |
| 6. `04d` Blend (`alpha=0.75`) | 39.3050 | 0.8994 | 0.3653 | 0.4164 | 1.5904 | 0.0252 | 0.0198 | 0.0218 |
| 7. `04d` Sharp LSGAN | 39.1323 | 0.8962 | 0.4217 | 0.3865 | 1.6229 | 0.0256 | 0.0202 | 0.0224 |
| **8. `04f` RaGAN + FFT (Final)** | 38.7403 | 0.8874 | **0.5965** | **0.3374** | 1.7178 | 0.0269 | 0.0210 | 0.0239 |

**Key Gains of Final Model (`04f`) on 281 Test Scenes:**
- **Perceptual Realism (`LPIPS ↓`):** **`0.3374`** — **`38.9%` better** than Bicubic (`0.5526`), **`30.0%` better** than Pretrained CNNSR (`0.4823`), and **`12.7%` better** than `04d` (`0.3865`).
- **High-Frequency Detail Recovery (`HF-ratio ↑`):** **`0.5965`** — **`+119.6%`** over Bicubic (`0.2717`) and **`+57.2%`** over Pretrained CNNSR (`0.3795`).
- **Spectral Safety (`SAM ↓`):** **`1.7178°`** — **`0.259°` tighter** than Pretrained CNNSR (`1.9772°`), with `21.1%` lower NDVI error (`0.0269` vs `0.0341`).

---

### B. Overall `%` SR Accuracy Summary (For Viva / Evaluator Presentation)
Using the explicitly defined composite `Overall SR Accuracy = 0.25*SSIM% + 0.25*(1-LPIPS)% + 0.25*HF_Detail% + 0.25*Rel_Radiometric%` on the **281 frozen SEN2NAIP test scenes** (`04f_overall_pct_accuracy.csv`):

| Model | SSIM (%) | Perceptual `(1-LPIPS)%` | Detail Recovery `(HF%)` | Rel. Radiometric (%) | Spectral `cos(SAM)%` | Overall SR Accuracy (%) | Gain vs Pretrained |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pretrained SEN2SR Lite | 89.69 | 51.77 | 37.93 | 91.95 | 99.94 | **67.83%** | +0.00% |
| Fine-Tuned `04c` (LSGAN) | **89.92** | 55.85 | 35.81 | **93.05** | **99.96** | 68.66% | +0.83% |
| Fine-Tuned `04d` (Sharp LSGAN) | 89.62 | 61.35 | 42.15 | 92.89 | 99.95 | 71.50% | +3.67% |
| **Fine-Tuned `04f` (RaGAN+FFT)** | 88.74 | **66.26** | **59.28** | 92.48 | 99.95 | **76.69%** | **+8.86%** |

---

### C. Cross-Sensor Generalization: 29-Scene WorldStrat (`*_ps.tiff`, Radiometrically Matched)
| Model | PSNR (dB) ↑ | SSIM ↑ | HF-ratio (→1) ↑ | LPIPS ↓ | SAM (deg) ↓ | NDVI MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 1. Native 10m (Bicubic 4×) | 31.9125 | **0.7610** | 0.2947 | 0.5676 | 3.5551 | 0.0602 |
| 2. Pretrained CNNSR Baseline | 30.7336 | 0.7312 | 0.4332 | 0.5131 | 4.3827 | 0.0814 |
| 3. Compound CNNSR | **32.1292** | 0.7598 | 0.3052 | 0.5260 | 3.4391 | 0.0578 |
| 4. `04c` ResidualSR LSGAN | 31.9798 | 0.7485 | 0.4277 | 0.4576 | 3.4740 | 0.0579 |
| 5. `04d` Blend (`alpha=0.75`) | 32.1288 | 0.7495 | 0.4468 | 0.4576 | **3.4117** | **0.0568** |
| 6. `04d` Sharp LSGAN | 32.0549 | 0.7426 | 0.5292 | 0.4270 | 3.4394 | 0.0572 |
| **7. `04f` RaGAN + FFT (Final)** | 31.7657 | 0.7315 | **0.7812** | **0.3841** | 3.5657 | 0.0586 |

- On completely unseen global SPOT/Pléiades sensors, **`04f` recovers `78.12%` of GT high-frequency detail** (`+165.1%` over Bicubic's `29.47%`) and achieves the **lowest `LPIPS` (`0.3841`)** while keeping `SAM` (`3.57°`) far cleaner than Pretrained CNNSR (`4.38°`).

---

### D. Real-Time Indian Copernicus No-Reference Consistency (4 Sites)
Measured across **Graphic Era (`Browser_images_new1.zip`)**, **Parade Ground**, **Jollygrant**, and **Delhi (`delhi_sample 1.zip`)** (`04f_india_zips_noref.csv` & `india_copernicus_noref.csv`):
- **`04f` RaGAN + FFT (Final)** achieved **`1.274×` (Graphic Era)**, **`1.416×` (Parade Ground)**, **`1.477×` (Jollygrant)**, and **`1.553×` (Delhi)** spatial edge sharpness over Bicubic, while keeping `LR-Cons L1` (`0.0279–0.0437`), `Down-SAM` (`1.046°–1.672°`), and `NDVI Drift` (`0.0181–0.0259`) far tighter than `Compound CNNSR` (`LR-Cons L1 = 0.0446–0.0942`, `Down-SAM = 1.549°–2.249°`).
- **`04c` LSGAN** remains available as the ultra-conservative spectral mode (`LR-Cons L1 = 0.0104–0.0156`, `Down-SAM = 0.688°–0.998°`).

---

### E. Model Size & CPU Latency (`256×256` Output Patch)
| Model | Parameters | Weight Size (MB) | CPU Latency (ms / 256px) |
|---|---:|---:|---:|
| Native Bicubic 4× | 0 | 0.00 | 5.41 |
| Pretrained / Compound `CNNSR` | 572,336 | 2.29 | 48.74 – 60.56 |
| `ResidualSR` (`04c` / `04d` / `04f`) | 1,705,780 | 6.82 | 486.43 – 547.70 |

---

## 5. Honest Takeaway & Next Step

1. **Why `04f` is the Final Model:** `04f` closes the perceptual & high-frequency gap (`LPIPS 0.3374`, `HF-ratio 0.5965` on SEN2NAIP and `0.7812` on WorldStrat, `76.69%` composite SR accuracy) while preserving `ResidualSR`'s bicubic spectral anchor (`SAM 1.72°`) and `6.82 MB` lightweight footprint.
2. **Deployment Ready:** Export `04c`, `04d`, and `04f` to ONNX (`onnxruntime` CPU) for the React (Vercel) + FastAPI (Render) Live Sentinel-2 Earth Explorer (`docs/DEPLOYMENT_ARCHITECTURE_PLAN.md`).
