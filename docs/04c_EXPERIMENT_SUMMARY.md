# Experiment `04c` — Summary & Frozen Checkpoints (`exp_04c_residual_sr`)

**Notebook:** `notebooks/04_finetuning_experiments/04c_Lite_ResidualSR_Cache_And_LSGAN.ipynb`  
**Results / Weights Directory:** `G:/My Drive/Project_Folder/Results/exp_04c_residual_sr/`  
**Status:** Phase 1 complete (6/6 epochs); Phase 2 stopped at **Epoch 10/12** (`CosineAnnealingLR` already decayed below `4.3e-6`). Kept as the **Spectrally Faithful / Zero-Hallucination** model.

---

## 1. Saved Files in `exp_04c_residual_sr/` (Untouched by `04d`)
- `resSR_pre_best.pth` — Best Phase 1 Fidelity `ResidualSR` EMA weights
- `resSR_gan_best.pth` — Best Phase 2 LSGAN `ResidualSR` EMA weights (Epoch 10)
- `resSR_gan_lowsam.pth` — Lowest-SAM Phase 2 fallback checkpoint
- `resSR_p1_v3_state.pth` / `resSR_p2_v3_state.pth` — Full resumable optimizer/scheduler states
- `exp_config.json` — Hyperparameters (`SEED=42, PH1_EPOCHS=6, PH2_EPOCHS=12, SAM_MAX=1.70, LR=5e-5, LAM={l1:1.0, edge:0.2, spec:0.15, cons:0.5, vgg:0.04, adv:0.015}`)
- `val_alpha_blend_tradeoff.csv` & `04c_val_5way_accuracy.csv` — 100-patch validation tables
- `04c_gan_residuals_and_accuracy.png`, `04c_val_5way_comparison.png`, `04c_india_4way_*.png` — Visual & residual attribution figures

---

## 2. Observed Validation Metrics (100 SEN2NAIP Val Patches)
| Model | PSNR (dB) | SSIM | HF-ratio (→1) | LPIPS (↓) | SAM (deg) | NDVI MAE | NDWI MAE | BuiltUp Proxy MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Native 10m (Bicubic 4x) | 38.3873 | 0.8955 | 0.2714 | 0.5690 | 1.7325 | 0.0271 | 0.0223 | 0.0222 |
| 2. Pretrained CNNSR Baseline | 37.4465 | 0.8904 | 0.3795 | 0.4933 | 2.1224 | 0.0360 | 0.0276 | 0.0352 |
| 3. Compound CNNSR | 38.6708 | 0.8979 | 0.2839 | 0.5077 | 1.6748 | 0.0263 | 0.0216 | 0.0208 |
| 4. ResidualSR Fidelity (Phase 1) | 38.4285 | 0.8960 | 0.2760 | 0.5610 | 1.7157 | 0.0267 | 0.0221 | 0.0217 |
| **5. ResidualSR LSGAN (Phase 2, Ep 10)** | **38.5082** | **0.8930** | **0.3568** | **0.4631** | **1.7039** | **0.0262** | **0.0219** | **0.0216** |

- **Exact GAN Impact (`Phase 2` vs `Phase 1`):** `PSNR +0.0797 dB`, `HF-ratio +0.0808`, `LPIPS -0.0979`, `SAM -0.0118°`, `NDVI MAE -0.0005`.
- **Residual Attribution:** `|Phase1 - Bicubic| mean = 0.0006`; `|LSGAN - Phase1| mean = 0.0028` (~4.7× larger along edges/roads/ridges); `|LSGAN - GT| mean = 0.0335`.

---

## 3. Indian Copernicus No-Reference Checks
- `Browser_images_new1.zip`: Fidelity `LR-cons 0.0082 | SAM 0.565° | NDVI 0.0082` → LSGAN `0.0144 | 0.856° | 0.0140`
- `Parade ground.zip`: Fidelity `LR-cons 0.0080 | SAM 0.571° | NDVI 0.0078` → LSGAN `0.0137 | 0.816° | 0.0130`
- `Jollygrant.zip`: Fidelity `LR-cons 0.0059 | SAM 0.421° | NDVI 0.0058` → LSGAN `0.0104 | 0.688° | 0.0115`

---

## 4. Separation from Part 2 (`04d`)
- **`04d` (`04d_Lite_ResidualSR_Perceptual_Sharp_LSGAN.ipynb`) writes strictly to `Results/exp_04d_perceptual_sharp_sr/`**.
- `04d` only **reads** `exp_04c_residual_sr/resSR_pre_best.pth` to warm-start its Phase 1 weights in memory; **nothing inside `exp_04c_residual_sr/` is ever modified or overwritten**.
