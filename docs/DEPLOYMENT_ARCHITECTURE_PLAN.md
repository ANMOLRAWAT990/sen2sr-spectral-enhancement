# Live Sentinel-2 Earth Explorer (`10 m → 2.5 m`) — Team Deployment Plan (v2)

**Stack:** React + Vite (Vercel) + FastAPI + ONNX Runtime (Render + Local Laptop Fallback)  
**Models Included:** `04c` (Spectrally Faithful LSGAN), `04d` (Perceptual Sharp LSGAN), `04f` (RaGAN + Pre-ReLU VGG + 2D FFT)

---

## 1. Critical Technical Fixes (Read Before Building)

1. **Sentinel-2 L2A `−1000` Offset (Processing Baseline ≥ 04.00):**
   - Sentinel-2 L2A scenes from 2022 onward include a `+1000` DN offset. The STAC/COG loader **must** read `scale` and `offset` from STAC raster metadata (or apply `max(0, ch − 1000) / 10000`) so colors and NDVI remain physically valid.
2. **Window Size & Latency (`≤ 1.2 km` Cap + Tiling):**
   - A `2.5 km` box at 10 m is `250×250` pixels (not `128×128`). Cap live STAC requests at **`≤ 1.2 km` (`~128×128` LR → `512×512` SR)** and tile larger uploads into `64×64` Hann-window patches.
   - Measure actual latency and peak RAM on Render's target container with real tiles before quoting speed/memory numbers (intermediate 48-channel buffers on `512×512` outputs can be several hundred MB).
3. **Client-Side Output `α`-Blending (Not Weight Interpolation):**
   - Because weight interpolation between `04c` and `04f` dipped at `α = 0.25–0.50`, return **`04c` and `04f` PNGs** once from the backend and crossfade `(1−α)·04c + α·04f` **in the browser** — dragging the `α` slider costs zero server inference.
4. **ONNX Export Equivalence:**
   - Export the residual branch (or full `ResidualSR` with bicubic outside/verified) to `.onnx` and assert `max_abs_diff <= 1e-4` against PyTorch on real `64×64` Sentinel-2 patches.
5. **Public API Hardening:**
   - Validate max `bbox` size (`≤ 1.2 km`), cap upload `.zip`/`.tif` file size and inspect zip entries safely, add basic rate-limiting, and restrict CORS strictly to the Vercel frontend domain.

---

## 2. Scientific Honesty & Attribution in the UI

- **Output Disclaimer:** Clearly label enhanced views: *"AI-enhanced synthetic detail (10 m → 2.5 m); not a physical radiometric measurement."*
- **Metrics Card Framing:** Present `LR-Consistency L1`, `Downsampled SAM (°)`, and `Edge Gradient Ratio` accurately as **input-consistency and high-frequency energy checks** (not ground-truth accuracy).
- **NDVI Default:** Compute and display **NDVI from native 10 m Sentinel-2 bands by default** (since SR-derived NDVI is not validated as more precise).
- **Domain Warnings & Attribution:** Note that clouds, snow, water, shadows, and steep mountains are largely outside the US-centric training distribution; credit *"Contains modified Copernicus Sentinel data"* and verify SEN2NAIP weight licensing before public hosting.

---

## 3. Viva-Safe Phased Scope (1–2 Weeks Max)

### Week 1 — Core Viva-Proof App (Zero Single Point of Failure)
- **Pre-rendered Static Indian Presets:** Ship pre-computed PNGs for Graphic Era, Parade Ground, Jollygrant, and Delhi directly in the frontend so the demo works even with **no backend and no Wi-Fi**.
- **Local Laptop FastAPI Fallback:** Run FastAPI locally as a second fallback so Render free-tier cold starts never stall a live demo.
- **Core Controls:** Model switcher (`Normal 10m` / `04c` / `04d` / `04f`), client-side `α` crossfade (`04c ↔ 04f`), before/after swipe slider, and `.zip`/`.tif` upload with `64×64` tiled inference.

### Week 2 — Live STAC Earth Explorer (If Time Permits)
- **Element84 Earth Search STAC + COG Windowed Read:** Pan/zoom Leaflet globe with strict `≤ 1.2 km` box guard, cloud filter, and `EPSG:4326` `ImageOverlay`.
- **Optional Polish (Only if Spare Time):** Place search (Nominatim) and extra view tabs.

---

## 4. Suggested Team Task Split
1. **ONNX Export & Tiled Engine:** Export `04c/04d/04f` → `.onnx`, verify `≤ 1e-4` equivalence vs PyTorch, implement `64×64` Hann-window tiling + input-consistency metrics.
2. **Data & STAC/COG Pipeline:** Handle L2A PB 04.00+ (`-1000` offset) calibration, `.zip`/`.tif` parser, and `≤ 1.2 km` STAC COG windowed fetch.
3. **FastAPI Backend & Render Deploy:** Build `/health`, `/api/zip/enhance`, `/api/stac/enhance` with upload/bbox/rate limits, strict CORS, and real RAM/latency profiling.
4. **React Frontend & Vercel Deploy:** Build top toolbar, pre-rendered Indian presets, client-side `α` crossfade + swipe slider, honest UI disclaimers, and Leaflet `ImageOverlay`.
