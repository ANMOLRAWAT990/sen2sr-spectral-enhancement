"""
Pre-renders all 4 Indian preset .zip files into static JSON files inside
frontend/public/presets/ so the demo works even with zero backend / zero Wi-Fi.
"""

import json
import os

from main import PRESET_META, PRESETS_DIR, engine
from model import extract_zip_bounds, parse_copernicus_zip

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "public", "presets")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    index = []
    for meta in PRESET_META:
        fp = os.path.join(PRESETS_DIR, meta["file"])
        if not os.path.exists(fp):
            print(f"Skipping missing preset: {fp}")
            continue
        with open(fp, "rb") as f:
            raw_bytes = f.read()
        cube = parse_copernicus_zip(raw_bytes)
        bounds = extract_zip_bounds(raw_bytes)
        # Cap static preset size to center <= 160x160 LR (640x640 SR) so JSON stays < 10 MB for Vercel/GitHub
        _, H, W = cube.shape
        if H > 160 or W > 160:
            ch, cw = min(160, H), min(160, W)
            y0, x0 = (H - ch) // 2, (W - cw) // 2
            cube = cube[:, y0 : y0 + ch, x0 : x0 + cw]
        res = engine.process_cube(cube)
        res["source"] = {"type": "preset_static", "id": meta["id"], "name": meta["name"], "center": meta["center"], "bounds": bounds}
        out_json = os.path.join(OUT_DIR, f"{meta['id']}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f)
        index.append({**meta, "bounds": bounds})
        print(f"Pre-rendered {meta['id']} ({res['shape_lr']} -> {res['shape_sr']}) in {res['total_ms']} ms")

    with open(os.path.join(OUT_DIR, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"presets": index}, f, indent=2)
    print(f"Saved {len(index)} static presets to {OUT_DIR}")


if __name__ == "__main__":
    main()
