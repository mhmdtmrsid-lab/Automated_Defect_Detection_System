# Smart Holographic Inspection Viewer

A self-contained static web page (`index.html` + `styles.css` + `app.js`,
no external assets, fonts, or CDNs) that presents PatchCore defect-detection
results in a holographic-style industrial inspection interface: a floating,
tilting panel with a scan animation, peak marker, and bounding box.

> **Honest scope:** this is a *visualization layer* for the AI results.
> It is not physical holography hardware and does not project a real
> hologram. It satisfies the "Smart Holographic" presentation concept in
> software: the inspected product, its anomaly heatmap, and the decision
> are displayed as an interactive holographic-style panel an operator can
> inspect from different angles.

## Exact usage

1. Fit a checkpoint (once per category/variant), with threshold calibration:

   ```powershell
   python scripts/fit_category.py --category bottle --variant C_highres --calibrate
   ```

   This writes `outputs/checkpoints/bottle_C_highres_seed42/`
   (`memory_bank.npy` + `metadata.json`).

2. Run single-image inference:

   ```powershell
   python scripts/predict.py `
       --checkpoint outputs/checkpoints/bottle_C_highres_seed42 `
       --image data/mvtec_ad/bottle/test/broken_large/000.png
   ```

   This writes `outputs/predictions/bottle_000/` containing
   `original.png`, `heatmap.png`, `overlay.png`, `anomaly_map.npy`,
   `result.json`, and `demo.json`.

3. Open the viewer — either double-click `demo/index.html`, or serve the
   repo root with any static server, e.g.:

   ```powershell
   python -m http.server 8000
   # then open http://localhost:8000/demo/
   ```

4. Load the prediction outputs in the viewer:
   - **Original image:** `outputs/predictions/bottle_000/original.png`
   - **Overlay / heatmap image:** `outputs/predictions/bottle_000/overlay.png`
     (or `heatmap.png`)
   - **Result JSON:** `outputs/predictions/bottle_000/result.json`
     (or the identical `demo.json`)

   Alternatively, drag & drop all three files onto the stage at once;
   files are recognized by name (`original*`, `overlay*`/`heatmap*`,
   `*.json`).

## What it displays

- Decision banner: **defective** (score > threshold), **good**
  (score <= threshold), or **unknown** (checkpoint has no calibrated
  threshold).
- Category, variant, anomaly score, threshold, pixel threshold, peak
  location, bounding box, and defect-pixel count from `result.json`.
- Score bar with a white threshold marker.
- Peak marker and bounding-box rectangle positioned with the normalized
  coordinates exported by `scripts/predict.py`, so they stay aligned at
  any display size.
- Layer switcher (Overlay / Original / Heatmap), scan animation toggle,
  mouse-tilt toggle, and marker toggle.

## Notes

- Everything runs locally in the browser; loaded files never leave the
  machine.
- The aligned `original.png` exported by `predict.py` is the resized +
  center-cropped input, matching the anomaly map pixel-for-pixel. Loading
  the raw dataset image instead will misalign the markers.
- If the bounding box is empty, no pixel reached the pixel threshold;
  lower it with `predict.py --pixel-threshold <value>` and reload.
