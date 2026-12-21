# Smart Holographic Inspection App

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

## One-click usage (recommended)

After the one-time environment setup in the project README and placing
MVTec AD under `data/mvtec_ad/`, **double-click `run_demo.bat`** in the
project root. That is all you need for everyday runs:

- **First run:** fits + calibrates the default `bottle` / `C_highres`
  checkpoint (a few minutes), predicts the default defective bottle image,
  copies the outputs into `demo/sample/`, starts a local server, and opens
  this viewer in your browser with the result already loaded
  (`http://localhost:8000/demo/?sample=1`).
- **Later runs:** the existing checkpoint is reused, so it goes straight to
  prediction and opens the viewer.
- Press **Ctrl+C** in the demo window to stop the server.

In the browser app you can:

- **Upload & inspect** any JPG/PNG/BMP/WebP image — single or batch
  (up to 20) — or capture a camera snapshot, choosing any of the 15
  MVTec AD categories and any ablation variant. Accuracy is best when
  the product, framing, and background resemble that category's
  training images.
- **Custom Product mode:** name a new product and upload good/reference
  photos of it (at least 10, 30+ recommended). They are saved under
  `data/custom/<name>/train/good/`, a checkpoint is fitted + calibrated,
  and the product appears in the Category list for future inspections.
- **Model management:** checkpoint status (threshold, fingerprint,
  memory-bank shape) with Fit/Refit buttons. Fitting/prediction run as
  background jobs with live status and log tail; a category/variant is
  auto-fitted on first inspection.
- **Dataset samples:** browse test images per category/defect type and
  inspect one with a click.
- **History & dashboard:** every inspection is recorded in
  `outputs/app_history.json` (uploads in `outputs/uploads/`, outputs in
  `outputs/predictions/`), with filters, click-to-reload, delete, CSV
  export, and dashboard cards (totals, good/defective, defective rate,
  average score, per-category bars).
- **Reports:** download `result.json`, `overlay.png`, or a
  self-contained HTML inspection report.

The server binds to `127.0.0.1` only — uploads and history never leave
this machine. Stop it with **Ctrl+C** in the demo window (or close the
window).

Launcher options: `--category`, `--variant`, `--image`, `--checkpoint`,
`--port`, `--refit`, `--no-open`, `--no-serve`. From a terminal on any
OS the equivalent is `python scripts/run_demo.py`.

## Manual usage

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
