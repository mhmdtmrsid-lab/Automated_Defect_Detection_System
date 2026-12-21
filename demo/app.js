"use strict";

/* Smart Holographic Inspection Viewer.
   Loads original.png / overlay.png (or heatmap.png) / result.json exported
   by scripts/predict.py and renders them in a holographic-style panel.
   Visualization layer only — not physical holography hardware. */

const state = {
  originalUrl: null,
  overlayUrl: null,
  overlayKind: "overlay", // "overlay" | "heatmap"
  result: null,
  layer: "overlay",
};

const $ = (id) => document.getElementById(id);
const els = {
  stage: $("stage"),
  panel: $("holo-panel"),
  frame: $("image-frame"),
  imgOriginal: $("img-original"),
  imgOverlay: $("img-overlay"),
  placeholder: $("placeholder"),
  scanline: $("scanline"),
  bbox: $("bbox"),
  peak: $("peak"),
  status: $("status"),
  decision: $("decision"),
  scoreFill: $("score-fill"),
  thresholdMark: $("threshold-mark"),
};

function setStatus(message) {
  els.status.textContent = message;
}

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

function loadImageFile(file, kind) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  if (kind === "original") {
    if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
    state.originalUrl = url;
    els.imgOriginal.src = url;
  } else {
    if (state.overlayUrl) URL.revokeObjectURL(state.overlayUrl);
    state.overlayUrl = url;
    state.overlayKind = /heatmap/i.test(file.name) ? "heatmap" : "overlay";
    els.imgOverlay.src = url;
    els.imgOverlay.alt =
      state.overlayKind === "heatmap" ? "Anomaly heatmap" : "Anomaly heatmap overlay";
  }
  setStatus(`Loaded ${file.name}.`);
  render();
}

function loadResultFile(file) {
  if (!file) return;
  file
    .text()
    .then((text) => {
      const result = JSON.parse(text);
      if (typeof result !== "object" || result === null || !("score" in result)) {
        throw new Error("JSON does not look like a predict.py result (no score).");
      }
      state.result = result;
      setStatus(`Loaded ${file.name}: ${result.category || "?"} — ${result.decision || "?"}.`);
      render();
    })
    .catch((error) => setStatus(`Could not load result JSON: ${error.message}`));
}

function classifyDroppedFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".json")) return "result";
  if (name.includes("heatmap") || name.includes("overlay")) return "overlay";
  if (name.startsWith("image/") || file.type.startsWith("image/")) return "original";
  return null;
}

function render() {
  const hasOriginal = Boolean(state.originalUrl);
  const hasOverlay = Boolean(state.overlayUrl);
  els.placeholder.hidden = hasOriginal || hasOverlay;

  // Layer selection: overlay layer falls back to whichever image exists.
  let showOriginal = false;
  let showOverlay = false;
  if (state.layer === "original") showOriginal = hasOriginal;
  else if (state.layer === "heatmap") showOverlay = hasOverlay;
  else showOverlay = hasOverlay; // overlay is the default view
  if (!showOriginal && !showOverlay) {
    showOverlay = hasOverlay;
    showOriginal = !hasOverlay && hasOriginal;
  }
  els.imgOriginal.hidden = !showOriginal;
  els.imgOverlay.hidden = !showOverlay;

  document.querySelectorAll(".layer-btn").forEach((button) => {
    button.classList.toggle("active", button.dataset.layer === state.layer);
  });

  els.scanline.classList.toggle("running", $("toggle-scan").checked);
  renderResult();
}

function renderResult() {
  const result = state.result;
  const markersOn = $("toggle-markers").checked;

  if (!result) {
    els.decision.textContent = "—";
    els.decision.className = "decision";
    els.bbox.hidden = true;
    els.peak.hidden = true;
    return;
  }

  const decision = result.decision || "unknown";
  els.decision.textContent = decision;
  els.decision.className = `decision ${decision}`;

  $("m-category").textContent = result.category || "—";
  $("m-variant").textContent = result.variant || "—";
  $("m-score").textContent = formatNumber(result.score);
  $("m-threshold").textContent =
    result.threshold === null || result.threshold === undefined
      ? "not calibrated"
      : formatNumber(result.threshold);
  $("m-pixel-threshold").textContent = formatNumber(result.pixel_threshold);

  const peak = result.peak || {};
  $("m-peak").textContent =
    peak.x === undefined ? "—" : `x=${peak.x}, y=${peak.y}`;

  const bbox = result.bounding_box;
  $("m-bbox").textContent = bbox
    ? `(${bbox.x_min}, ${bbox.y_min}) – (${bbox.x_max}, ${bbox.y_max})`
    : "none above pixel threshold";
  $("m-pixels").textContent = bbox ? String(bbox.pixel_count) : "0";

  $("footer-category").textContent = `category: ${result.category || "—"}`;
  $("footer-variant").textContent = `variant: ${result.variant || "—"}`;
  $("footer-image").textContent = `image: ${result.image || "—"}`;

  // Score bar scaled so the threshold (when present) sits at 70%.
  const score = Number(result.score) || 0;
  const threshold = result.threshold === null || result.threshold === undefined
    ? null
    : Number(result.threshold);
  const scaleMax = threshold && threshold > 0
    ? Math.max(score, threshold / 0.7)
    : Math.max(score, 1e-9);
  els.scoreFill.style.width = `${Math.min(100, (score / scaleMax) * 100)}%`;
  if (threshold !== null && threshold > 0) {
    els.thresholdMark.hidden = false;
    els.thresholdMark.style.left = `${(threshold / scaleMax) * 100}%`;
  } else {
    els.thresholdMark.hidden = true;
  }

  // Markers use normalized coordinates exported by predict.py. The frame
  // is square and the aligned input/map are square, so percentages align.
  if (markersOn && peak.normalized) {
    els.peak.hidden = false;
    els.peak.style.left = `${peak.normalized.x * 100}%`;
    els.peak.style.top = `${peak.normalized.y * 100}%`;
  } else {
    els.peak.hidden = true;
  }

  if (markersOn && bbox && bbox.normalized) {
    const n = bbox.normalized;
    els.bbox.hidden = false;
    els.bbox.style.left = `${n.x_min * 100}%`;
    els.bbox.style.top = `${n.y_min * 100}%`;
    els.bbox.style.width = `${Math.max(0.5, (n.x_max - n.x_min) * 100)}%`;
    els.bbox.style.height = `${Math.max(0.5, (n.y_max - n.y_min) * 100)}%`;
  } else {
    els.bbox.hidden = true;
  }
}

/* ---- wiring ---- */

$("input-original").addEventListener("change", (event) => {
  loadImageFile(event.target.files[0], "original");
});
$("input-overlay").addEventListener("change", (event) => {
  loadImageFile(event.target.files[0], "overlay");
});
$("input-result").addEventListener("change", (event) => {
  loadResultFile(event.target.files[0]);
});

document.querySelectorAll(".layer-btn").forEach((button) => {
  button.addEventListener("click", () => {
    state.layer = button.dataset.layer;
    render();
  });
});

["toggle-scan", "toggle-markers"].forEach((id) => {
  $(id).addEventListener("change", render);
});

/* Drag & drop onto the stage. */
["dragenter", "dragover"].forEach((name) => {
  els.stage.addEventListener(name, (event) => {
    event.preventDefault();
    els.stage.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((name) => {
  els.stage.addEventListener(name, (event) => {
    event.preventDefault();
    els.stage.classList.remove("drag-over");
  });
});
els.stage.addEventListener("drop", (event) => {
  const files = Array.from(event.dataTransfer.files || []);
  if (!files.length) return;
  let loaded = 0;
  files.forEach((file) => {
    const kind = classifyDroppedFile(file);
    if (kind === "result") loadResultFile(file);
    else if (kind === "overlay") loadImageFile(file, "overlay");
    else if (kind === "original") loadImageFile(file, "original");
    else return;
    loaded += 1;
  });
  if (!loaded) setStatus("Dropped files were not recognized (expected PNG/JPG + result JSON).");
});

/* Tilting holographic panel. */
els.stage.addEventListener("mousemove", (event) => {
  if (!$("toggle-tilt").checked) return;
  const rect = els.stage.getBoundingClientRect();
  const relX = (event.clientX - rect.left) / rect.width - 0.5;
  const relY = (event.clientY - rect.top) / rect.height - 0.5;
  els.panel.style.transform =
    `rotateY(${(relX * 14).toFixed(2)}deg) rotateX(${(-relY * 10).toFixed(2)}deg)`;
});
els.stage.addEventListener("mouseleave", () => {
  els.panel.style.transform = "";
});

render();
