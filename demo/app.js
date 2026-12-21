"use strict";

/* Smart Holographic Inspection App.
   Upload / batch / camera inspection through the local run_demo.py API,
   model management, dataset samples, history + dashboard, and reports.
   Visualization layer only — not physical holography hardware. */

const CATEGORIES = [
  "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
  "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
  "wood", "zipper",
];

const state = {
  originalUrl: null,
  overlayUrl: null,
  overlayKind: "overlay",
  result: null,
  layer: "overlay",
  uploadFiles: [],
  inspecting: false,
  currentHistoryId: null,
  currentUrls: null,
  history: [],
  cameraStream: null,
  customFiles: [],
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

function selectedCategory() {
  return $("select-category").value;
}

function selectedVariant() {
  return $("select-variant").value;
}

function selectedPixelThreshold() {
  const raw = $("input-pixel-threshold").value.trim();
  return raw === "" ? null : Number(raw);
}

/* ------------------------------------------------------------------ */
/* Viewer rendering                                                    */
/* ------------------------------------------------------------------ */

function loadImageFile(file, kind) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  if (kind === "original") {
    state.originalUrl = url;
    els.imgOriginal.src = url;
  } else {
    state.overlayUrl = url;
    state.overlayKind = /heatmap/i.test(file.name) ? "heatmap" : "overlay";
    els.imgOverlay.src = url;
    els.imgOverlay.alt =
      state.overlayKind === "heatmap" ? "Anomaly heatmap" : "Anomaly heatmap overlay";
  }
  setStatus(`Loaded ${file.name}.`);
  render();
}

function applyResult(result, urls, historyId) {
  const cacheBust = `?t=${Date.now()}`;
  if (urls) {
    state.currentUrls = urls;
    state.originalUrl = urls.original + cacheBust;
    state.overlayUrl = urls.overlay + cacheBust;
    state.overlayKind = "overlay";
    els.imgOriginal.src = state.originalUrl;
    els.imgOverlay.src = state.overlayUrl;
    els.imgOverlay.alt = "Anomaly heatmap overlay";
  }
  state.result = result;
  state.currentHistoryId = historyId || null;
  state.layer = "overlay";
  if (result && result.category) $("select-category").value = result.category;
  if (result && result.variant) $("select-variant").value = result.variant;
  updateDownloadLinks();
  render();
}

function updateDownloadLinks() {
  const urls = state.currentUrls;
  const setLink = (id, href) => {
    const link = $(id);
    if (href) {
      link.href = href;
      link.classList.remove("disabled");
    } else {
      link.removeAttribute("href");
      link.classList.add("disabled");
    }
  };
  setLink("dl-result", urls ? urls.result : null);
  setLink("dl-overlay", urls ? urls.overlay : null);
  setLink(
    "dl-report",
    state.currentHistoryId ? `/api/report/${state.currentHistoryId}` : null
  );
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
      state.currentHistoryId = null;
      if (result.category) $("select-category").value = result.category;
      if (result.variant) $("select-variant").value = result.variant;
      updateDownloadLinks();
      setStatus(`Loaded ${file.name}: ${result.category || "?"} — ${result.decision || "?"}.`);
      render();
    })
    .catch((error) => setStatus(`Could not load result JSON: ${error.message}`));
}

async function loadSampleOutputs() {
  setStatus("Loading demo sample...");
  try {
    const fetchFile = async (name) => {
      const response = await fetch(`sample/${name}`, { cache: "no-store" });
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      const blob = await response.blob();
      return new File([blob], name, { type: blob.type });
    };
    const [original, overlay, result] = await Promise.all([
      fetchFile("original.png"),
      fetchFile("overlay.png"),
      fetchFile("result.json"),
    ]);
    loadImageFile(original, "original");
    loadImageFile(overlay, "overlay");
    loadResultFile(result);
  } catch (error) {
    setStatus(
      `Could not auto-load the demo sample (${error.message}). ` +
        "Upload an image above, or load prediction outputs manually."
    );
    render();
  }
}

function render() {
  const hasOriginal = Boolean(state.originalUrl);
  const hasOverlay = Boolean(state.overlayUrl);
  els.placeholder.hidden = hasOriginal || hasOverlay;

  let showOriginal = false;
  let showOverlay = false;
  if (state.layer === "original") showOriginal = hasOriginal;
  else if (state.layer === "heatmap") showOverlay = hasOverlay;
  else showOverlay = hasOverlay;
  if (!showOriginal && !showOverlay) {
    showOverlay = hasOverlay;
    showOriginal = !hasOverlay && hasOriginal;
  }
  els.imgOriginal.hidden = !showOriginal;
  els.imgOverlay.hidden = !showOverlay;

  document.querySelectorAll(".layer-btn[data-layer]").forEach((button) => {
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

  const score = Number(result.score) || 0;
  const threshold =
    result.threshold === null || result.threshold === undefined
      ? null
      : Number(result.threshold);
  const scaleMax =
    threshold && threshold > 0
      ? Math.max(score, threshold / 0.7)
      : Math.max(score, 1e-9);
  els.scoreFill.style.width = `${Math.min(100, (score / scaleMax) * 100)}%`;
  if (threshold !== null && threshold > 0) {
    els.thresholdMark.hidden = false;
    els.thresholdMark.style.left = `${(threshold / scaleMax) * 100}%`;
  } else {
    els.thresholdMark.hidden = true;
  }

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

/* ------------------------------------------------------------------ */
/* API + async jobs                                                    */
/* ------------------------------------------------------------------ */

async function apiJson(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `Server error (HTTP ${response.status}).`);
  }
  return payload;
}

function showJob(job) {
  $("job-box").hidden = false;
  $("job-status").textContent =
    `${job.description || "Job"} — ${job.status}: ${job.message || ""}`;
  $("job-log").textContent = (job.log || []).slice(-12).join("\n");
  $("job-log").scrollTop = $("job-log").scrollHeight;
  $("job-spinner").classList.toggle(
    "done", job.status === "done" || job.status === "error"
  );
}

async function pollJob(jobId) {
  for (;;) {
    const job = await apiJson(`/api/jobs/${jobId}`);
    showJob(job);
    if (job.status === "done") return job.result;
    if (job.status === "error") throw new Error(job.error || "Job failed.");
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
}

async function submitJob(url, payload) {
  const job = await apiJson(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  showJob(job);
  return pollJob(job.id);
}

function setUploadStatus(message) {
  $("upload-status").textContent = message;
}

function setUploadError(message) {
  const box = $("upload-error");
  box.hidden = !message;
  box.textContent = message || "";
}

/* Presentational: keep the search icon in the Inspect button label. */
const INSPECT_ICON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
  'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
  '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>';

function setInspectLabel(label) {
  $("btn-inspect").innerHTML = INSPECT_ICON + label;
}

function setBusy(busy, label) {
  state.inspecting = busy;
  $("btn-inspect").disabled = busy || !state.uploadFiles.length;
  setInspectLabel(label || "Inspect image");
  $("btn-fit").disabled = busy;
  $("btn-refit").disabled = busy;
}

/* ------------------------------------------------------------------ */
/* Upload / batch / camera                                             */
/* ------------------------------------------------------------------ */

function selectUploadFiles(fileList, autoInspect = false) {
  const files = Array.from(fileList || []).filter((file) =>
    file.type.startsWith("image/")
  );
  if (!files.length) {
    setUploadError("Please choose image files (PNG, JPG, BMP, or WebP).");
    return;
  }
  if (files.length > 20) {
    setUploadError("Batch limit is 20 images at a time.");
    return;
  }
  state.uploadFiles = files;
  $("upload-name").textContent =
    files.length === 1 ? files[0].name : `${files.length} images selected`;
  $("btn-inspect").disabled = state.inspecting;
  setInspectLabel(
    files.length === 1 ? "Inspect image" : `Inspect ${files.length} images`
  );
  setUploadError("");
  setUploadStatus("Ready. Press Inspect, or change category/variant first.");
  loadImageFile(files[0], "original");
  state.layer = "original";
  render();
  if (autoInspect) inspectUpload();
}

async function fileToBase64(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

async function inspectUpload() {
  if (!state.uploadFiles.length || state.inspecting) return;
  const category = selectedCategory();
  const variant = selectedVariant();
  setBusy(true, "Inspecting...");
  setUploadError("");
  try {
    await warnIfFirstFit(category, variant);
    const images = [];
    for (const file of state.uploadFiles) {
      images.push({ filename: file.name, data_base64: await fileToBase64(file) });
    }
    const outcome = await submitJob("/api/jobs/predict", {
      images,
      category,
      variant,
      pixel_threshold: selectedPixelThreshold(),
    });
    handlePredictOutcome(outcome);
  } catch (error) {
    reportInspectionError(error);
  } finally {
    setBusy(false);
    setInspectLabel(
      state.uploadFiles.length > 1
        ? `Inspect ${state.uploadFiles.length} images`
        : "Inspect image"
    );
  }
}

async function warnIfFirstFit(category, variant) {
  try {
    const status = await apiJson(
      `/api/status?category=${encodeURIComponent(category)}` +
        `&variant=${encodeURIComponent(variant)}`
    );
    setUploadStatus(
      status.checkpoint_ready
        ? `Inspecting as ${category} / ${variant}...`
        : `First run for ${category} / ${variant}: fitting and calibrating ` +
            "its model. This can take a few minutes — keep this page open..."
    );
  } catch (_) {
    setUploadStatus("Inspecting...");
  }
}

function handlePredictOutcome(outcome) {
  const results = outcome.results || [];
  if (!results.length) throw new Error("Server returned no results.");
  const first = results[0];
  applyResult(first.result, first.urls, first.history_id);
  renderBatchResults(results);
  const defective = results.filter(
    (item) => item.result.decision === "defective"
  ).length;
  setUploadStatus(
    results.length === 1
      ? `Done: ${first.result.category} — ${first.result.decision} ` +
          `(score ${formatNumber(first.result.score)}).`
      : `Done: ${results.length} images inspected, ${defective} defective. ` +
          "Click a batch result to view it."
  );
  if (outcome.fitted_first_time) {
    setUploadStatus(
      `${$("upload-status").textContent} Model was fitted for the first time.`
    );
  }
  setStatus(`Inspected ${results.length} image(s).`);
  refreshModelStatus();
  refreshHistory();
}

function reportInspectionError(error) {
  setUploadStatus("");
  setUploadError(
    `Inspection failed: ${error.message}\n` +
      "Make sure the app was started with run_demo.bat / scripts/run_demo.py " +
      "so the local inspection server is running."
  );
}

function renderBatchResults(results) {
  const panel = $("batch-panel");
  const grid = $("batch-grid");
  grid.innerHTML = "";
  panel.hidden = results.length < 2;
  results.forEach((item) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "batch-card";
    const decision = item.result.decision || "unknown";
    card.innerHTML = `
      <img src="${item.urls.overlay}?t=${Date.now()}" alt="">
      <span class="batch-name"></span>
      <span class="batch-decision ${decision}">${decision}</span>
      <span class="batch-score">score ${formatNumber(item.result.score)}</span>`;
    card.querySelector(".batch-name").textContent = item.image_name;
    card.addEventListener("click", () => {
      applyResult(item.result, item.urls, item.history_id);
      setStatus(`Viewing ${item.image_name}: ${decision}.`);
    });
    grid.appendChild(card);
  });
}

async function startCamera() {
  setUploadError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setUploadError(
      "Camera is not available in this browser/context. " +
        "Upload an image instead."
    );
    return;
  }
  try {
    state.cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    const video = $("camera-video");
    video.srcObject = state.cameraStream;
    video.hidden = false;
    $("btn-snapshot").disabled = false;
    $("btn-camera-stop").disabled = false;
    setUploadStatus("Camera on. Frame the product, then press Snapshot.");
  } catch (error) {
    setUploadError(
      `Could not start the camera (${error.message}). ` +
        "Check browser camera permission, or upload an image instead."
    );
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
    state.cameraStream = null;
  }
  $("camera-video").hidden = true;
  $("camera-video").srcObject = null;
  $("btn-snapshot").disabled = true;
  $("btn-camera-stop").disabled = true;
}

function snapshotCamera() {
  const video = $("camera-video");
  if (!state.cameraStream || !video.videoWidth) {
    setUploadError("Camera is not ready yet.");
    return;
  }
  const canvas = $("camera-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) {
      setUploadError("Could not capture a camera snapshot.");
      return;
    }
    const file = new File([blob], `camera_${Date.now()}.png`, {
      type: "image/png",
    });
    stopCamera();
    selectUploadFiles([file], true);
  }, "image/png");
}

/* ------------------------------------------------------------------ */
/* Categories + custom products                                        */
/* ------------------------------------------------------------------ */

async function refreshCategories(selectValue) {
  try {
    const payload = await apiJson("/api/categories");
    const select = $("select-category");
    const current = selectValue || select.value;
    select.innerHTML = "";
    (payload.mvtec || CATEGORIES).forEach((category) => {
      const option = document.createElement("option");
      option.value = category;
      option.textContent = category;
      select.appendChild(option);
    });
    (payload.custom || []).forEach((item) => {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent =
        `★ ${item.name} (custom, ${item.reference_count} refs)`;
      select.appendChild(option);
    });
    if ([...select.options].some((option) => option.value === current)) {
      select.value = current;
    }
    const filter = $("filter-category");
    const filterValue = filter.value;
    filter.innerHTML = '<option value="">All categories</option>';
    (payload.categories || CATEGORIES).forEach((category) => {
      const option = document.createElement("option");
      option.value = category;
      option.textContent = category;
      filter.appendChild(option);
    });
    filter.value = filterValue;
  } catch (_) {
    /* Static file mode: MVTec categories are already in the page. */
  }
}

function selectCustomFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) =>
    file.type.startsWith("image/")
  );
  state.customFiles = files;
  $("custom-name-count").textContent = files.length
    ? `${files.length} reference image(s) selected` +
      (files.length < 10 ? " — at least 10 required, 30+ recommended" : "")
    : "No reference images selected";
  $("btn-custom-create").disabled =
    state.inspecting || files.length < 10 || !$("input-custom-name").value.trim();
}

async function createCustomProduct() {
  const name = $("input-custom-name").value.trim();
  if (!name || state.customFiles.length < 10 || state.inspecting) return;
  const variant = selectedVariant();
  setBusy(true, "Creating product...");
  setUploadError("");
  $("custom-status").textContent =
    `Uploading ${state.customFiles.length} reference images and fitting ` +
    `'${name}' (${variant}). This can take a few minutes...`;
  try {
    const images = [];
    for (const file of state.customFiles) {
      images.push({ filename: file.name, data_base64: await fileToBase64(file) });
    }
    const outcome = await submitJob("/api/jobs/custom-product", {
      name,
      variant,
      images,
    });
    $("custom-status").textContent =
      `Custom product ready: ${outcome.name} ` +
      `(${outcome.reference_count} reference images, ${outcome.variant}). ` +
      "It is now selected above — upload an image to inspect it.";
    await refreshCategories(outcome.category);
    refreshModelStatus();
    setStatus(`Custom product '${outcome.name}' fitted and selected.`);
  } catch (error) {
    $("custom-status").textContent = "";
    setUploadError(`Custom product failed: ${error.message}`);
  } finally {
    setBusy(false);
    selectCustomFiles(state.customFiles);
  }
}

/* ------------------------------------------------------------------ */
/* Model management                                                    */
/* ------------------------------------------------------------------ */

async function refreshModelStatus() {
  const box = $("model-status");
  try {
    const status = await apiJson(
      `/api/status?category=${encodeURIComponent(selectedCategory())}` +
        `&variant=${encodeURIComponent(selectedVariant())}`
    );
    const shape = Array.isArray(status.memory_bank_shape)
      ? status.memory_bank_shape.join(" × ")
      : "—";
    const fingerprint = status.fingerprint
      ? `${String(status.fingerprint).slice(0, 12)}...`
      : "—";
    box.innerHTML = status.checkpoint_ready
      ? `<span class="ready">● Checkpoint ready</span><br>` +
        `${status.category} / ${status.variant} · seed ${status.seed ?? "—"}<br>` +
        `Threshold: ${formatNumber(status.threshold)} · ` +
        `Memory bank: ${shape}<br>Fingerprint: ${fingerprint}`
      : `<span class="missing">● No checkpoint yet</span><br>` +
        `${status.category} / ${status.variant} will be fitted and ` +
        `calibrated automatically on first inspection, or press Fit model.`;
  } catch (error) {
    box.textContent =
      "Model status unavailable — start the app with run_demo.bat so the " +
      "local server is running.";
  }
}

async function fitModel(refit) {
  if (state.inspecting) return;
  const category = selectedCategory();
  const variant = selectedVariant();
  setBusy(true, refit ? "Refitting..." : "Fitting...");
  setUploadError("");
  setUploadStatus(
    `${refit ? "Refitting" : "Fitting"} ${category} / ${variant}. ` +
      "This can take a few minutes..."
  );
  try {
    const outcome = await submitJob("/api/jobs/fit", { category, variant, refit });
    setUploadStatus(
      outcome.fitted
        ? `Model fitted: ${category} / ${variant}.`
        : `Checkpoint already exists for ${category} / ${variant}; nothing to fit.`
    );
    refreshModelStatus();
  } catch (error) {
    reportInspectionError(error);
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------------ */
/* Dataset samples                                                     */
/* ------------------------------------------------------------------ */

async function loadSamples() {
  const category = selectedCategory();
  const container = $("samples");
  container.innerHTML = '<span class="hint">Loading samples...</span>';
  try {
    const payload = await apiJson(
      `/api/samples?category=${encodeURIComponent(category)}`
    );
    container.innerHTML = "";
    if (!payload.groups.length) {
      container.innerHTML =
        '<span class="hint">No dataset samples found. Place MVTec AD under ' +
        "<code>data/mvtec_ad/</code> first.</span>";
      return;
    }
    payload.groups.forEach((group) => {
      const section = document.createElement("div");
      section.className = "sample-group";
      const heading = document.createElement("h3");
      heading.textContent = `${category} · ${group.defect_type}`;
      section.appendChild(heading);
      const row = document.createElement("div");
      row.className = "sample-row";
      group.images.forEach((image) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "sample-thumb";
        button.innerHTML = `<img src="${image.url}" alt="" loading="lazy"><span></span>`;
        button.querySelector("span").textContent = image.name;
        button.title = `Inspect ${group.defect_type}/${image.name}`;
        button.addEventListener("click", () => inspectSample(image.path));
        row.appendChild(button);
      });
      section.appendChild(row);
      container.appendChild(section);
    });
  } catch (error) {
    container.innerHTML = "";
    const message = document.createElement("span");
    message.className = "hint";
    message.textContent = `Could not load samples: ${error.message}`;
    container.appendChild(message);
  }
}

async function inspectSample(path) {
  if (state.inspecting) return;
  const category = selectedCategory();
  const variant = selectedVariant();
  setBusy(true, "Inspecting...");
  setUploadError("");
  try {
    await warnIfFirstFit(category, variant);
    const outcome = await submitJob("/api/jobs/sample", {
      path,
      category,
      variant,
      pixel_threshold: selectedPixelThreshold(),
    });
    handlePredictOutcome(outcome);
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (error) {
    reportInspectionError(error);
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------------ */
/* History + dashboard                                                 */
/* ------------------------------------------------------------------ */

function renderDashboard(dashboard) {
  if (!dashboard) return;
  $("dash-total").textContent = dashboard.total;
  $("dash-good").textContent = dashboard.good;
  $("dash-defective").textContent = dashboard.defective;
  $("dash-rate").textContent =
    dashboard.total > 0
      ? `${(dashboard.defective_rate * 100).toFixed(1)}%`
      : "—";
  $("dash-avg").textContent =
    dashboard.average_score === null || dashboard.average_score === undefined
      ? "—"
      : formatNumber(dashboard.average_score);
  const container = $("dash-per-category");
  container.innerHTML = "";
  const entries = Object.entries(dashboard.per_category || {});
  if (!entries.length) {
    container.innerHTML = '<span class="hint">No inspections yet.</span>';
    return;
  }
  const max = Math.max(...entries.map(([, count]) => count));
  entries.forEach(([category, count]) => {
    const row = document.createElement("div");
    row.className = "category-bar-row";
    row.innerHTML = `
      <span></span>
      <span class="category-bar-track">
        <span class="category-bar-fill" style="display:block;width:${(count / max) * 100}%"></span>
      </span>
      <span>${count}</span>`;
    row.firstElementChild.textContent = category;
    container.appendChild(row);
  });
}

function renderHistory() {
  const decisionFilter = $("filter-decision").value;
  const categoryFilter = $("filter-category").value;
  const body = $("history-body");
  body.innerHTML = "";
  const entries = state.history.filter(
    (entry) =>
      (!decisionFilter || entry.decision === decisionFilter) &&
      (!categoryFilter || entry.category === categoryFilter)
  );
  if (!entries.length) {
    body.innerHTML =
      '<tr><td colspan="9" class="hint">No inspections match.</td></tr>';
    return;
  }
  entries.forEach((entry) => {
    const row = document.createElement("tr");
    const time = entry.timestamp
      ? new Date(entry.timestamp).toLocaleString()
      : "—";
    row.innerHTML = `
      <td><img class="history-thumb" src="${entry.urls.overlay}" alt="" loading="lazy"></td>
      <td></td><td class="history-name"></td><td></td><td></td>
      <td>${formatNumber(entry.score)}</td>
      <td>${formatNumber(entry.threshold)}</td>
      <td><span class="history-decision ${entry.decision || "unknown"}">
        ${entry.decision || "unknown"}</span></td>
      <td><button type="button" class="history-delete">Delete</button></td>`;
    row.children[1].textContent = time;
    row.querySelector(".history-name").textContent = entry.image_name || "—";
    row.children[3].textContent = entry.category || "—";
    row.children[4].textContent = entry.variant || "—";
    row.title = "Click to reload this result";
    row.addEventListener("click", () => reloadHistoryEntry(entry));
    row.querySelector(".history-delete").addEventListener("click", (event) => {
      event.stopPropagation();
      deleteHistoryEntry(entry.id);
    });
    body.appendChild(row);
  });
}

async function reloadHistoryEntry(entry) {
  try {
    const result = await apiJson(entry.urls.result);
    applyResult(result, entry.urls, entry.id);
    setStatus(
      `Reloaded ${entry.image_name}: ${entry.decision} ` +
        `(score ${formatNumber(entry.score)}).`
    );
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (error) {
    setUploadError(`Could not reload history entry: ${error.message}`);
  }
}

async function deleteHistoryEntry(entryId) {
  try {
    const payload = await apiJson(`/api/history/${entryId}`, { method: "DELETE" });
    state.history = state.history.filter((entry) => entry.id !== entryId);
    renderDashboard(payload.dashboard);
    renderHistory();
  } catch (error) {
    setUploadError(`Could not delete history entry: ${error.message}`);
  }
}

async function refreshHistory() {
  try {
    const payload = await apiJson("/api/history");
    state.history = payload.entries || [];
    renderDashboard(payload.dashboard);
    renderHistory();
  } catch (_) {
    /* Static file mode: history needs the local server. */
  }
}

/* ------------------------------------------------------------------ */
/* Manual loading + drag & drop                                        */
/* ------------------------------------------------------------------ */

function classifyDroppedFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".json")) return "result";
  if (name.includes("heatmap") || name.includes("overlay")) return "overlay";
  if (file.type.startsWith("image/")) return "original";
  return null;
}

/* ------------------------------------------------------------------ */
/* Wiring                                                              */
/* ------------------------------------------------------------------ */

const uploadZone = $("upload-zone");
uploadZone.addEventListener("click", () => $("input-upload").click());
uploadZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    $("input-upload").click();
  }
});
["dragenter", "dragover"].forEach((name) => {
  uploadZone.addEventListener(name, (event) => {
    event.preventDefault();
    uploadZone.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((name) => {
  uploadZone.addEventListener(name, (event) => {
    event.preventDefault();
    uploadZone.classList.remove("drag-over");
  });
});
uploadZone.addEventListener("drop", (event) => {
  selectUploadFiles(event.dataTransfer.files, true);
});
$("input-upload").addEventListener("change", (event) => {
  selectUploadFiles(event.target.files);
});
$("btn-inspect").addEventListener("click", inspectUpload);
$("btn-camera").addEventListener("click", startCamera);
$("btn-snapshot").addEventListener("click", snapshotCamera);
$("btn-camera-stop").addEventListener("click", stopCamera);
const customZone = $("custom-zone");
customZone.addEventListener("click", () => $("input-custom-images").click());
customZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    $("input-custom-images").click();
  }
});
["dragenter", "dragover"].forEach((name) => {
  customZone.addEventListener(name, (event) => {
    event.preventDefault();
    customZone.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((name) => {
  customZone.addEventListener(name, (event) => {
    event.preventDefault();
    customZone.classList.remove("drag-over");
  });
});
customZone.addEventListener("drop", (event) => {
  selectCustomFiles(event.dataTransfer.files);
});
$("input-custom-images").addEventListener("change", (event) => {
  selectCustomFiles(event.target.files);
});
$("input-custom-name").addEventListener("input", () => {
  selectCustomFiles(state.customFiles);
});
$("btn-custom-create").addEventListener("click", createCustomProduct);
$("btn-fit").addEventListener("click", () => fitModel(false));
$("btn-refit").addEventListener("click", () => fitModel(true));
$("btn-samples").addEventListener("click", loadSamples);
$("btn-history-refresh").addEventListener("click", refreshHistory);
$("filter-decision").addEventListener("change", renderHistory);
$("filter-category").addEventListener("change", renderHistory);
$("select-category").addEventListener("change", refreshModelStatus);
$("select-variant").addEventListener("change", refreshModelStatus);

$("input-original").addEventListener("change", (event) => {
  loadImageFile(event.target.files[0], "original");
});
$("input-overlay").addEventListener("change", (event) => {
  loadImageFile(event.target.files[0], "overlay");
});
$("input-result").addEventListener("change", (event) => {
  loadResultFile(event.target.files[0]);
});

document.querySelectorAll(".layer-btn[data-layer]").forEach((button) => {
  button.addEventListener("click", () => {
    state.layer = button.dataset.layer;
    if (state.layer === "heatmap" && state.currentUrls) {
      state.overlayUrl = `${state.currentUrls.heatmap}?t=${Date.now()}`;
      els.imgOverlay.src = state.overlayUrl;
      els.imgOverlay.alt = "Anomaly heatmap";
    } else if (state.layer === "overlay" && state.currentUrls) {
      state.overlayUrl = `${state.currentUrls.overlay}?t=${Date.now()}`;
      els.imgOverlay.src = state.overlayUrl;
      els.imgOverlay.alt = "Anomaly heatmap overlay";
    }
    render();
  });
});

["toggle-scan", "toggle-markers"].forEach((id) => {
  $(id).addEventListener("change", render);
});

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
  const ordinaryImages = files.filter(
    (file) =>
      file.type.startsWith("image/") &&
      !/original|overlay|heatmap/i.test(file.name)
  );
  if (ordinaryImages.length === files.length) {
    selectUploadFiles(files, true);
    return;
  }
  let loaded = 0;
  files.forEach((file) => {
    const kind = classifyDroppedFile(file);
    if (kind === "result") loadResultFile(file);
    else if (kind === "overlay") loadImageFile(file, "overlay");
    else if (kind === "original") loadImageFile(file, "original");
    else return;
    loaded += 1;
  });
  if (!loaded) {
    setStatus("Dropped files were not recognized (expected images + result JSON).");
  }
});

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
refreshCategories().then(refreshModelStatus);
refreshHistory();

if (new URLSearchParams(window.location.search).get("sample") === "1") {
  loadSampleOutputs();
}
