#!/usr/bin/env python3
"""Integrated local inspection app for Automated Defect Detection.

Double-click ``run_demo.bat`` (Windows) or run ``python scripts/run_demo.py``:
this fits the default checkpoint only when needed, predicts the default
sample image, then serves the Smart Holographic inspection app on
localhost. In the browser you can upload one or many images (or capture
from the camera), pick a category/variant, manage checkpoints, browse
dataset samples, review history/dashboard, and download reports.

Fitting and prediction run as asynchronous jobs with status polling, so
the page always shows progress instead of hanging. The server binds to
127.0.0.1 only; uploads and history never leave this machine.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import functools
import http.server
import io
import json
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "demo" / "sample"
UPLOAD_DIR = PROJECT_ROOT / "outputs" / "uploads"
HISTORY_PATH = PROJECT_ROOT / "outputs" / "app_history.json"
CUSTOM_ROOT = PROJECT_ROOT / "data" / "custom"
MIN_REFERENCE_IMAGES = 10
MAX_REFERENCE_IMAGES = 300
SAMPLE_FILES = ("original.png", "overlay.png", "heatmap.png", "result.json")
CHECKPOINT_FILES = ("memory_bank.npy", "metadata.json")
MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
)
VARIANTS = ("A_baseline", "B_enhance", "C_highres", "D_proposed")
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_BATCH_IMAGES = 20
MAX_REQUEST_BYTES = 120 * 1024 * 1024


class DemoError(Exception):
    """User-facing error with an HTTP status code."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# Paths / checkpoints
# --------------------------------------------------------------------------

def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def is_custom_category(category: str) -> bool:
    return category.startswith("custom/")


def custom_slug(category: str) -> str:
    return category.split("/", 1)[1] if is_custom_category(category) else category


def sanitize_product_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")
    slug = slug[:40].strip("_")
    if not slug or not slug[0].isalnum():
        raise DemoError(
            "Product name must contain letters or numbers, e.g. 'Blue Widget'."
        )
    if slug in MVTEC_CATEGORIES:
        raise DemoError(
            f"'{slug}' is already an MVTec AD category; choose another name."
        )
    return slug


def reference_images(slug: str) -> list[Path]:
    directory = CUSTOM_ROOT / slug / "train" / "good"
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )


def discovered_custom_categories() -> list[dict]:
    categories = []
    if CUSTOM_ROOT.is_dir():
        for directory in sorted(CUSTOM_ROOT.iterdir()):
            if not directory.is_dir():
                continue
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", directory.name):
                continue
            count = len(reference_images(directory.name))
            if count:
                categories.append({
                    "id": f"custom/{directory.name}",
                    "name": directory.name,
                    "reference_count": count,
                })
    return categories


def default_checkpoint(category: str, variant: str) -> Path:
    name = (
        f"custom_{custom_slug(category)}_{variant}_seed42"
        if is_custom_category(category)
        else f"{category}_{variant}_seed42"
    )
    return PROJECT_ROOT / "outputs" / "checkpoints" / name


def checkpoint_is_complete(checkpoint: Path) -> bool:
    return checkpoint.is_dir() and all(
        (checkpoint / name).is_file() for name in CHECKPOINT_FILES
    )


def checkpoint_status(category: str, variant: str, checkpoint: Path) -> dict:
    status: dict = {
        "category": category,
        "variant": variant,
        "checkpoint_ready": checkpoint_is_complete(checkpoint),
        "checkpoint_path": checkpoint.relative_to(PROJECT_ROOT).as_posix()
        if checkpoint.is_relative_to(PROJECT_ROOT)
        else str(checkpoint),
        "threshold": None,
        "fingerprint": None,
        "memory_bank_shape": None,
        "seed": None,
    }
    metadata_path = checkpoint / "metadata.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            status["threshold"] = metadata.get("threshold")
            status["fingerprint"] = metadata.get("fingerprint")
            bank = metadata.get("memory_bank") or {}
            status["memory_bank_shape"] = (
                metadata.get("memory_bank_shape") or bank.get("shape")
            )
            status["seed"] = metadata.get("seed")
        except (OSError, json.JSONDecodeError):
            status["metadata_error"] = "metadata.json could not be read"
    return status


def validate_category(category: str) -> str:
    if category in MVTEC_CATEGORIES:
        return category
    if is_custom_category(category):
        slug = custom_slug(category)
        if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", slug) and reference_images(slug):
            return category
        raise DemoError(
            f"Custom product '{slug}' not found. Create it first with at "
            f"least {MIN_REFERENCE_IMAGES} good reference images."
        )
    raise DemoError(
        f"Unknown category '{category}'. Choose an MVTec AD category or a "
        "custom product (custom/<name>)."
    )


def validate_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise DemoError(
            f"Unknown variant '{variant}'. Choose one of: " + ", ".join(VARIANTS)
        )
    return variant


def validate_pixel_threshold(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        threshold = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise DemoError("Pixel threshold must be a number.") from error
    if threshold < 0:
        raise DemoError("Pixel threshold must be >= 0.")
    return threshold


# --------------------------------------------------------------------------
# Subprocess steps (fit / predict)
# --------------------------------------------------------------------------

def run_step(description: str, command: list[str], capture: bool = False) -> str:
    print(f"\n{description}")
    print("  " + " ".join(command), flush=True)
    try:
        if capture:
            completed = subprocess.run(
                command, cwd=PROJECT_ROOT, capture_output=True, text=True
            )
            output = (completed.stdout or "") + (completed.stderr or "")
            if completed.returncode != 0:
                tail = "\n".join(output.strip().splitlines()[-15:])
                raise DemoError(
                    f"{description} failed (exit code {completed.returncode}).\n{tail}",
                    status=500,
                )
            return output
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        return ""
    except FileNotFoundError as error:
        raise DemoError(
            f"Could not start {command[0]!r}: {error}. Make sure Python and "
            "the project dependencies are installed (see README.md).",
            status=500,
        ) from error
    except subprocess.CalledProcessError as error:
        raise DemoError(
            f"{description} failed with exit code {error.returncode}. "
            "See the demo window output for details.",
            status=500,
        ) from error


def ensure_checkpoint(
    category: str,
    variant: str,
    checkpoint: Path,
    refit: bool = False,
    capture: bool = False,
    log: list[str] | None = None,
) -> bool:
    """Fit + calibrate if needed. Returns True if a fit was performed."""
    if checkpoint_is_complete(checkpoint) and not refit:
        message = f"Checkpoint already exists, skipping fit: {checkpoint}"
        print(message, flush=True)
        if log is not None:
            log.append(message)
        return False
    if checkpoint.exists() and not checkpoint_is_complete(checkpoint) and not refit:
        raise DemoError(
            f"Checkpoint folder exists but is incomplete: {checkpoint}. "
            f"Expected files: {', '.join(CHECKPOINT_FILES)}. "
            "Delete it or use Refit.",
            status=500,
        )
    if is_custom_category(category):
        count = len(reference_images(custom_slug(category)))
        if count < MIN_REFERENCE_IMAGES:
            raise DemoError(
                f"Custom product '{custom_slug(category)}' has {count} "
                f"reference images; at least {MIN_REFERENCE_IMAGES} good "
                "images are required (30+ recommended)."
            )
    message = (
        f"Fitting {category} / {variant} with threshold calibration "
        "(first run for this category/variant can take a few minutes)..."
    )
    print(message, flush=True)
    if log is not None:
        log.append(message)
    fit_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "fit_category.py"),
        "--category", custom_slug(category),
        "--variant", variant,
        "--calibrate",
        "--out-dir", str(checkpoint),
    ]
    if is_custom_category(category):
        fit_command += ["--custom", "--data-dir", str(CUSTOM_ROOT)]
    output = run_step(
        f"Fitting checkpoint for {category}...",
        fit_command,
        capture=capture,
    )
    if log is not None and output.strip():
        log.extend(output.strip().splitlines()[-10:])
    if not checkpoint_is_complete(checkpoint):
        raise DemoError(
            f"Fitting finished but the checkpoint is incomplete: {checkpoint}",
            status=500,
        )
    return True


def run_prediction(
    checkpoint: Path,
    image: Path,
    category: str,
    capture: bool = False,
    pixel_threshold: float | None = None,
    log: list[str] | None = None,
) -> Path:
    prediction_dir = (
        PROJECT_ROOT / "outputs" / "predictions" / f"{category}_{image.stem}"
    )
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "predict.py"),
        "--checkpoint", str(checkpoint),
        "--image", str(image),
        "--out-dir", str(prediction_dir),
    ]
    if pixel_threshold is not None:
        command += ["--pixel-threshold", str(pixel_threshold)]
    output = run_step(
        f"Running prediction on {image.name}...", command, capture=capture
    )
    if log is not None and output.strip():
        log.extend(output.strip().splitlines()[-6:])
    missing = [name for name in SAMPLE_FILES if not (prediction_dir / name).is_file()]
    if missing:
        raise DemoError(
            "Prediction finished but these outputs are missing: "
            + ", ".join(missing)
            + f" (looked in {prediction_dir})",
            status=500,
        )
    return prediction_dir


def copy_sample_outputs(prediction_dir: Path) -> dict:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for name in SAMPLE_FILES:
        shutil.copy2(prediction_dir / name, SAMPLE_DIR / name)
    result = json.loads((SAMPLE_DIR / "result.json").read_text(encoding="utf-8"))
    print(f"\nDemo sample ready in: {SAMPLE_DIR}")
    print(
        "Result: "
        f"{result.get('category', '?')} / {result.get('variant', '?')} — "
        f"decision={result.get('decision', '?')}, "
        f"score={result.get('score', '?')}, "
        f"threshold={result.get('threshold', '?')}"
    )
    return result


# --------------------------------------------------------------------------
# History / dashboard
# --------------------------------------------------------------------------

HISTORY_LOCK = threading.Lock()


def load_history() -> list[dict]:
    if not HISTORY_PATH.is_file():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_history(entries: list[dict]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = HISTORY_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    temporary.replace(HISTORY_PATH)


def record_history(
    result: dict, image_name: str, prediction_dir: Path, source: str,
    category: str | None = None,
) -> dict:
    relative = prediction_dir.relative_to(PROJECT_ROOT).as_posix()
    entry = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "category": category or result.get("category"),
        "variant": result.get("variant"),
        "image_name": image_name,
        "source": source,
        "score": result.get("score"),
        "threshold": result.get("threshold"),
        "pixel_threshold": result.get("pixel_threshold"),
        "decision": result.get("decision"),
        "peak": result.get("peak"),
        "bounding_box": result.get("bounding_box"),
        "urls": {
            "original": f"/{relative}/original.png",
            "overlay": f"/{relative}/overlay.png",
            "heatmap": f"/{relative}/heatmap.png",
            "result": f"/{relative}/result.json",
        },
    }
    with HISTORY_LOCK:
        entries = load_history()
        entries.append(entry)
        save_history(entries)
    return entry


def dashboard_summary(entries: list[dict]) -> dict:
    decisions = Counter(entry.get("decision") or "unknown" for entry in entries)
    categories = Counter(entry.get("category") or "unknown" for entry in entries)
    scores = [
        float(entry["score"])
        for entry in entries
        if isinstance(entry.get("score"), (int, float))
    ]
    total = len(entries)
    defective = decisions.get("defective", 0)
    return {
        "total": total,
        "good": decisions.get("good", 0),
        "defective": defective,
        "unknown": decisions.get("unknown", 0),
        "defective_rate": (defective / total) if total else 0.0,
        "average_score": (sum(scores) / len(scores)) if scores else None,
        "per_category": dict(sorted(categories.items())),
    }


def history_csv(entries: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "id", "timestamp", "category", "variant", "image_name", "source",
        "score", "threshold", "pixel_threshold", "decision",
        "original_url", "overlay_url", "heatmap_url", "result_url",
    ])
    for entry in entries:
        urls = entry.get("urls") or {}
        writer.writerow([
            entry.get("id"), entry.get("timestamp"), entry.get("category"),
            entry.get("variant"), entry.get("image_name"), entry.get("source"),
            entry.get("score"), entry.get("threshold"),
            entry.get("pixel_threshold"), entry.get("decision"),
            urls.get("original"), urls.get("overlay"), urls.get("heatmap"),
            urls.get("result"),
        ])
    return buffer.getvalue()


def inspection_report_html(entry: dict) -> str:
    def embedded(url_key: str) -> str:
        url = (entry.get("urls") or {}).get(url_key, "")
        path = PROJECT_ROOT / url.lstrip("/")
        if path.is_file():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
        return url

    bbox = entry.get("bounding_box") or {}
    peak = entry.get("peak") or {}
    rows = [
        ("Timestamp", entry.get("timestamp")),
        ("Category", entry.get("category")),
        ("Variant", entry.get("variant")),
        ("Image", entry.get("image_name")),
        ("Decision", entry.get("decision")),
        ("Anomaly score", entry.get("score")),
        ("Threshold", entry.get("threshold")),
        ("Pixel threshold", entry.get("pixel_threshold")),
        ("Peak", f"x={peak.get('x')}, y={peak.get('y')}" if peak else "—"),
        (
            "Bounding box",
            f"({bbox.get('x_min')}, {bbox.get('y_min')}) – "
            f"({bbox.get('x_max')}, {bbox.get('y_max')})"
            if bbox else "none above pixel threshold",
        ),
    ]
    table = "\n".join(
        f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in rows
    )
    decision = str(entry.get("decision") or "unknown")
    color = {"defective": "#ff5470", "good": "#2ee6a8"}.get(decision, "#ffc857")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Inspection report — {entry.get('image_name')}</title>
<style>
body {{ font-family: "Segoe UI", system-ui, sans-serif; background:#04121f;
  color:#dff6ff; margin:2rem; }}
h1 {{ color:#40e0ff; }} .decision {{ color:{color}; font-size:1.6rem;
  font-weight:800; letter-spacing:.08em; text-transform:uppercase; }}
.images {{ display:flex; gap:1rem; flex-wrap:wrap; }}
figure {{ margin:0; }} img {{ width:340px; max-width:90vw; border-radius:.6rem;
  border:1px solid rgba(64,224,255,.45); }}
figcaption {{ color:#8fc3d9; text-align:center; margin-top:.35rem; }}
table {{ border-collapse:collapse; margin-top:1.2rem; }}
th, td {{ border:1px solid rgba(64,224,255,.35); padding:.45rem .8rem;
  text-align:left; }} th {{ color:#40e0ff; }}
</style></head><body>
<h1>Automated Defect Detection — Inspection Report</h1>
<p class="decision">{decision}</p>
<div class="images">
  <figure><img src="{embedded('original')}" alt="Original">
  <figcaption>Original (aligned input)</figcaption></figure>
  <figure><img src="{embedded('overlay')}" alt="Overlay">
  <figcaption>Anomaly heatmap overlay</figcaption></figure>
  <figure><img src="{embedded('heatmap')}" alt="Heatmap">
  <figcaption>Anomaly heatmap</figcaption></figure>
</div>
<table>{table}</table>
<p>PatchCore on MVTec AD · ELE 261 · Smart Holographic visualization layer
(not physical holography hardware).</p>
</body></html>"""


# --------------------------------------------------------------------------
# Uploads
# --------------------------------------------------------------------------

def save_upload(filename: str, data_base64: str) -> Path:
    name = Path(str(filename or "")).name
    extension = Path(name).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise DemoError(
            "Unsupported image type. Please upload a PNG, JPG, BMP, or WebP image."
        )
    encoded = str(data_base64 or "").strip()
    if encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[-1]
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise DemoError("Uploaded image data is not valid base64.") from error
    if not data:
        raise DemoError("Uploaded image is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DemoError(
            f"Image is too large ({len(data) / 1e6:.1f} MB); "
            f"the limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_") or "upload"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{stem}_{uuid.uuid4().hex[:8]}{extension}"
    destination.write_bytes(data)
    return destination


# --------------------------------------------------------------------------
# Async jobs
# --------------------------------------------------------------------------

class JobManager:
    """Single-worker job queue so fits/predictions never race each other."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict] = {}
        self.queue: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def submit(self, job_type: str, description: str, function) -> dict:
        job = {
            "id": uuid.uuid4().hex[:12],
            "type": job_type,
            "description": description,
            "status": "queued",
            "message": "Queued...",
            "log": [],
            "result": None,
            "error": None,
            "created_at": time.time(),
            "_function": function,
        }
        with self.lock:
            self.jobs[job["id"]] = job
        self.queue.put(job["id"])
        return self.public(job)

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return self.public(job) if job else None

    @staticmethod
    def public(job: dict) -> dict:
        return {
            key: job[key]
            for key in (
                "id", "type", "description", "status", "message",
                "log", "result", "error",
            )
        }

    def _work(self) -> None:
        while True:
            job_id = self.queue.get()
            with self.lock:
                job = self.jobs[job_id]
                job["status"] = "running"
                job["message"] = "Running..."
            try:
                result = job["_function"](job)
                with self.lock:
                    job["status"] = "done"
                    job["message"] = "Done."
                    job["result"] = result
            except DemoError as error:
                with self.lock:
                    job["status"] = "error"
                    job["message"] = "Failed."
                    job["error"] = str(error)
            except Exception as error:  # keep the worker alive
                with self.lock:
                    job["status"] = "error"
                    job["message"] = "Failed."
                    job["error"] = f"Unexpected error: {error}"
            finally:
                self.queue.task_done()


JOBS = JobManager()


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------

class DemoRequestHandler(http.server.SimpleHTTPRequestHandler):
    server_version = "DefectDemo/2.0"
    default_category = "bottle"
    default_variant = "C_highres"
    checkpoint_override: Path | None = None

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        sys.stderr.write("[demo] %s\n" % (format % args))

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(
        self, text: str, content_type: str, filename: str | None = None
    ) -> None:
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{filename}"'
            )
        self.end_headers()
        self.wfile.write(body)

    def checkpoint_for(self, category: str, variant: str) -> Path:
        if (
            self.checkpoint_override is not None
            and category == self.default_category
            and variant == self.default_variant
        ):
            return self.checkpoint_override
        return default_checkpoint(category, variant)

    # -- job builders ----------------------------------------------------
    def build_predict_job(self, payload: dict) -> dict:
        category = validate_category(
            str(payload.get("category") or self.default_category)
        )
        variant = validate_variant(
            str(payload.get("variant") or self.default_variant)
        )
        pixel_threshold = validate_pixel_threshold(payload.get("pixel_threshold"))
        images = payload.get("images")
        if images is None and payload.get("data_base64") is not None:
            images = [{
                "filename": payload.get("filename", ""),
                "data_base64": payload.get("data_base64", ""),
            }]
        if not isinstance(images, list) or not images:
            raise DemoError("No images were uploaded.")
        if len(images) > MAX_BATCH_IMAGES:
            raise DemoError(
                f"Too many images ({len(images)}); the batch limit is "
                f"{MAX_BATCH_IMAGES}."
            )
        saved: list[tuple[str, Path]] = []
        for item in images:
            if not isinstance(item, dict):
                raise DemoError("Each uploaded image must be an object.")
            path = save_upload(item.get("filename", ""), item.get("data_base64", ""))
            saved.append((Path(str(item.get("filename") or path.name)).name, path))

        checkpoint = self.checkpoint_for(category, variant)

        def work(job: dict) -> dict:
            log: list[str] = job["log"]
            job["message"] = (
                f"Checking {category} / {variant} checkpoint..."
            )
            fitted = ensure_checkpoint(
                category, variant, checkpoint, capture=True, log=log
            )
            results = []
            for index, (display_name, image_path) in enumerate(saved, start=1):
                job["message"] = (
                    f"Inspecting image {index} of {len(saved)}: {display_name}"
                )
                prediction_dir = run_prediction(
                    checkpoint, image_path, category,
                    capture=True, pixel_threshold=pixel_threshold, log=log,
                )
                copy_sample_outputs(prediction_dir)
                result = json.loads(
                    (prediction_dir / "result.json").read_text(encoding="utf-8")
                )
                result["category"] = category
                entry = record_history(
                    result, display_name, prediction_dir, "upload",
                    category=category,
                )
                results.append({
                    "history_id": entry["id"],
                    "image_name": display_name,
                    "result": result,
                    "urls": entry["urls"],
                })
                log.append(
                    f"{display_name}: {result.get('decision')} "
                    f"(score {result.get('score')})"
                )
            return {
                "fitted_first_time": fitted,
                "category": category,
                "variant": variant,
                "results": results,
            }

        return JOBS.submit(
            "predict",
            f"Inspect {len(saved)} image(s) as {category} / {variant}",
            work,
        )

    def build_sample_job(self, payload: dict) -> dict:
        category = validate_category(
            str(payload.get("category") or self.default_category)
        )
        variant = validate_variant(
            str(payload.get("variant") or self.default_variant)
        )
        pixel_threshold = validate_pixel_threshold(payload.get("pixel_threshold"))
        relative = str(payload.get("path") or "")
        image = resolve_path(relative)
        allowed_root = (
            CUSTOM_ROOT / custom_slug(category) / "train" / "good"
            if is_custom_category(category)
            else PROJECT_ROOT / "data" / "mvtec_ad" / category / "test"
        ).resolve()
        if not image.resolve().is_relative_to(allowed_root) or not image.is_file():
            raise DemoError("Sample image not found for that category.", status=404)
        checkpoint = self.checkpoint_for(category, variant)

        def work(job: dict) -> dict:
            log: list[str] = job["log"]
            job["message"] = f"Checking {category} / {variant} checkpoint..."
            fitted = ensure_checkpoint(
                category, variant, checkpoint, capture=True, log=log
            )
            job["message"] = f"Inspecting sample {image.name}..."
            prediction_dir = run_prediction(
                checkpoint, image, category,
                capture=True, pixel_threshold=pixel_threshold, log=log,
            )
            copy_sample_outputs(prediction_dir)
            result = json.loads(
                (prediction_dir / "result.json").read_text(encoding="utf-8")
            )
            result["category"] = category
            entry = record_history(
                result, image.name, prediction_dir, "sample", category=category
            )
            return {
                "fitted_first_time": fitted,
                "category": category,
                "variant": variant,
                "results": [{
                    "history_id": entry["id"],
                    "image_name": image.name,
                    "result": result,
                    "urls": entry["urls"],
                }],
            }

        return JOBS.submit(
            "predict", f"Inspect sample {image.name} as {category} / {variant}", work
        )

    def build_fit_job(self, payload: dict) -> dict:
        category = validate_category(
            str(payload.get("category") or self.default_category)
        )
        variant = validate_variant(
            str(payload.get("variant") or self.default_variant)
        )
        refit = bool(payload.get("refit"))
        checkpoint = self.checkpoint_for(category, variant)

        def work(job: dict) -> dict:
            job["message"] = f"Fitting {category} / {variant}..."
            fitted = ensure_checkpoint(
                category, variant, checkpoint,
                refit=refit, capture=True, log=job["log"],
            )
            return {
                "fitted": fitted,
                "status": checkpoint_status(category, variant, checkpoint),
            }

        return JOBS.submit(
            "fit", f"{'Refit' if refit else 'Fit'} {category} / {variant}", work
        )

    def build_custom_product_job(self, payload: dict) -> dict:
        slug = sanitize_product_name(str(payload.get("name") or ""))
        variant = validate_variant(
            str(payload.get("variant") or self.default_variant)
        )
        images = payload.get("images")
        if not isinstance(images, list) or not images:
            raise DemoError("Upload good reference images of the product.")
        existing = reference_images(slug)
        if len(existing) + len(images) < MIN_REFERENCE_IMAGES:
            raise DemoError(
                f"A custom product needs at least {MIN_REFERENCE_IMAGES} good "
                f"reference images (30+ recommended); got "
                f"{len(existing) + len(images)}."
            )
        if len(images) > MAX_REFERENCE_IMAGES:
            raise DemoError(
                f"Too many reference images; the limit is "
                f"{MAX_REFERENCE_IMAGES} per upload."
            )
        destination_dir = CUSTOM_ROOT / slug / "train" / "good"
        destination_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        for item in images:
            if not isinstance(item, dict):
                raise DemoError("Each reference image must be an object.")
            temporary = save_upload(
                item.get("filename", ""), item.get("data_base64", "")
            )
            if temporary.suffix.lower() == ".webp":
                temporary.unlink(missing_ok=True)
                raise DemoError(
                    "Reference images must be PNG, JPG, or BMP "
                    "(WebP is supported for inspection uploads only)."
                )
            destination = destination_dir / (
                f"ref_{uuid.uuid4().hex[:8]}{temporary.suffix.lower()}"
            )
            shutil.move(str(temporary), str(destination))
            saved += 1
        category = f"custom/{slug}"
        checkpoint = self.checkpoint_for(category, variant)
        total_references = len(reference_images(slug))

        def work(job: dict) -> dict:
            job["message"] = (
                f"Fitting custom product '{slug}' from "
                f"{total_references} reference images..."
            )
            job["log"].append(
                f"Saved {saved} new reference image(s) to "
                f"data/custom/{slug}/train/good/ "
                f"({total_references} total)."
            )
            fitted = ensure_checkpoint(
                category, variant, checkpoint,
                refit=True, capture=True, log=job["log"],
            )
            return {
                "category": category,
                "name": slug,
                "variant": variant,
                "reference_count": total_references,
                "fitted": fitted,
                "status": checkpoint_status(category, variant, checkpoint),
            }

        return JOBS.submit(
            "custom-product",
            f"Create + fit custom product '{slug}' / {variant}",
            work,
        )

    # -- routes ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/api/categories":
                custom = discovered_custom_categories()
                self.send_json({
                    "mvtec": list(MVTEC_CATEGORIES),
                    "custom": custom,
                    "categories": list(MVTEC_CATEGORIES)
                    + [item["id"] for item in custom],
                    "variants": list(VARIANTS),
                })
            elif parsed.path == "/api/health":
                self.send_json({"ok": True, "app": "automated-defect-detection"})
            elif parsed.path == "/api/status":
                category = validate_category(
                    (query.get("category") or [self.default_category])[0]
                )
                variant = validate_variant(
                    (query.get("variant") or [self.default_variant])[0]
                )
                payload = checkpoint_status(
                    category, variant, self.checkpoint_for(category, variant)
                )
                custom = discovered_custom_categories()
                payload["categories"] = list(MVTEC_CATEGORIES) + [
                    item["id"] for item in custom
                ]
                payload["custom_categories"] = custom
                payload["variants"] = list(VARIANTS)
                self.send_json(payload)
            elif parsed.path == "/api/models":
                self.send_json({
                    "models": [
                        checkpoint_status(
                            category, variant,
                            self.checkpoint_for(category, variant),
                        )
                        for category in list(MVTEC_CATEGORIES) + [
                            item["id"]
                            for item in discovered_custom_categories()
                        ]
                        for variant in VARIANTS
                    ]
                })
            elif parsed.path.startswith("/api/jobs/"):
                job = JOBS.get(parsed.path.rsplit("/", 1)[-1])
                if job is None:
                    self.send_json({"error": "Job not found."}, 404)
                else:
                    self.send_json(job)
            elif parsed.path == "/api/samples":
                category = validate_category(
                    (query.get("category") or [self.default_category])[0]
                )
                self.send_json(self.list_samples(category))
            elif parsed.path == "/api/history":
                entries = load_history()
                self.send_json({
                    "entries": list(reversed(entries)),
                    "dashboard": dashboard_summary(entries),
                })
            elif parsed.path == "/api/dashboard":
                self.send_json(dashboard_summary(load_history()))
            elif parsed.path == "/api/history.csv":
                self.send_text(
                    history_csv(load_history()),
                    "text/csv; charset=utf-8",
                    filename="inspection_history.csv",
                )
            elif parsed.path.startswith("/api/report/"):
                entry_id = parsed.path.rsplit("/", 1)[-1]
                entry = next(
                    (item for item in load_history() if item.get("id") == entry_id),
                    None,
                )
                if entry is None:
                    self.send_json({"error": "History entry not found."}, 404)
                else:
                    self.send_text(
                        inspection_report_html(entry),
                        "text/html; charset=utf-8",
                        filename=f"inspection_report_{entry_id}.html",
                    )
            else:
                super().do_GET()
        except DemoError as error:
            self.send_json({"error": str(error)}, error.status)

    def list_samples(self, category: str) -> dict:
        if is_custom_category(category):
            images = reference_images(custom_slug(category))[:12]
            groups = [{
                "defect_type": "reference (good)",
                "images": [
                    {
                        "name": image.name,
                        "path": image.relative_to(PROJECT_ROOT).as_posix(),
                        "url": "/" + image.relative_to(PROJECT_ROOT).as_posix(),
                    }
                    for image in images
                ],
            }] if images else []
            return {"category": category, "groups": groups}
        test_root = PROJECT_ROOT / "data" / "mvtec_ad" / category / "test"
        groups = []
        if test_root.is_dir():
            for defect_dir in sorted(
                (path for path in test_root.iterdir() if path.is_dir()),
                key=lambda path: (path.name != "good", path.name),
            ):
                images = sorted(
                    path for path in defect_dir.iterdir()
                    if path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
                )[:6]
                if images:
                    groups.append({
                        "defect_type": defect_dir.name,
                        "images": [
                            {
                                "name": image.name,
                                "path": image.relative_to(PROJECT_ROOT).as_posix(),
                                "url": "/" + image.relative_to(PROJECT_ROOT).as_posix(),
                            }
                            for image in images
                        ],
                    })
        return {"category": category, "groups": groups}

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        try:
            payload = self.read_json_body()
            if parsed.path == "/api/jobs/predict":
                self.send_json(self.build_predict_job(payload), status=202)
            elif parsed.path == "/api/jobs/sample":
                self.send_json(self.build_sample_job(payload), status=202)
            elif parsed.path == "/api/jobs/custom-product":
                self.send_json(
                    self.build_custom_product_job(payload), status=202
                )
            elif parsed.path == "/api/jobs/fit":
                self.send_json(self.build_fit_job(payload), status=202)
            elif parsed.path == "/api/predict":
                # Synchronous compatibility endpoint: submit and wait.
                job = self.build_predict_job(payload)
                while True:
                    current = JOBS.get(job["id"])
                    if current and current["status"] in ("done", "error"):
                        break
                    time.sleep(0.25)
                if current["status"] == "error":
                    raise DemoError(current["error"] or "Prediction failed.", 500)
                result = current["result"]["results"][0]
                self.send_json({
                    "ok": True,
                    "fitted_first_time": current["result"]["fitted_first_time"],
                    "history_id": result["history_id"],
                    "result": result["result"],
                    "urls": result["urls"],
                })
            else:
                self.send_json({"error": "Not found."}, 404)
        except DemoError as error:
            self.send_json({"error": str(error)}, error.status)
        except Exception as error:
            self.send_json({"error": f"Unexpected server error: {error}"}, 500)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if not parsed.path.startswith("/api/history/"):
            self.send_json({"error": "Not found."}, 404)
            return
        entry_id = parsed.path.rsplit("/", 1)[-1]
        with HISTORY_LOCK:
            entries = load_history()
            remaining = [item for item in entries if item.get("id") != entry_id]
            if len(remaining) == len(entries):
                self.send_json({"error": "History entry not found."}, 404)
                return
            save_history(remaining)
        self.send_json({
            "ok": True,
            "deleted": entry_id,
            "dashboard": dashboard_summary(remaining),
        })

    def read_json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            raise DemoError("Empty request body.")
        if length > MAX_REQUEST_BYTES:
            raise DemoError(
                "Request is too large; upload fewer or smaller images.", 413
            )
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise DemoError("Request body is not valid JSON.") from error
        if not isinstance(payload, dict):
            raise DemoError("Request body must be a JSON object.")
        return payload


def serve(args: argparse.Namespace, open_browser: bool) -> None:
    handler = functools.partial(DemoRequestHandler, directory=str(PROJECT_ROOT))
    DemoRequestHandler.default_category = args.category
    DemoRequestHandler.default_variant = args.variant
    DemoRequestHandler.checkpoint_override = (
        resolve_path(args.checkpoint) if args.checkpoint else None
    )
    server = None
    chosen_port = None
    for candidate in range(args.port, args.port + 21):
        try:
            server = http.server.ThreadingHTTPServer(
                ("127.0.0.1", candidate), handler
            )
            chosen_port = candidate
            break
        except OSError:
            continue
    if server is None or chosen_port is None:
        raise SystemExit(
            f"ERROR: ports {args.port}-{args.port + 20} are all busy. "
            "Close the program using them or pass a different --port."
        )

    url = f"http://localhost:{chosen_port}/demo/?sample=1"
    if chosen_port != args.port:
        print(f"Port {args.port} was busy, using {chosen_port} instead.")
    print(f"\nSmart Holographic inspection app: {url}")
    print("Upload images, use the camera, or browse dataset samples in the browser.")
    print("Server is local only (127.0.0.1). Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo server stopped.")
    finally:
        server.server_close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Integrated local inspection app: upload/batch/camera inspection, "
            "model management, dataset samples, history, dashboard, reports."
        )
    )
    parser.add_argument("--category", default="bottle",
                        help="Default MVTec AD category (default: bottle).")
    parser.add_argument("--variant", default="C_highres",
                        help="Default ablation variant (default: C_highres).")
    parser.add_argument(
        "--image",
        default="data/mvtec_ad/bottle/test/broken_large/000.png",
        help="Sample image shown on first open (default: defective bottle).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Checkpoint directory for the default category/variant "
            "(default: outputs/checkpoints/<category>_<variant>_seed42). "
            "Other category/variant pairs use their own default paths."
        ),
    )
    parser.add_argument("--port", type=int, default=8000,
                        help="Local server port (default: 8000).")
    parser.add_argument("--no-open", action="store_true",
                        help="Serve the app but do not open a browser.")
    parser.add_argument("--no-serve", action="store_true",
                        help="Only fit/predict and prepare demo/sample files.")
    parser.add_argument("--refit", action="store_true",
                        help="Refit and recalibrate even if a checkpoint exists.")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.category not in MVTEC_CATEGORIES:
        parser.error("--category must be one of: " + ", ".join(MVTEC_CATEGORIES))
    if args.variant not in VARIANTS:
        parser.error("--variant must be one of: " + ", ".join(VARIANTS))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("Automated Defect Detection — integrated holographic inspection app")
    print(f"Project: {PROJECT_ROOT}")

    image = resolve_path(args.image)
    if not image.is_file():
        raise SystemExit(
            f"ERROR: image not found: {image}\n"
            "Download MVTec AD and place it under data/mvtec_ad/ "
            "(see README.md), or pass --image with a valid image path."
        )

    checkpoint = (
        resolve_path(args.checkpoint)
        if args.checkpoint
        else default_checkpoint(args.category, args.variant)
    )

    try:
        ensure_checkpoint(args.category, args.variant, checkpoint, refit=args.refit)
        prediction_dir = run_prediction(checkpoint, image, args.category)
        copy_sample_outputs(prediction_dir)
    except DemoError as error:
        raise SystemExit(f"ERROR: {error}") from error

    if args.no_serve:
        url = f"http://localhost:{args.port}/demo/?sample=1"
        print("\nFiles prepared. To use the inspection app, run:")
        print(f"  {sys.executable} scripts/run_demo.py --port {args.port}")
        print(f"then open: {url}")
        return 0

    serve(args, open_browser=not args.no_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
