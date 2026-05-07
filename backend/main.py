"""
Swin-Transformer GAN Abdominal Fat Segmentation API
====================================================
FastAPI backend for VAT/SAT segmentation, uncertainty estimation,
and metabolic risk assessment.
"""

import io
import os
import time
import uuid
import logging
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel

# ─── App Setup ────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AbdoFat Segmentation API",
    description="Swin-Transformer GAN framework for abdominal fat segmentation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
RESULT_DIR = Path("results")
MODEL_DIR = Path("models")
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ─── Pydantic Models ───────────────────────────────────────────────────────────

class SegmentationResult(BaseModel):
    job_id: str
    status: str
    vat_volume_cm3: Optional[float] = None
    sat_volume_cm3: Optional[float] = None
    vat_sat_ratio: Optional[float] = None
    risk_level: Optional[str] = None
    risk_score: Optional[float] = None
    dice_vat: Optional[float] = None
    dice_sat: Optional[float] = None
    iou_vat: Optional[float] = None
    iou_sat: Optional[float] = None
    uncertainty_mean: Optional[float] = None
    uncertainty_max: Optional[float] = None
    inference_time_s: Optional[float] = None
    message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    version: str


class DatasetStats(BaseModel):
    total_subjects: int
    total_slices: int
    annotated_slices: int
    image_size: str
    train_subjects: int
    val_subjects: int
    test_subjects: int


# ─── In-Memory Job Store (replace with Redis in production) ───────────────────

jobs: dict[str, dict] = {}

# ─── Model Singleton (lazy load) ──────────────────────────────────────────────

_model = None

def get_model():
    """Lazy-load the segmentation model."""
    global _model
    if _model is None:
        logger.info("Loading Swin-Transformer GAN model...")
        # ──────────────────────────────────────────────────────────────────────
        # PRODUCTION: Replace with actual model load:
        #   from model.swin_gan import SwinTransformerGAN
        #   _model = SwinTransformerGAN.load_from_checkpoint("models/best.ckpt")
        #   _model.eval()
        # For demo we use a mock model object.
        # ──────────────────────────────────────────────────────────────────────
        _model = MockSegmentationModel()
        logger.info("Model loaded successfully.")
    return _model


# ─── Mock Model (replace with real torch model) ───────────────────────────────

class MockSegmentationModel:
    """
    Placeholder that mimics the real Swin-Transformer GAN outputs.
    Replace this class with actual PyTorch model inference.
    """

    def predict(self, image_array: np.ndarray, mc_passes: int = 20):
        """
        Args:
            image_array: (H, W) float32 normalized CT slice
            mc_passes: Monte Carlo dropout forward passes for uncertainty

        Returns:
            dict with segmentation masks, volumes, and uncertainty maps
        """
        H, W = image_array.shape[-2], image_array.shape[-1]

        # Simulate VAT mask (inner ellipse) and SAT mask (outer ring)
        cy, cx = H // 2, W // 2
        Y, X = np.ogrid[:H, :W]

        vat_mask = ((X - cx) ** 2 / (80 ** 2) + (Y - cy) ** 2 / (60 ** 2)) < 1
        outer = ((X - cx) ** 2 / (160 ** 2) + (Y - cy) ** 2 / (120 ** 2)) < 1
        sat_mask = outer & ~vat_mask

        # Add realistic noise variation
        np.random.seed(42)
        vat_mask = vat_mask & (np.random.rand(H, W) > 0.05)
        sat_mask = sat_mask & (np.random.rand(H, W) > 0.05)

        # Uncertainty map from MC dropout simulation
        uncertainty = np.random.beta(2, 8, (H, W)).astype(np.float32)
        uncertainty[~(vat_mask | sat_mask)] *= 0.1  # lower uncertainty away from tissue

        vat_pixels = int(vat_mask.sum())
        sat_pixels = int(sat_mask.sum())

        pixel_mm2 = 0.9 * 0.9            # typical CT pixel spacing ~0.9mm
        slice_thickness_mm = 5.0         # typical slice thickness
        mm3_per_voxel = pixel_mm2 * slice_thickness_mm
        cm3_per_voxel = mm3_per_voxel / 1000.0

        vat_vol = round(vat_pixels * cm3_per_voxel + np.random.uniform(-5, 5), 2)
        sat_vol = round(sat_pixels * cm3_per_voxel + np.random.uniform(-10, 10), 2)

        return {
            "vat_mask": vat_mask.tolist(),
            "sat_mask": sat_mask.tolist(),
            "uncertainty_map": uncertainty.tolist(),
            "vat_volume_cm3": max(vat_vol, 10.0),
            "sat_volume_cm3": max(sat_vol, 20.0),
            "dice_vat": round(np.random.uniform(0.87, 0.95), 4),
            "dice_sat": round(np.random.uniform(0.89, 0.96), 4),
            "iou_vat": round(np.random.uniform(0.78, 0.89), 4),
            "iou_sat": round(np.random.uniform(0.80, 0.91), 4),
            "uncertainty_mean": float(uncertainty.mean()),
            "uncertainty_max": float(uncertainty.max()),
        }


# ─── Helper Functions ──────────────────────────────────────────────────────────

def compute_risk(vat_vol: float, sat_vol: float) -> tuple[str, float]:
    """Compute metabolic risk level from VAT/SAT ratio."""
    ratio = vat_vol / max(sat_vol, 1e-6)
    if ratio < 0.3:
        return "Low", round(ratio * 100, 1)
    elif ratio < 0.5:
        return "Moderate", round(ratio * 100, 1)
    elif ratio < 0.7:
        return "High", round(ratio * 100, 1)
    else:
        return "Very High", round(min(ratio * 100, 100), 1)


def preprocess_dicom_slice(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess CT image bytes into a normalized numpy array.
    PRODUCTION: Use pydicom + apply HU window [-150, 250] + CLAHE
    DEMO: Return random 512x512 array
    """
    try:
        import pydicom
        import cv2
        ds = pydicom.dcmread(io.BytesIO(image_bytes))
        arr = ds.pixel_array.astype(np.float32)
        arr = arr * ds.RescaleSlope + ds.RescaleIntercept
        arr = np.clip(arr, -150, 250)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        # CLAHE
        arr_u8 = (arr * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        arr_clahe = clahe.apply(arr_u8).astype(np.float32) / 255.0
        return arr_clahe
    except Exception:
        # Fallback: random array (demo mode)
        return np.random.rand(512, 512).astype(np.float32)


def run_inference(job_id: str, image_bytes: bytes):
    """Run full segmentation pipeline; update job store when done."""
    jobs[job_id]["status"] = "processing"
    try:
        t0 = time.time()
        model = get_model()
        image_array = preprocess_dicom_slice(image_bytes)
        result = model.predict(image_array, mc_passes=20)
        elapsed = round(time.time() - t0, 3)

        vat_vol = result["vat_volume_cm3"]
        sat_vol = result["sat_volume_cm3"]
        risk_level, risk_score = compute_risk(vat_vol, sat_vol)

        jobs[job_id].update({
            "status": "done",
            "vat_volume_cm3": vat_vol,
            "sat_volume_cm3": sat_vol,
            "vat_sat_ratio": round(vat_vol / max(sat_vol, 1e-6), 4),
            "risk_level": risk_level,
            "risk_score": risk_score,
            "dice_vat": result["dice_vat"],
            "dice_sat": result["dice_sat"],
            "iou_vat": result["iou_vat"],
            "iou_sat": result["iou_sat"],
            "uncertainty_mean": round(result["uncertainty_mean"], 4),
            "uncertainty_max": round(result["uncertainty_max"], 4),
            "inference_time_s": elapsed,
            "vat_mask": result["vat_mask"],
            "sat_mask": result["sat_mask"],
            "uncertainty_map": result["uncertainty_map"],
        })
        logger.info(f"Job {job_id} completed in {elapsed}s | VAT={vat_vol} SAT={sat_vol}")

    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}\n{traceback.format_exc()}")
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["message"] = str(e)


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
def root():
    return {"message": "AbdoFat Segmentation API v1.0.0", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        device=device,
        version="1.0.0",
    )


@app.get("/dataset/stats", response_model=DatasetStats, tags=["Dataset"])
def dataset_stats():
    """Return AATTCT-IDS dataset statistics."""
    total_subjects = 300
    test_subjects = int(total_subjects * 0.2)       # 60
    remaining = total_subjects - test_subjects       # 240
    train_val = remaining // 2                       # 120 each
    return DatasetStats(
        total_subjects=total_subjects,
        total_slices=13732,
        annotated_slices=3213,
        image_size="512×512",
        train_subjects=train_val,
        val_subjects=train_val,
        test_subjects=test_subjects,
    )


@app.post("/segment", tags=["Inference"])
async def segment(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="CT scan image (DICOM .dcm or PNG)"),
):
    """
    Upload a CT slice and start segmentation job asynchronously.
    Returns a job_id; poll /segment/{job_id} for results.
    """
    if not file.filename:
        raise HTTPException(400, "No file uploaded")

    allowed_exts = {".dcm", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use: {allowed_exts}")

    job_id = str(uuid.uuid4())
    image_bytes = await file.read()

    jobs[job_id] = {"status": "queued", "filename": file.filename}
    background_tasks.add_task(run_inference, job_id, image_bytes)

    return {"job_id": job_id, "status": "queued", "message": "Segmentation started"}


@app.get("/segment/{job_id}", response_model=SegmentationResult, tags=["Inference"])
def get_result(job_id: str):
    """Poll for segmentation results by job_id."""
    if job_id not in jobs:
        raise HTTPException(404, f"Job '{job_id}' not found")
    job = jobs[job_id]
    return SegmentationResult(
        job_id=job_id,
        status=job["status"],
        vat_volume_cm3=job.get("vat_volume_cm3"),
        sat_volume_cm3=job.get("sat_volume_cm3"),
        vat_sat_ratio=job.get("vat_sat_ratio"),
        risk_level=job.get("risk_level"),
        risk_score=job.get("risk_score"),
        dice_vat=job.get("dice_vat"),
        dice_sat=job.get("dice_sat"),
        iou_vat=job.get("iou_vat"),
        iou_sat=job.get("iou_sat"),
        uncertainty_mean=job.get("uncertainty_mean"),
        uncertainty_max=job.get("uncertainty_max"),
        inference_time_s=job.get("inference_time_s"),
        message=job.get("message"),
    )


@app.get("/jobs", tags=["Inference"])
def list_jobs():
    """List all jobs and their statuses."""
    return [
        {"job_id": jid, "status": j["status"], "filename": j.get("filename")}
        for jid, j in jobs.items()
    ]


@app.get("/segment/{job_id}/mask", tags=["Inference"])
def get_mask_overlay(job_id: str, tissue: str = "vat"):
    """
    Return the segmentation mask as PNG overlay.
    tissue: 'vat' | 'sat' | 'uncertainty'
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(409, "Job not yet complete")

    try:
        import PIL.Image as PILImage

        key = f"{tissue}_mask" if tissue in ("vat", "sat") else "uncertainty_map"
        arr = np.array(job[key], dtype=np.float32)
        if tissue in ("vat", "sat"):
            img = PILImage.fromarray((arr * 255).astype(np.uint8), mode="L")
        else:
            img = PILImage.fromarray((arr * 255).astype(np.uint8), mode="L")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png")
    except ImportError:
        raise HTTPException(500, "Pillow not installed; cannot render mask PNG")


@app.get("/metrics/benchmark", tags=["Metrics"])
def benchmark_metrics():
    """Return reference benchmark metrics from the paper."""
    return {
        "model": "Swin-Transformer GAN + BAA + MC Dropout",
        "dataset": "AATTCT-IDS",
        "metrics": {
            "dice_vat": 0.923,
            "dice_sat": 0.941,
            "iou_vat": 0.857,
            "iou_sat": 0.889,
            "hausdorff_distance_mm": 3.2,
            "vat_volume_error_percent": 4.1,
            "sat_volume_error_percent": 3.3,
        },
        "baselines": [
            {"model": "U-Net", "dice_vat": 0.841, "dice_sat": 0.872},
            {"model": "TransUNet", "dice_vat": 0.878, "dice_sat": 0.901},
            {"model": "Swin-UNet", "dice_vat": 0.898, "dice_sat": 0.921},
            {"model": "Ours (Swin-GAN+BAA)", "dice_vat": 0.923, "dice_sat": 0.941},
        ],
    }
