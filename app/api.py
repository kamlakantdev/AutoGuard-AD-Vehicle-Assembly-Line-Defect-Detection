"""FastAPI microservice for vehicle assembly line defect detection."""

from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from PIL import Image
from pydantic import BaseModel, Field

from vehicle_defect_ad.inference import DefectInspectionPipeline

CHECKPOINTS_DIR = Path(os.getenv("VEHICLE_AD_CHECKPOINTS_DIR", "artifacts/checkpoints"))

app = FastAPI(
    title="AutoGuard-AD Vehicle Assembly Defect Inspection API",
    description="Unsupervised defect detection & pixel-level localization for MVTec AD assembly line parts.",
    version="1.0.0",
)

_pipeline: DefectInspectionPipeline | None = None


class PredictRequest(BaseModel):
    """JSON request payload containing base64-encoded assembly image."""

    image_base64: str = Field(..., description="Base64-encoded PNG/JPEG image bytes.")
    category: str = Field("cable", description="Assembly part category (cable, screw, metal_nut).")
    model_name: str = Field("hybrid", description="Detector name (convae, padim, patchcore, hybrid).")
    threshold: float | None = Field(None, description="Optional decision threshold override.")
    include_visuals: bool = Field(True, description="Include base64 PNG overlay and heatmap.")


def get_pipeline() -> DefectInspectionPipeline:
    global _pipeline
    if _pipeline is None or Path(_pipeline.checkpoints_dir) != CHECKPOINTS_DIR:
        _pipeline = DefectInspectionPipeline(checkpoints_dir=CHECKPOINTS_DIR)
    return _pipeline


def _rgb_to_base64_png(rgb: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    try:
        pil_img = Image.open(BytesIO(raw)).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc


def _run_inspection(
    rgb: np.ndarray,
    category: str,
    model_name: str,
    threshold: float | None,
    include_visuals: bool,
) -> dict[str, Any]:
    pipeline = get_pipeline()
    try:
        pred = pipeline.inspect_rgb(
            rgb,
            category=category,
            model_name=model_name,
            threshold_override=threshold,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    response = pred.to_dict()
    if include_visuals:
        response["overlay_base64_png"] = _rgb_to_base64_png(pred.overlay_rgb)
        response["heatmap_base64_png"] = _rgb_to_base64_png(pred.heatmap_rgb)
    return response


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "checkpoints_dir": str(pipeline.checkpoints_dir),
        "available_models": pipeline.available_models(),
    }


@app.get("/models")
def list_models() -> dict[str, Any]:
    return {"models": get_pipeline().available_models()}


@app.post("/predict")
def predict_defect(payload: PredictRequest) -> dict[str, Any]:
    try:
        b64 = payload.image_base64.split(",", 1)[-1]
        raw = base64.b64decode(b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 string: {exc}") from exc

    rgb = _decode_image_bytes(raw)
    return _run_inspection(
        rgb,
        category=payload.category,
        model_name=payload.model_name,
        threshold=payload.threshold,
        include_visuals=payload.include_visuals,
    )


@app.post("/predict/raw")
async def predict_defect_raw(
    request: Request,
    category: str = Query("cable"),
    model_name: str = Query("hybrid"),
    threshold: float | None = Query(None),
    include_visuals: bool = Query(True),
) -> dict[str, Any]:
    raw = await request.body()
    rgb = _decode_image_bytes(raw)
    return _run_inspection(
        rgb,
        category=category,
        model_name=model_name,
        threshold=threshold,
        include_visuals=include_visuals,
    )
