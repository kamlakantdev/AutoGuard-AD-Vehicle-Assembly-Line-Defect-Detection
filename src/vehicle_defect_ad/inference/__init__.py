"""Inference package exports."""

from vehicle_defect_ad.inference.pipeline import (
    DefectInspectionPipeline,
    InspectionPrediction,
)

__all__ = ["DefectInspectionPipeline", "InspectionPrediction"]
