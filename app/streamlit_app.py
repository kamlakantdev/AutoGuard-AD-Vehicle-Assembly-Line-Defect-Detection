"""Interactive Streamlit QA Inspection Dashboard for AutoGuard-AD."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from vehicle_defect_ad.config import load_config
from vehicle_defect_ad.data import discover_mvtec_samples
from vehicle_defect_ad.inference import DefectInspectionPipeline

st.set_page_config(
    page_title="AutoGuard-AD | Vehicle Assembly Defect Inspection",
    page_icon="🔧",
    layout="wide",
)


@st.cache_resource
def load_pipeline(checkpoints_dir: str) -> DefectInspectionPipeline:
    return DefectInspectionPipeline(checkpoints_dir=checkpoints_dir)


def main() -> None:
    cfg = load_config("configs/default.yaml")
    pipeline = load_pipeline(cfg.artifacts.checkpoints_dir)

    st.title("AutoGuard-AD: Vehicle Assembly Line Defect Detection")
    st.markdown(
        "Unsupervised anomaly detection & pixel-level localization on **MVTec AD** "
        "(`cable`, `screw`, `metal_nut`)."
    )

    tab_inspect, tab_benchmark = st.tabs(["Live Part Inspection", "Model Benchmark & Reports"])

    with tab_inspect:
        with st.sidebar:
            st.header("Inspection Settings")
            category = st.selectbox("Assembly Part Category", cfg.data.categories, index=0)
            model_name = st.selectbox("Detector Architecture", cfg.evaluation.benchmark_models, index=3)

            try:
                detector = pipeline.get_detector(category, model_name)
                default_thr = float(detector.threshold)
            except FileNotFoundError:
                default_thr = 0.5
                st.warning(f"Checkpoint not found for {category}/{model_name}. Run `make train`.")

            threshold = st.slider(
                "Decision Threshold",
                min_value=0.0,
                max_value=max(5.0, round(default_thr * 2.5, 2)),
                value=float(round(default_thr, 3)),
                step=0.05,
            )

            source_mode = st.radio("Image Source", ["Test Dataset Sample", "Upload Image"])

        image_rgb: np.ndarray | None = None
        gt_label_str = "Unknown"
        gt_mask_disp: np.ndarray | None = None

        if source_mode == "Test Dataset Sample":
            try:
                samples = discover_mvtec_samples(cfg.data.root_dir, category, split="test")
                labels = [f"{s.defect_type} / {s.image_path.name}" for s in samples]
                chosen = st.selectbox("Select MVTec Test Sample", labels)
                sample = samples[labels.index(chosen)]
                with Image.open(sample.image_path) as im:
                    image_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                gt_label_str = f"{sample.defect_type} ({'DEFECT' if sample.label == 1 else 'GOOD'})"
                if sample.mask_path and sample.mask_path.exists():
                    with Image.open(sample.mask_path) as m_im:
                        gt_mask_disp = np.asarray(m_im.convert("L"), dtype=np.uint8)
            except Exception as exc:
                st.error(f"Could not load test samples: {exc}")
        else:
            uploaded = st.file_uploader("Upload assembly part image", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                image_rgb = np.array(Image.open(uploaded).convert("RGB"))

        if image_rgb is not None:
            try:
                pred = pipeline.inspect_rgb(
                    image_rgb,
                    category=category,
                    model_name=model_name,
                    threshold_override=threshold,
                )
            except FileNotFoundError as exc:
                st.error(str(exc))
                return

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Inspection Decision", "DEFECTIVE" if pred.is_defective else "PASS")
            c2.metric("Anomaly Score", f"{pred.anomaly_score:.3f}", delta=f"thr={pred.threshold:.3f}")
            c3.metric("Confidence", f"{pred.confidence:.1%}")
            c4.metric("Ground Truth", gt_label_str)

            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.image(image_rgb, caption="Input Part Image", use_container_width=True)
            col_b.image(pred.heatmap_rgb, caption="Pixel Anomaly Heatmap", use_container_width=True)
            col_c.image(pred.overlay_rgb, caption="Defect Contours Overlay", use_container_width=True)
            if gt_mask_disp is not None:
                col_d.image(gt_mask_disp, caption="Ground Truth Mask", use_container_width=True)
            else:
                col_d.image(pred.binary_mask, caption="Predicted Defect Mask", use_container_width=True)

            if pred.bounding_boxes:
                st.subheader("Localized Defect Bounding Boxes")
                st.dataframe(pd.DataFrame(pred.bounding_boxes), use_container_width=True)

    with tab_benchmark:
        metrics_path = Path(cfg.artifacts.reports_dir) / "benchmark_metrics.csv"
        summary_fig = Path(cfg.artifacts.figures_dir) / "benchmark_summary.png"
        if metrics_path.exists():
            df = pd.read_csv(metrics_path)
            st.subheader("Quantitative Benchmark Table")
            st.dataframe(df, use_container_width=True)
        else:
            st.info("Run `make eval` to generate benchmark metrics.")

        if summary_fig.exists():
            st.image(str(summary_fig), caption="Model Comparison Across Categories", use_container_width=True)

        json_path = Path(cfg.artifacts.reports_dir) / "benchmark_metrics.json"
        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            with st.expander("Per-Defect Breakdown JSON"):
                st.json(raw)


if __name__ == "__main__":
    main()
