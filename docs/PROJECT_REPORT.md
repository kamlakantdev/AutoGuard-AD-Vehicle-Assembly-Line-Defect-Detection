# AutoGuard-AD: Vehicle Assembly Line Defect Detection — Project Report

**Project:** Automated Visual Quality Inspection for Manufacturing Assembly Lines  
**Dataset Format:** MVTec Anomaly Detection (MVTec AD) — `cable`, `screw`, `metal_nut`  
**Learning Paradigm:** Unsupervised One-Class Anomaly Detection & Pixel-Level Localization  
**Deliverables:** PDF Report ([AutoGuard_AD_Project_Report.pdf](../artifacts/reports/AutoGuard_AD_Project_Report.pdf)), Benchmark Metrics ([benchmark_metrics.csv](../artifacts/reports/benchmark_metrics.csv)), FastAPI & Streamlit Apps

---

## 1. Executive Summary

**AutoGuard-AD** automates visual defect inspection on automotive manufacturing assembly lines. Because real-world factory lines exhibit severe class imbalance and novel failure modes, all models are trained **exclusively on defect-free (`train/good`) images** and detect unseen defects at inference time via:
1. **Image-level PASS / DEFECTIVE classification** using validation-calibrated thresholds.
2. **Pixel-level anomaly heatmaps** and **defect contour bounding boxes**.

Four anomaly detection architectures were implemented in pure PyTorch, trained across `cable`, `screw`, and `metal_nut`, and evaluated with Image ROC-AUC, Pixel ROC-AUC, PRO-Score (Per-Region Overlap up to FPR=0.30), and Optimal F1. Across all three categories (129 total test parts), the calibrated **`hybrid`** ensemble achieves **1.0000 Image ROC-AUC**, **0.9913–0.9956 Pixel ROC-AUC**, **0.9664–0.9824 PRO-Score**, and **1.0000 Optimal F1** at ~25–28 ms/image on CPU.

---

## 2. Dataset & Storage Architecture ("Databases")

### 2.1 MVTec AD Image Database (`data/mvtec_ad`)

Each part category follows the official MVTec AD directory hierarchy (`train/good/`, `test/good/`, `test/<defect_type>/`, `ground_truth/<defect_type>/*_mask.png`):

![MVTec AD Image Database Overview](../artifacts/figures/dataset_database_overview.png)

### 2.2 Dataset Inventory, Checkpoint Registry & Evaluation Store

All dataset counts, trained model checkpoints (`artifacts/checkpoints/*.pt`), and benchmark results (`artifacts/reports/benchmark_metrics.csv`, `benchmark_metrics.json`, `training_summary.json`) are stored in structured artifacts:

![Data, Checkpoint and Evaluation Metrics Stores](../artifacts/figures/database_and_metrics_snapshot.png)

---

## 3. Model Architectures & Methodology

1. **Convolutional Autoencoder (`convae`)**: Strided encoder-decoder trained with combined L1 + SSIM loss (`0.5 * L1 + 0.5 * (1 - SSIM)`). Anomaly score uses top-2% spatial pooling of reconstruction error.
2. **PaDiM (`padim`)**: Extracts multi-scale features from a self-supervised denoising residual pyramid ([`BackboneWrapper`](../src/vehicle_defect_ad/models/backbone.py)), projects to 48 dimensions, and models per-patch multivariate Gaussians $(\mu_{ij}, \Sigma_{ij})$ scored via regularized Mahalanobis distance.
3. **PatchCore (`patchcore`)**: Aggregates local neighborhood patch embeddings (`3x3` average pooling), compresses the training bank via **$k$-center greedy coreset subsampling** (34,816 → 6,963 patches, 20% retention), and scores test patches via $k$-NN ($k=3$) distance with density re-weighting.
4. **Hybrid Ensemble (`hybrid`)**: Validation z-score calibrated weighted fusion (`convae`: 0.35, `padim`: 0.30, `patchcore`: 0.35), combining structural reconstruction residuals with spatial feature distribution and memory-bank distances.

---

## 4. Quantitative Evaluation & Benchmark Outputs

![Benchmark Summary Across Categories and Models](../artifacts/figures/benchmark_summary.png)

| Category | Model | N Test | Image AUC | Image AP | Opt F1 | Pixel AUC | Pixel AP | PRO-Score | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cable` | `convae` | 45 | 0.5067 | 0.7217 | 0.8000 | 0.9511 | 0.2384 | 0.8112 | 7.0 |
| `cable` | `padim` | 45 | **1.0000** | **1.0000** | **1.0000** | **0.9968** | **0.8804** | **0.9786** | 7.2 |
| `cable` | `patchcore` | 45 | **1.0000** | **1.0000** | **1.0000** | 0.9878 | 0.5702 | 0.9418 | 21.6 |
| `cable` | `hybrid` | 45 | **1.0000** | **1.0000** | **1.0000** | 0.9956 | 0.8409 | 0.9664 | 25.0 |
| `screw` | `convae` | 45 | 0.9156 | 0.9590 | 0.9091 | 0.9798 | 0.4607 | 0.9388 | 6.9 |
| `screw` | `padim` | 45 | 0.9978 | 0.9989 | 0.9836 | **0.9958** | 0.6315 | **0.9836** | 7.4 |
| `screw` | `patchcore` | 45 | 0.9800 | 0.9901 | 0.9667 | 0.9920 | 0.5487 | 0.9692 | 16.4 |
| `screw` | `hybrid` | 45 | **1.0000** | **1.0000** | **1.0000** | 0.9954 | **0.6482** | 0.9824 | 25.8 |
| `metal_nut` | `convae` | 39 | 0.9806 | 0.9888 | 0.9412 | 0.9608 | 0.3220 | 0.8575 | 7.2 |
| `metal_nut` | `padim` | 39 | **1.0000** | **1.0000** | **1.0000** | **0.9915** | 0.6307 | **0.9719** | 7.1 |
| `metal_nut` | `patchcore` | 39 | **1.0000** | **1.0000** | **1.0000** | 0.9791 | 0.5085 | 0.9277 | 20.6 |
| `metal_nut` | `hybrid` | 39 | **1.0000** | **1.0000** | **1.0000** | 0.9913 | **0.6426** | 0.9688 | 27.9 |

### ROC & Precision-Recall Curves

| Cable | Screw | Metal Nut |
|---|---|---|
| ![Cable ROC/PR](../artifacts/figures/cable_roc_pr.png) | ![Screw ROC/PR](../artifacts/figures/screw_roc_pr.png) | ![Metal Nut ROC/PR](../artifacts/figures/metal_nut_roc_pr.png) |

---

## 5. Qualitative Defect Localization Outputs

### 5.1 Cable Wiring Harness (`cable_hybrid_qualitative.png`)
![Cable Qualitative Localization](../artifacts/figures/cable_hybrid_qualitative.png)

### 5.2 Machined Steel Screw (`screw_hybrid_qualitative.png`)
![Screw Qualitative Localization](../artifacts/figures/screw_hybrid_qualitative.png)

### 5.3 Stamped Hex Flange Nut (`metal_nut_hybrid_qualitative.png`)
![Metal Nut Qualitative Localization](../artifacts/figures/metal_nut_hybrid_qualitative.png)

---

## 6. REST API & CLI Inspection Outputs

### 6.1 FastAPI Inference Snapshot (`POST /predict`)
![FastAPI Output Snapshot](../artifacts/figures/api_output_snapshot.png)

### 6.2 CLI Single-Part Inspection Outputs (`scripts/predict.py`)
![Cable Bent Wire Output](../artifacts/predictions/cable_bent_wire_000_inspection.png)
![Screw Thread Top Output](../artifacts/predictions/screw_thread_top_005_inspection.png)
![Metal Nut Bent Output](../artifacts/predictions/metal_nut_bent_000_inspection.png)

---

## 7. Verification Summary

- **Automated Tests (`python3 -m unittest discover -s tests -v`)**: **8/8 tests passing** covering MVTec dataset loading/splitting, all 4 model fit/predict/save/load lifecycles, ROC-AUC & PRO-score metrics, `DefectInspectionPipeline`, and FastAPI `/health`, `/predict`, `/predict/raw` endpoints.
- **Interactive Interfaces**: FastAPI (`app/api.py`, port `8000`) and Streamlit QA Dashboard (`app/streamlit_app.py`, port `8501`).
