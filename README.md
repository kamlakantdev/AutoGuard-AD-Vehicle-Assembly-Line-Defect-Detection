# AutoGuard-AD: Industrial Vehicle Assembly Line Defect Detection (MVTec AD)

Unsupervised visual anomaly detection and pixel-level defect localization for automotive assembly line inspection (**MVTec AD** categories: `cable`, `screw`, `metal_nut`), implemented in pure PyTorch with a multi-model benchmark suite, FastAPI inference service, and interactive Streamlit QA dashboard.

---

## 1. Problem Formulation

In high-throughput vehicle manufacturing lines, defective parts are rare and new failure modes emerge continuously. Collecting exhaustive pixel-labeled defect datasets for every possible fault is impractical. **AutoGuard-AD** frames quality inspection as **Unsupervised One-Class Anomaly Detection**:

- **Training (`train/good`)**: Models learn the normal appearance manifold using **only defect-free assembly images**.
- **Inference (`test/*`)**: Each incoming part receives:
  1. An **image-level anomaly score** and **PASS / DEFECTIVE** decision against a validation-calibrated threshold;
  2. A **pixel-level anomaly heatmap** and localized **defect bounding boxes**;
  3. Evaluation against ground-truth segmentation masks (`ground_truth/<defect_type>/*_mask.png`) using **Image ROC-AUC**, **Pixel ROC-AUC**, **PRO-Score (Per-Region Overlap)**, and **Optimal F1**.

### Supported Automotive Assembly Categories (MVTec AD Format)

| Category | Assembly Domain | Defect Taxonomy |
|---|---|---|
| `cable` | Multi-core wiring harness cross-sections | `bent_wire`, `cable_swap`, `cut_outer_insulation`, `missing_wire`, `poke_insulation` |
| `screw` | Machined steel fasteners & threads | `manipulated_front`, `scratch_head`, `scratch_neck`, `thread_side`, `thread_top` |
| `metal_nut` | Stamped hexagonal flange nuts | `bent`, `color`, `flip`, `scratch` |

---

## 2. Implemented Model Architectures

All detectors inherit from a unified [`BaseAnomalyDetector`](src/vehicle_defect_ad/models/base.py) interface:

1. **`convae` ([ConvAEAnomalyDetector](src/vehicle_defect_ad/models/convae.py))**
   - Strided Convolutional Autoencoder trained on normal parts with combined **L1 + Structural Similarity (SSIM)** loss.
   - Scores anomalies via pixel reconstruction residual + top-2% spatial pooling.
2. **`padim` ([PaDiMAnomalyDetector](src/vehicle_defect_ad/models/padim.py))**
   - Multi-scale feature pyramid ([`BackboneWrapper`](src/vehicle_defect_ad/models/backbone.py) — pure-PyTorch self-supervised denoising residual encoder, or optional `torchvision` ResNet18 / WideResNet50-2).
   - Models per-patch multivariate Gaussian distributions $(\mu_{ij}, \Sigma_{ij})$ and scores test patches via regularized **Mahalanobis distance**.
3. **`patchcore` ([PatchCoreAnomalyDetector](src/vehicle_defect_ad/models/patchcore.py))**
   - Locally-aggregated multi-scale patch embeddings compressed via **$k$-center greedy coreset subsampling** (20% retention).
   - Scores anomalies via $k$-NN distance to normal coreset memory bank with neighbor density re-weighting.
4. **`hybrid` ([HybridAnomalyDetector](src/vehicle_defect_ad/models/hybrid.py))** *(Default Production Detector)*
   - Validation z-score calibrated ensemble fusing `convae` (0.35), `padim` (0.30), and `patchcore` (0.35), combining structural reconstruction cues with deep patch-distribution and nearest-neighbor memory distances.

---

## 3. Verified Benchmark Results

Evaluated on MVTec-structured test sets (`cable`: 45 images, `screw`: 45 images, `metal_nut`: 39 images; `128x128` input resolution, CPU inference):

| Category | Model | Image ROC-AUC | Image AP | Image Opt-F1 | Pixel ROC-AUC | PRO-Score (@0.30) | Latency (ms/img) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cable` | `convae` | 0.5067 | 0.7217 | 0.8000 | 0.9511 | 0.8112 | 7.0 |
| `cable` | `padim` | **1.0000** | **1.0000** | **1.0000** | **0.9968** | **0.9786** | 7.2 |
| `cable` | `patchcore` | **1.0000** | **1.0000** | **1.0000** | 0.9878 | 0.9418 | 21.6 |
| `cable` | `hybrid` | **1.0000** | **1.0000** | **1.0000** | 0.9956 | 0.9664 | 25.0 |
| `screw` | `convae` | 0.9156 | 0.9590 | 0.9091 | 0.9798 | 0.9388 | 6.9 |
| `screw` | `padim` | 0.9978 | 0.9989 | 0.9836 | **0.9958** | **0.9836** | 7.4 |
| `screw` | `patchcore` | 0.9800 | 0.9901 | 0.9667 | 0.9920 | 0.9692 | 16.4 |
| `screw` | `hybrid` | **1.0000** | **1.0000** | **1.0000** | 0.9954 | 0.9824 | 25.8 |
| `metal_nut` | `convae` | 0.9806 | 0.9888 | 0.9412 | 0.9608 | 0.8575 | 7.2 |
| `metal_nut` | `padim` | **1.0000** | **1.0000** | **1.0000** | **0.9915** | **0.9719** | 7.1 |
| `metal_nut` | `patchcore` | **1.0000** | **1.0000** | **1.0000** | 0.9791 | 0.9277 | 20.6 |
| `metal_nut` | `hybrid` | **1.0000** | **1.0000** | **1.0000** | 0.9913 | 0.9688 | 27.9 |

Generated benchmark charts, ROC/PR curves, and qualitative localization grids are saved in `artifacts/figures/` and `artifacts/reports/`.

---

## 4. Project Structure

```text
MLPROJECT/
├── configs/default.yaml                  # Unified experiment, model, and evaluation config
├── scripts/
│   ├── download_mvtec.py                 # Official MVTec AD downloader & structure verifier
│   ├── generate_sample_data.py           # MVTec-format industrial dataset generator
│   ├── train.py                          # Multi-category & multi-model training CLI
│   ├── evaluate.py                       # Benchmark evaluation, PRO-score & figure generation
│   └── predict.py                        # Single-image / batch inference CLI with overlays
├── src/vehicle_defect_ad/
│   ├── config.py                         # Typed dataclass config loader
│   ├── data/                             # MVTecDataset, DataLoaders, preprocessing
│   ├── models/                           # Backbone, ConvAE, PaDiM, PatchCore, Hybrid
│   ├── evaluation/                       # ROC-AUC, AP, Optimal F1, PRO-Score, per-defect stats
│   ├── inference/                        # Production DefectInspectionPipeline & bbox extraction
│   └── utils/                            # Deterministic seeding & heatmap/plot visualizations
├── app/
│   ├── api.py                            # FastAPI REST service (/health, /models, /predict, /predict/raw)
│   └── streamlit_app.py                  # Interactive Streamlit QA inspection dashboard
├── notebooks/
│   └── 01_exploratory_and_benchmark.ipynb
├── tests/                                # Unit & FastAPI integration test suite
├── artifacts/                            # Saved checkpoints, CSV/JSON metrics, figures, predictions
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## 5. Quickstart

### Install Dependencies
```bash
python3 -m pip install -r requirements.txt
```

### Option A: Use Official MVTec AD Dataset
Download and verify `cable`, `screw`, and `metal_nut` directly into `data/mvtec_ad/`:
```bash
PYTHONPATH=src python3 scripts/download_mvtec.py --categories cable screw metal_nut
```
Or extract the official MVTec AD `.tar.xz` archives into `data/mvtec_ad/<category>/` and verify:
```bash
PYTHONPATH=src python3 scripts/download_mvtec.py --verify-only --output-dir data/mvtec_ad
```

### Option B: Generate Offline MVTec-Format Assembly Line Benchmark
```bash
make data
```

### Train, Evaluate, and Run Inference
```bash
make train      # Trains convae, padim, patchcore, hybrid for cable, screw, metal_nut
make eval       # Generates benchmark_metrics.csv/.json and ROC/PR/qualitative figures
make predict    # Runs sample hybrid inspection and saves visual panels
make test       # Runs unit and FastAPI integration tests
```

---

## 6. Deployment Interfaces

### FastAPI REST Microservice
Start the server:
```bash
make api
# Swagger UI available at http://localhost:8000/docs
```
Endpoints:
- `GET /health` — Service health & loaded checkpoints directory
- `GET /models` — Available trained `(category, model)` checkpoints
- `POST /predict` — JSON payload (`image_base64`, `category`, `model_name`, `threshold`, `include_visuals`)
- `POST /predict/raw` — Raw image byte stream upload (`?category=cable&model_name=hybrid`)

### Interactive Streamlit QA Dashboard
```bash
make app
```
Provides live part inspection from test samples or uploaded images, interactive threshold slider, anomaly heatmaps, defect bounding boxes, and benchmark charts.
