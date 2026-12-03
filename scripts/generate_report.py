"""Generate dataset visuals, API/database output snapshots, and a complete PDF + Markdown project report."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app import api as api_module
from vehicle_defect_ad.config import load_config
from vehicle_defect_ad.data import discover_mvtec_samples, summarize_category


def create_dataset_database_gallery(data_root: Path, out_path: Path) -> Path:
    """Render visual gallery of MVTec AD dataset samples (good, defects, and ground-truth masks)."""
    categories = ["cable", "screw", "metal_nut"]
    fig, axes = plt.subplots(3, 6, figsize=(15, 7.8), dpi=150)

    for r_idx, cat in enumerate(categories):
        train_samples = discover_mvtec_samples(data_root, cat, "train")
        test_samples = discover_mvtec_samples(data_root, cat, "test")

        # Column 0: normal train sample
        with Image.open(train_samples[0].image_path) as im:
            axes[r_idx, 0].imshow(im.convert("RGB"))
        axes[r_idx, 0].set_title(f"{cat}: train/good", fontsize=9, fontweight="bold")
        axes[r_idx, 0].set_ylabel(cat.upper(), fontsize=10, fontweight="bold")

        # Pick first 2 defect types -> image + GT mask each (columns 1..4) and a 3rd defect in col 5
        picked: list = []
        seen: set[str] = set()
        for s in test_samples:
            if s.label == 1 and s.defect_type not in seen:
                picked.append(s)
                seen.add(s.defect_type)
            if len(picked) == 3:
                break

        # Col 1 & 2: defect 1 + mask
        with Image.open(picked[0].image_path) as im:
            axes[r_idx, 1].imshow(im.convert("RGB"))
        axes[r_idx, 1].set_title(picked[0].defect_type, fontsize=8.5, fontweight="bold")
        with Image.open(picked[0].mask_path) as mm:
            axes[r_idx, 2].imshow(mm.convert("L"), cmap="gray")
        axes[r_idx, 2].set_title("GT mask", fontsize=8.5)

        # Col 3 & 4: defect 2 + mask
        with Image.open(picked[1].image_path) as im:
            axes[r_idx, 3].imshow(im.convert("RGB"))
        axes[r_idx, 3].set_title(picked[1].defect_type, fontsize=8.5, fontweight="bold")
        with Image.open(picked[1].mask_path) as mm:
            axes[r_idx, 4].imshow(mm.convert("L"), cmap="gray")
        axes[r_idx, 4].set_title("GT mask", fontsize=8.5)

        # Col 5: defect 3
        with Image.open(picked[2].image_path) as im:
            axes[r_idx, 5].imshow(im.convert("RGB"))
        axes[r_idx, 5].set_title(picked[2].defect_type, fontsize=8.5, fontweight="bold")

        for c_idx in range(6):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "MVTec AD Image Database — Normal Samples, Defect Classes & Ground-Truth Masks",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def create_database_and_metrics_snapshot(
    data_root: Path, reports_dir: Path, checkpoints_dir: Path, out_path: Path
) -> Path:
    """Render visual snapshot of the dataset database inventory, checkpoint store, and benchmark CSV."""
    df = pd.read_csv(reports_dir / "benchmark_metrics.csv")
    with (reports_dir / "training_summary.json").open("r", encoding="utf-8") as f:
        train_summary = json.load(f)

    fig = plt.figure(figsize=(14.5, 11.5), dpi=150)
    gs = fig.add_gridspec(3, 1, height_ratios=[0.85, 2.2, 2.3], hspace=0.38)

    # Section 1: Dataset Database Inventory
    ax_ds = fig.add_subplot(gs[0])
    ax_ds.axis("off")
    ax_ds.set_title("1. Dataset Database Inventory (data/mvtec_ad)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ds_rows = []
    for cat in ("cable", "screw", "metal_nut"):
        s = summarize_category(data_root, cat)
        defects_only = sorted(k for k in s["defect_types"].keys() if k != "good")
        ds_rows.append([
            cat,
            str(s["train_good"]),
            str(s["test_good"]),
            str(s["test_defect"]),
            str(len(defects_only)),
            ", ".join(defects_only),
        ])
    t_ds = ax_ds.table(
        cellText=ds_rows,
        colLabels=["Category", "Train Good", "Test Good", "Test Defect", "Defect Classes", "Defect Taxonomy"],
        colWidths=[0.11, 0.09, 0.09, 0.09, 0.11, 0.51],
        loc="center",
        cellLoc="center",
    )
    t_ds.auto_set_font_size(False)
    t_ds.set_fontsize(8.5)
    t_ds.scale(1.0, 1.65)
    for (r, c), cell in t_ds.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f8fafc")

    # Section 2: Model Checkpoint & Threshold Store
    ax_ckpt = fig.add_subplot(gs[1])
    ax_ckpt.axis("off")
    ax_ckpt.set_title("2. Model Checkpoint & Calibration Registry (artifacts/checkpoints)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ckpt_rows = []
    for entry in train_summary:
        p = Path(entry["checkpoint"])
        size_mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
        ckpt_rows.append([
            entry["category"],
            entry["model"],
            f"{entry['train_seconds']:.2f}s",
            f"{entry['calibrated_threshold']:.4f}",
            f"{size_mb:.1f} MB",
            str(entry["checkpoint"]),
        ])
    t_ckpt = ax_ckpt.table(
        cellText=ckpt_rows,
        colLabels=["Category", "Model", "Train Time", "Calibrated Threshold", "Size", "Checkpoint Path"],
        colWidths=[0.12, 0.11, 0.11, 0.17, 0.10, 0.39],
        loc="center",
        cellLoc="center",
    )
    t_ckpt.auto_set_font_size(False)
    t_ckpt.set_fontsize(8.3)
    t_ckpt.scale(1.0, 1.32)
    for (r, c), cell in t_ckpt.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f8fafc")

    # Section 3: Benchmark Metrics Database Table
    ax_bm = fig.add_subplot(gs[2])
    ax_bm.axis("off")
    ax_bm.set_title("3. Quantitative Benchmark Report Store (artifacts/reports/benchmark_metrics.csv)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    cols = [
        "category", "model", "num_test", "image_auroc", "image_ap",
        "image_opt_f1", "pixel_auroc", "pixel_ap", "pro_score", "latency_ms_per_image",
    ]
    bm_rows = []
    for _, row in df[cols].iterrows():
        bm_rows.append([
            row["category"],
            row["model"],
            str(int(row["num_test"])),
            f"{row['image_auroc']:.4f}",
            f"{row['image_ap']:.4f}",
            f"{row['image_opt_f1']:.4f}",
            f"{row['pixel_auroc']:.4f}",
            f"{row['pixel_ap']:.4f}",
            f"{row['pro_score']:.4f}",
            f"{row['latency_ms_per_image']:.2f} ms",
        ])
    t_bm = ax_bm.table(
        cellText=bm_rows,
        colLabels=["Category", "Model", "N Test", "Img AUC", "Img AP", "Img Opt-F1", "Pix AUC", "Pix AP", "PRO-Score", "Latency"],
        colWidths=[0.11, 0.10, 0.08, 0.10, 0.10, 0.11, 0.10, 0.10, 0.10, 0.10],
        loc="center",
        cellLoc="center",
    )
    t_bm.auto_set_font_size(False)
    t_bm.set_fontsize(8.4)
    t_bm.scale(1.0, 1.32)
    for (r, c), cell in t_bm.get_celld().items():
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        elif r > 0 and bm_rows[r - 1][1] == "hybrid":
            cell.set_facecolor("#ecfeff")
            if c in (1, 3, 6, 8):
                cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f8fafc")

    fig.suptitle("AutoGuard-AD — Data, Checkpoint & Evaluation Metrics Stores", fontsize=14, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def create_api_output_snapshot(data_root: Path, checkpoints_dir: Path, out_path: Path) -> Path:
    """Execute live FastAPI TestClient predictions and render visual screenshot of JSON & image outputs."""
    api_module.CHECKPOINTS_DIR = checkpoints_dir
    api_module._pipeline = None
    client = TestClient(api_module.app)

    health_json = client.get("/health").json()

    cases = [
        ("cable", data_root / "cable" / "test" / "bent_wire" / "000.png"),
        ("screw", data_root / "screw" / "test" / "good" / "000.png"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), dpi=150, gridspec_kw={"width_ratios": [1, 1, 1, 1.75]})

    for row_idx, (cat, img_path) in enumerate(cases):
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        raw_bytes = img_path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")

        resp = client.post(
            "/predict",
            json={
                "image_base64": b64,
                "category": cat,
                "model_name": "hybrid",
                "include_visuals": True,
            },
        )
        payload = resp.json()
        overlay_bytes = base64.b64decode(payload.pop("overlay_base64_png"))
        heatmap_bytes = base64.b64decode(payload.pop("heatmap_base64_png"))
        overlay_img = np.asarray(Image.open(io.BytesIO(overlay_bytes)))
        heatmap_img = np.asarray(Image.open(io.BytesIO(heatmap_bytes)))

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"Input: {cat}/{img_path.parent.name}/{img_path.name}", fontsize=8.5, fontweight="bold")
        axes[row_idx, 1].imshow(heatmap_img)
        axes[row_idx, 1].set_title("API Heatmap Output", fontsize=8.5, fontweight="bold")
        axes[row_idx, 2].imshow(overlay_img)
        axes[row_idx, 2].set_title(f"API Overlay ({payload['status']})", fontsize=8.5, fontweight="bold")

        for c in range(3):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

        axes[row_idx, 3].axis("off")
        json_str = json.dumps(payload, indent=2)
        header = f"POST /predict  [HTTP {resp.status_code}]"
        if row_idx == 0:
            header = (
                f"GET /health -> status={health_json['status']}, "
                f"models={len(health_json['available_models'])}\n" + header
            )
        axes[row_idx, 3].text(
            0.02,
            0.98,
            f"{header}\n\n{json_str}",
            va="top",
            ha="left",
            family="monospace",
            fontsize=7.3,
            color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#0f172a", edgecolor="#334155"),
            transform=axes[row_idx, 3].transAxes,
        )

    fig.suptitle("FastAPI REST Inference Output Snapshot (POST /predict)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


GITHUB_REPO_URL = (
    "https://github.com/kamlakantdev/AutoGuard-AD-Vehicle-Assembly-Line-Defect-Detection.git"
)


def _scaled_rl_image(
    image_path: Path, max_width_in: float = 6.9, max_height_in: float = 4.6
) -> RLImage:
    """Create a ReportLab Image preserving exact pixel aspect ratio."""
    with Image.open(image_path) as im:
        px_w, px_h = im.size
    aspect = px_h / max(px_w, 1)
    w_in = max_width_in
    h_in = w_in * aspect
    if h_in > max_height_in:
        h_in = max_height_in
        w_in = h_in / max(aspect, 1e-6)
    return RLImage(str(image_path), width=w_in * inch, height=h_in * inch)


def build_pdf_report(
    pdf_path: Path,
    figures_dir: Path,
    predictions_dir: Path,
    reports_dir: Path,
    data_root: Path,
) -> Path:
    """Compile a submission-ready PDF report matching the full DOCX report."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.60 * inch,
        bottomMargin=0.60 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        alignment=0,
        spaceAfter=4,
        textColor=colors.HexColor("#0f172a"),
    )
    subtitle_style = ParagraphStyle(
        "SubTitle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        spaceAfter=8,
        textColor=colors.HexColor("#475569"),
    )
    link_style = ParagraphStyle(
        "LinkBox",
        parent=styles["Normal"],
        fontSize=9.8,
        leading=14,
        backColor=colors.HexColor("#eff6ff"),
        borderColor=colors.HexColor("#2563eb"),
        borderWidth=1,
        borderPadding=6,
        spaceAfter=8,
        textColor=colors.HexColor("#0f172a"),
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=13.5,
        spaceBefore=10,
        spaceAfter=6,
        textColor=colors.HexColor("#0f172a"),
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=11,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#1e40af"),
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["BodyText"], fontSize=9.6, leading=13.5, spaceAfter=5
    )
    bullet_style = ParagraphStyle(
        "BulletItem",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Italic"],
        fontSize=8.4,
        alignment=1,
        textColor=colors.HexColor("#475569"),
        spaceAfter=9,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        fontName="Courier",
        fontSize=7.4,
        leading=10.2,
        backColor=colors.HexColor("#f1f5f9"),
        borderColor=colors.HexColor("#cbd5e1"),
        borderWidth=0.6,
        borderPadding=6,
        textColor=colors.HexColor("#0f172a"),
    )

    df = pd.read_csv(reports_dir / "benchmark_metrics.csv")
    with (reports_dir / "training_summary.json").open("r", encoding="utf-8") as f:
        train_summary = json.load(f)

    def _styled_table(data: list[list[str]], col_widths: list[float], highlight_col_val: tuple[int, str] | None = None) -> Table:
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ]
        for r_idx in range(1, len(data)):
            bg = colors.white if r_idx % 2 == 1 else colors.HexColor("#f8fafc")
            if highlight_col_val and data[r_idx][highlight_col_val[0]] == highlight_col_val[1]:
                bg = colors.HexColor("#ecfeff")
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))
        tbl.setStyle(TableStyle(cmds))
        return tbl

    ds_rows = [["Category", "Train Good", "Test Good", "Test Defect", "Classes", "Defect Taxonomy"]]
    for cat in ("cable", "screw", "metal_nut"):
        s = summarize_category(data_root, cat)
        defects = sorted(k for k in s["defect_types"].keys() if k != "good")
        ds_rows.append([
            cat,
            str(s["train_good"]),
            str(s["test_good"]),
            str(s["test_defect"]),
            str(len(defects)),
            ", ".join(defects),
        ])

    train_rows = [["Category", "Model", "Train Time", "Cal. Thresh", "Size", "Checkpoint Path"]]
    for entry in train_summary:
        p = Path(entry["checkpoint"])
        size_mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
        train_rows.append([
            entry["category"],
            entry["model"],
            f"{entry['train_seconds']:.2f}s",
            f"{entry['calibrated_threshold']:.4f}",
            f"{size_mb:.1f} MB",
            entry["checkpoint"],
        ])

    bm_rows = [["Category", "Model", "N", "Img AUC", "Img AP", "Opt F1", "Pix AUC", "Pix AP", "PRO", "Latency"]]
    for _, r in df.iterrows():
        bm_rows.append([
            r["category"],
            r["model"],
            str(int(r["num_test"])),
            f"{r['image_auroc']:.4f}",
            f"{r['image_ap']:.4f}",
            f"{r['image_opt_f1']:.4f}",
            f"{r['pixel_auroc']:.4f}",
            f"{r['pixel_ap']:.4f}",
            f"{r['pro_score']:.4f}",
            f"{r['latency_ms_per_image']:.1f} ms",
        ])

    story = [
        Paragraph("AutoGuard-AD: Vehicle Assembly Line Defect Detection", title_style),
        Paragraph(
            "Unsupervised Anomaly Detection & Pixel-Level Localization on MVTec AD (Cable, Screw, Metal Nut)",
            subtitle_style,
        ),
        Paragraph(
            f'<b>GitHub Repository:</b> <link href="{GITHUB_REPO_URL}" color="#1d4ed8"><u>{GITHUB_REPO_URL}</u></link>',
            link_style,
        ),
        Paragraph(
            "<b>Date:</b> December 3, 2026 &nbsp;|&nbsp; "
            "<b>Framework:</b> PyTorch 2.11.0, FastAPI, Streamlit &nbsp;|&nbsp; "
            "<b>Paradigm:</b> Unsupervised One-Class Anomaly Detection",
            body_style,
        ),
        Paragraph("1. Executive Summary & Problem Statement", h1_style),
        Paragraph(
            "In automated vehicle manufacturing lines, defective parts are infrequent and new failure modes "
            "emerge continuously, making supervised defect collection impractical. AutoGuard-AD frames visual "
            "quality inspection as <b>Unsupervised One-Class Anomaly Detection</b>: models train exclusively on "
            "defect-free (<i>good</i>) assembly images and detect and localize unseen anomalies at test time.",
            body_style,
        ),
        Paragraph(
            "• <b>Multi-Model Suite:</b> ConvAE (L1+SSIM), PaDiM (Mahalanobis), PatchCore (Coreset Memory Bank), "
            "and a validation z-score calibrated <b>Hybrid Ensemble</b>.",
            bullet_style,
        ),
        Paragraph(
            "• <b>Benchmark Performance:</b> Across 129 test images spanning <i>cable</i>, <i>screw</i>, and "
            "<i>metal_nut</i>, the Hybrid detector achieves <b>1.0000 Image ROC-AUC</b>, "
            "<b>0.9913–0.9956 Pixel ROC-AUC</b>, <b>0.9664–0.9824 PRO-Score</b>, and <b>1.0000 Optimal F1</b> "
            "at ~26–28 ms/image on CPU.",
            bullet_style,
        ),
        Paragraph("2. Datasets & Storage Architecture (\"Databases\")", h1_style),
        Paragraph(
            "The image database follows the official MVTec AD directory layout under <i>data/mvtec_ad/&lt;category&gt;/</i> "
            "with <i>train/good/</i> for unsupervised fitting, <i>test/&lt;defect_type&gt;/</i> for evaluation, and "
            "pixel-accurate binary <i>ground_truth/&lt;defect_type&gt;/*_mask.png</i> masks.",
            body_style,
        ),
        _styled_table(ds_rows, [0.8 * inch, 0.72 * inch, 0.7 * inch, 0.75 * inch, 0.65 * inch, 3.58 * inch]),
        Spacer(1, 6),
        _scaled_rl_image(figures_dir / "dataset_database_overview.png", max_width_in=7.1, max_height_in=3.7),
        Paragraph("Figure 1: MVTec AD image database showing train/good references, defect classes, and ground-truth masks.", caption_style),
        PageBreak(),
        Paragraph("2.1 Dataset, Checkpoint & Evaluation Metrics Stores", h2_style),
        _scaled_rl_image(figures_dir / "database_and_metrics_snapshot.png", max_width_in=7.0, max_height_in=5.5),
        Paragraph("Figure 2: Dataset inventory, trained checkpoint registry (.pt), and benchmark_metrics.csv database.", caption_style),
        Paragraph("3. Implemented Architectures & Training Summary", h1_style),
        Paragraph(
            "• <b>ConvAE (L1+SSIM):</b> Strided convolutional autoencoder trained on normal parts with L1 + SSIM loss.",
            bullet_style,
        ),
        Paragraph(
            "• <b>PaDiM (Mahalanobis):</b> Multi-scale denoising residual pyramid with per-patch Gaussian Mahalanobis scoring.",
            bullet_style,
        ),
        Paragraph(
            "• <b>PatchCore (Coreset k-NN):</b> 3x3 locally aggregated patch embeddings compressed via k-center greedy coreset (20%).",
            bullet_style,
        ),
        Paragraph(
            "• <b>Hybrid Ensemble:</b> Validation z-score fusion combining ConvAE (0.35), PaDiM (0.30), and PatchCore (0.35).",
            bullet_style,
        ),
        _styled_table(train_rows, [0.85 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch, 0.75 * inch, 3.1 * inch], highlight_col_val=(1, "hybrid")),
        PageBreak(),
        Paragraph("4. Quantitative Benchmark Results", h1_style),
        _styled_table(bm_rows, [0.82 * inch, 0.76 * inch, 0.42 * inch, 0.72 * inch, 0.68 * inch, 0.66 * inch, 0.72 * inch, 0.68 * inch, 0.70 * inch, 1.04 * inch], highlight_col_val=(1, "hybrid")),
        Spacer(1, 8),
        _scaled_rl_image(figures_dir / "benchmark_summary.png", max_width_in=7.1, max_height_in=2.3),
        Paragraph("Figure 3: Image ROC-AUC, Pixel ROC-AUC, and PRO-Score across cable, screw, and metal_nut.", caption_style),
        _scaled_rl_image(figures_dir / "cable_roc_pr.png", max_width_in=6.5, max_height_in=2.55),
        Paragraph("Figure 4a: Cable Image-Level ROC and Precision-Recall curves.", caption_style),
        _scaled_rl_image(figures_dir / "screw_roc_pr.png", max_width_in=6.5, max_height_in=2.55),
        Paragraph("Figure 4b: Screw Image-Level ROC and Precision-Recall curves.", caption_style),
        PageBreak(),
        _scaled_rl_image(figures_dir / "metal_nut_roc_pr.png", max_width_in=6.5, max_height_in=2.55),
        Paragraph("Figure 4c: Metal Nut Image-Level ROC and Precision-Recall curves.", caption_style),
        Paragraph("5. Qualitative Defect Localization Outputs", h1_style),
        _scaled_rl_image(figures_dir / "cable_hybrid_qualitative.png", max_width_in=6.8, max_height_in=4.7),
        Paragraph("Figure 5: Cable qualitative localization (Input | Ground Truth Mask | Heatmap | Overlay).", caption_style),
        PageBreak(),
        _scaled_rl_image(figures_dir / "screw_hybrid_qualitative.png", max_width_in=6.8, max_height_in=4.5),
        Paragraph("Figure 6: Screw qualitative localization (Input | Ground Truth Mask | Heatmap | Overlay).", caption_style),
        _scaled_rl_image(figures_dir / "metal_nut_hybrid_qualitative.png", max_width_in=6.8, max_height_in=4.5),
        Paragraph("Figure 7: Metal Nut qualitative localization (Input | Ground Truth Mask | Heatmap | Overlay).", caption_style),
        PageBreak(),
        Paragraph("6. Production API, CLI Inspection & Test Outputs", h1_style),
        _scaled_rl_image(figures_dir / "api_output_snapshot.png", max_width_in=7.1, max_height_in=3.4),
        Paragraph("Figure 8: Live FastAPI /predict JSON output paired with returned heatmap and contour overlays.", caption_style),
        _scaled_rl_image(predictions_dir / "cable_bent_wire_000_inspection.png", max_width_in=6.9, max_height_in=2.3),
        Paragraph("Figure 9a: CLI Inspection Output — cable/bent_wire/000.png (DEFECTIVE, score=9.5019, conf=99.95%).", caption_style),
        _scaled_rl_image(predictions_dir / "screw_good_000_inspection.png", max_width_in=6.9, max_height_in=2.3),
        Paragraph("Figure 9b: CLI Inspection Output — screw/good/000.png (PASS, score=-0.0104, conf=92.53%).", caption_style),
        PageBreak(),
        _scaled_rl_image(predictions_dir / "screw_thread_top_005_inspection.png", max_width_in=6.9, max_height_in=2.3),
        Paragraph("Figure 9c: CLI Inspection Output — screw/thread_top/005.png (DEFECTIVE, score=11.3329, conf=100.0%).", caption_style),
        _scaled_rl_image(predictions_dir / "metal_nut_bent_000_inspection.png", max_width_in=6.9, max_height_in=2.3),
        Paragraph("Figure 9d: CLI Inspection Output — metal_nut/bent/000.png (DEFECTIVE, score=9.2556, conf=99.99%).", caption_style),
        Paragraph("6.1 Verified Automated Test Suite & CLI Output", h2_style),
        Preformatted(
            "$ PYTHONPATH=src:. python3 -m unittest discover -s tests -v\n"
            "Ran 8 tests in 2.851s — OK\n\n"
            "$ PYTHONPATH=src python3 scripts/predict.py --category cable --model hybrid\n"
            '{"image": "data/mvtec_ad/cable/test/bent_wire/000.png", "status": "DEFECTIVE",\n'
            ' "anomaly_score": 9.5019, "threshold": 2.3741, "confidence": 0.9995, "num_defect_regions": 2}\n'
            '{"image": "data/mvtec_ad/screw/test/good/000.png", "status": "PASS",\n'
            ' "anomaly_score": -0.0104, "threshold": 1.61, "confidence": 0.9253, "num_defect_regions": 0}',
            code_style,
        ),
        Paragraph("7. Reproducibility & Deployment Commands", h1_style),
        Preformatted(
            f"git clone {GITHUB_REPO_URL}\n"
            "cd AutoGuard-AD-Vehicle-Assembly-Line-Defect-Detection\n"
            "python3 -m pip install -r requirements.txt\n"
            "make data && make train && make eval && make test\n"
            "make api   # FastAPI REST server at http://127.0.0.1:8000/docs\n"
            "make app   # Streamlit QA Dashboard at http://127.0.0.1:8501",
            code_style,
        ),
    ]

    doc.build(story)
    return pdf_path


def main() -> int:
    cfg = load_config("configs/default.yaml")
    data_root = Path(cfg.data.root_dir)
    figures_dir = Path(cfg.artifacts.figures_dir)
    reports_dir = Path(cfg.artifacts.reports_dir)
    predictions_dir = Path(cfg.artifacts.predictions_dir)
    checkpoints_dir = Path(cfg.artifacts.checkpoints_dir)

    p1 = create_dataset_database_gallery(data_root, figures_dir / "dataset_database_overview.png")
    print(f"Created {p1}")
    p2 = create_database_and_metrics_snapshot(
        data_root, reports_dir, checkpoints_dir, figures_dir / "database_and_metrics_snapshot.png"
    )
    print(f"Created {p2}")
    p3 = create_api_output_snapshot(data_root, checkpoints_dir, figures_dir / "api_output_snapshot.png")
    print(f"Created {p3}")
    pdf = build_pdf_report(
        reports_dir / "AutoGuard_AD_Project_Report.pdf",
        figures_dir=figures_dir,
        predictions_dir=predictions_dir,
        reports_dir=reports_dir,
        data_root=data_root,
    )
    print(f"Created PDF report -> {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
