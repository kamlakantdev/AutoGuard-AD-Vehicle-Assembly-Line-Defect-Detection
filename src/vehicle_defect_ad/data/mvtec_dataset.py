"""Standard MVTec AD PyTorch Dataset and inspection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from vehicle_defect_ad.data.transforms import preprocess_image, preprocess_mask

MVTEC_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

VEHICLE_ASSEMBLY_CATEGORIES = ("cable", "screw", "metal_nut")


@dataclass(frozen=True)
class MVTecSample:
    """Metadata descriptor for a single MVTec AD sample."""

    image_path: Path
    mask_path: Path | None
    category: str
    split: str
    defect_type: str
    label: int  # 0 = normal (good), 1 = anomalous (defect)


def discover_mvtec_samples(
    root_dir: str | Path,
    category: str,
    split: str = "train",
) -> list[MVTecSample]:
    """Scan an MVTec AD category directory for train or test samples."""
    root = Path(root_dir)
    cat_dir = root / category
    if not cat_dir.exists():
        raise FileNotFoundError(
            f"Category '{category}' directory not found at {cat_dir}. "
            f"Run scripts/generate_sample_data.py or scripts/download_mvtec.py first."
        )

    split_dir = cat_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    gt_dir = cat_dir / "ground_truth"
    samples: list[MVTecSample] = []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    defect_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
    for defect_dir in defect_dirs:
        defect_type = defect_dir.name
        is_good = defect_type == "good"
        label = 0 if is_good else 1

        image_files = sorted(
            p for p in defect_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        for img_path in image_files:
            mask_path: Path | None = None
            if split == "test" and not is_good and gt_dir.exists():
                candidate = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                if candidate.exists():
                    mask_path = candidate
                else:
                    alt = gt_dir / defect_type / f"{img_path.stem}.png"
                    if alt.exists():
                        mask_path = alt

            samples.append(
                MVTecSample(
                    image_path=img_path,
                    mask_path=mask_path,
                    category=category,
                    split=split,
                    defect_type=defect_type,
                    label=label,
                )
            )

    return samples


class MVTecADDataset(Dataset):
    """PyTorch Dataset following the official MVTec Anomaly Detection structure."""

    def __init__(
        self,
        root_dir: str | Path,
        category: str,
        split: str = "train",
        image_size: int = 128,
        normalize: bool = True,
        samples: list[MVTecSample] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.normalize = normalize
        self.samples = (
            samples
            if samples is not None
            else discover_mvtec_samples(self.root_dir, category, split)
        )
        if not self.samples:
            raise ValueError(
                f"No images discovered for category='{category}', split='{split}' in {self.root_dir}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        with Image.open(sample.image_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        image_tensor = preprocess_image(rgb, self.image_size, normalize=self.normalize)

        if sample.mask_path is not None:
            with Image.open(sample.mask_path) as m_im:
                mask_raw = np.asarray(m_im.convert("L"), dtype=np.uint8)
            mask_tensor = preprocess_mask(mask_raw, self.image_size)
        else:
            mask_tensor = torch.zeros(
                (1, self.image_size, self.image_size), dtype=torch.float32
            )

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(sample.label, dtype=torch.long),
            "defect_type": sample.defect_type,
            "category": sample.category,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path) if sample.mask_path else "",
        }


def build_dataloaders(
    root_dir: str | Path,
    category: str,
    image_size: int = 128,
    batch_size: int = 16,
    num_workers: int = 0,
    val_split: float = 0.15,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train (good-only), calibration/val (good-only), and test dataloaders."""
    all_train = discover_mvtec_samples(root_dir, category, split="train")
    rng = np.random.default_rng(seed)
    indices = np.arange(len(all_train))
    rng.shuffle(indices)

    n_val = max(1, int(round(len(all_train) * val_split))) if len(all_train) > 4 else 0
    val_idx = set(indices[:n_val].tolist())
    train_samples = [s for i, s in enumerate(all_train) if i not in val_idx]
    val_samples = [s for i, s in enumerate(all_train) if i in val_idx] or train_samples[:2]

    train_ds = MVTecADDataset(
        root_dir, category, split="train", image_size=image_size, samples=train_samples
    )
    val_ds = MVTecADDataset(
        root_dir, category, split="train", image_size=image_size, samples=val_samples
    )
    test_ds = MVTecADDataset(
        root_dir, category, split="test", image_size=image_size
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader


def summarize_category(root_dir: str | Path, category: str) -> dict[str, Any]:
    """Return sample counts and defect breakdown for an MVTec AD category."""
    train_samples = discover_mvtec_samples(root_dir, category, "train")
    test_samples = discover_mvtec_samples(root_dir, category, "test")
    defect_counts: dict[str, int] = {}
    for s in test_samples:
        defect_counts[s.defect_type] = defect_counts.get(s.defect_type, 0) + 1
    return {
        "category": category,
        "train_good": len(train_samples),
        "test_total": len(test_samples),
        "test_good": defect_counts.get("good", 0),
        "test_defect": sum(v for k, v in defect_counts.items() if k != "good"),
        "defect_types": defect_counts,
    }
