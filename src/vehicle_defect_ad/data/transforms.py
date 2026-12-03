"""Preprocessing and augmentation transforms using Pillow/NumPy/PyTorch."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(
    image_rgb: np.ndarray,
    image_size: int = 128,
    normalize: bool = True,
) -> torch.Tensor:
    """Resize an RGB uint8 image and convert to CHW float32 tensor."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {image_rgb.shape}")

    pil_img = Image.fromarray(image_rgb.astype(np.uint8)).resize(
        (image_size, image_size), resample=Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    if normalize:
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    return tensor


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW tensor back to uint8 HWC RGB image."""
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr = arr.transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return arr


def preprocess_mask(mask: np.ndarray, image_size: int = 128) -> torch.Tensor:
    """Resize a 2D binary mask to 1xHxW float32 tensor with values in {0.0, 1.0}."""
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    pil_mask = Image.fromarray(mask.astype(np.uint8)).resize(
        (image_size, image_size), resample=Image.Resampling.NEAREST
    )
    resized = np.asarray(pil_mask, dtype=np.uint8)
    binary = (resized > 127).astype(np.float32)
    return torch.from_numpy(binary).unsqueeze(0)
