"""Multi-scale feature extractor backbone (pure PyTorch + optional torchvision)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class ResidualBlock(nn.Module):
    """Lightweight residual conv block with GroupNorm/BatchNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class MultiScaleEncoder(nn.Module):
    """Pure-PyTorch 3-stage multi-scale feature pyramid encoder.

    Produces feature maps at strides 2, 4, and 8 and can be pre-trained with
    a self-supervised denoising autoencoder head on normal training images.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResidualBlock(c1, c1, stride=1)  # stride 2
        self.stage2 = ResidualBlock(c1, c2, stride=2)  # stride 4
        self.stage3 = ResidualBlock(c2, c3, stride=2)  # stride 8
        self.out_channels = [c1, c2, c3]

        # Lightweight decoder used only during self-supervised pretext training
        self.pretext_decoder = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c1, 3, kernel_size=4, stride=2, padding=1),
        )

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = self.stem(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return [f1, f2, f3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        target_size = feats[1].shape[-2:]  # align pyramid at stride 4 (e.g. 32x32 for 128px)
        aligned = [
            F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            if f.shape[-2:] != target_size
            else f
            for f in feats
        ]
        return torch.cat(aligned, dim=1)

    def pretrain_denoising(
        self,
        train_loader: DataLoader,
        device: torch.device,
        epochs: int = 10,
        lr: float = 2e-3,
    ) -> list[float]:
        """Self-supervised denoising pretext training on defect-free images."""
        self.to(device)
        self.train()
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        losses: list[float] = []
        for _ in range(epochs):
            epoch_loss = 0.0
            count = 0
            for batch in train_loader:
                imgs = batch["image"].to(device)
                noisy = imgs + 0.15 * torch.randn_like(imgs)
                feats = self.forward_features(noisy)
                recon = self.pretext_decoder(feats[-1])
                loss = F.l1_loss(recon, imgs) + F.mse_loss(recon, imgs)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * imgs.size(0)
                count += imgs.size(0)
            losses.append(epoch_loss / max(count, 1))
        self.eval()
        return losses


class BackboneWrapper(nn.Module):
    """Unified multi-scale feature extractor supporting custom CNN or torchvision ResNets."""

    def __init__(self, backbone_name: str = "multiscale_cnn", base_channels: int = 32) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.base_channels = base_channels
        self._is_torchvision = False

        if backbone_name in ("resnet18", "wide_resnet50_2"):
            try:
                import torchvision.models as tv_models  # type: ignore

                if backbone_name == "resnet18":
                    net = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
                else:
                    net = tv_models.wide_resnet50_2(
                        weights=tv_models.Wide_ResNet50_2_Weights.DEFAULT
                    )
                self.net = net
                self._is_torchvision = True
                for p in self.net.parameters():
                    p.requires_grad_(False)
                self.net.eval()
                self.total_channels = 192 if backbone_name == "resnet18" else 1536
                return
            except Exception:
                # Fallback cleanly to pure-PyTorch encoder when torchvision/weights unavailable
                self.backbone_name = "multiscale_cnn"

        self.encoder = MultiScaleEncoder(base_channels=base_channels)
        self.total_channels = sum(self.encoder.out_channels)

    def maybe_pretrain(
        self, train_loader: DataLoader, device: torch.device, epochs: int = 10
    ) -> list[float]:
        if self._is_torchvision:
            self.net.to(device)
            self.net.eval()
            return []
        return self.encoder.pretrain_denoising(train_loader, device=device, epochs=epochs)

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        """Extract aligned multi-scale feature tensor [B, C, Hf, Wf] + gradient cues."""
        if self._is_torchvision:
            n = self.net
            x0 = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            l1 = n.layer1(x0)
            l2 = n.layer2(l1)
            l3 = n.layer3(l2)
            target = l2.shape[-2:]
            l1_up = F.interpolate(l1, size=target, mode="bilinear", align_corners=False)
            l3_up = F.interpolate(l3, size=target, mode="bilinear", align_corners=False)
            return torch.cat([l1_up, l2, l3_up], dim=1)

        self.encoder.eval()
        deep_feats = self.encoder(x)
        # Also include low-level spatial color & Sobel-like edge intensity at same resolution
        # so fine scratches and color swaps remain sharply localized.
        target_size = deep_feats.shape[-2:]
        img_down = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        dx = img_down[:, :, :, 1:] - img_down[:, :, :, :-1]
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = img_down[:, :, 1:, :] - img_down[:, :, :-1, :]
        dy = F.pad(dy, (0, 0, 0, 1))
        grad_mag = torch.sqrt(dx**2 + dy**2 + 1e-8)
        return torch.cat([deep_feats, img_down * 1.5, grad_mag * 1.5], dim=1)
