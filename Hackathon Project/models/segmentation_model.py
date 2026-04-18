"""
UNet semantic segmentation model for satellite disaster damage assessment.

Classes:
  0 = Background
  1 = Water / Flood
  2 = Damaged Buildings
  3 = Road Blockages
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive Conv-BN-ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    """Upsample then DoubleConv with skip connection."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Pad if needed (handle odd dimensions)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                         diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    Lightweight UNet for disaster damage semantic segmentation.
    
    Args:
        n_channels: number of input bands (3 for RGB, 6 for multi-spectral)
        n_classes: number of output classes (4 for this project)
        bilinear: use bilinear upsampling instead of transposed convolutions
        base_features: base channel width (64 standard, 32 for faster inference)
    """

    def __init__(self, n_channels: int = 3, n_classes: int = 4, 
                 bilinear: bool = True, base_features: int = 32):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        bf = base_features

        self.inc = DoubleConv(n_channels, bf)
        self.down1 = Down(bf, bf * 2)
        self.down2 = Down(bf * 2, bf * 4)
        self.down3 = Down(bf * 4, bf * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(bf * 8, bf * 16 // factor)

        self.up1 = Up(bf * 16, bf * 8 // factor, bilinear)
        self.up2 = Up(bf * 8, bf * 4 // factor, bilinear)
        self.up3 = Up(bf * 4, bf * 2 // factor, bilinear)
        self.up4 = Up(bf * 2, bf, bilinear)
        self.outc = OutConv(bf, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


def build_model(n_channels: int = 3, n_classes: int = 5, 
                device: str = "cpu") -> UNet:
    """Instantiate and return a UNet model on the target device."""
    model = UNet(n_channels=n_channels, n_classes=n_classes, base_features=32)
    model = model.to(device)
    return model


if __name__ == "__main__":
    model = build_model(n_channels=3, n_classes=4)
    x = torch.randn(1, 3, 256, 256)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")  # expected: (1, 4, 256, 256)
