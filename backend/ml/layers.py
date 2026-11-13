import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """3x3 convolution, batch norm and ReLU. Padding keeps spatial size."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def ste_quantize(x: torch.Tensor) -> torch.Tensor:
    """
    Round to 8-bit levels in the forward pass, with identity gradients.
    Training through this makes the learned watermark survive the uint8 storage step.
    """
    clamped = x.clamp(0.0, 1.0)
    quantized = torch.round(clamped * 255.0) / 255.0
    return clamped + (quantized - clamped).detach()
