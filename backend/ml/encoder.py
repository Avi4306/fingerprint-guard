import torch
import torch.nn as nn

from ml.layers import ConvBlock


class Encoder(nn.Module):
    """
    Embeds a message into an image as a small residual.

    The message is projected to a feature vector and broadcast over every pixel,
    so the network is fully convolutional and works on images of any size.
    Inputs are in [0, 1]; the output is clamped back to [0, 1].
    """

    def __init__(self, message_bits: int, channels: int = 32, depth: int = 4) -> None:
        super().__init__()
        self.message_proj = nn.Linear(message_bits, channels)
        self.stem = ConvBlock(3 + channels, channels)
        self.body = nn.Sequential(*[ConvBlock(channels, channels) for _ in range(depth)])
        self.head = nn.Conv2d(channels, 3, kernel_size=1)
        # Start close to identity so early training does not destroy the image.
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        _, _, height, width = image.shape
        projected = self.message_proj(message * 2.0 - 1.0)
        message_map = projected[:, :, None, None].expand(-1, -1, height, width)
        features = self.stem(torch.cat([image * 2.0 - 1.0, message_map], dim=1))
        residual = self.head(self.body(features))
        return (image + residual).clamp(0.0, 1.0)
