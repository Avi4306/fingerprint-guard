import torch
import torch.nn as nn

from ml.layers import ConvBlock


class Decoder(nn.Module):
    """
    Blind decoder. Returns one logit per payload bit.
    Global average pooling makes the output independent of image size, and it
    works on crops and resized copies.
    """

    def __init__(self, message_bits: int, channels: int = 32, depth: int = 6) -> None:
        super().__init__()
        blocks = [ConvBlock(3, channels)] + [ConvBlock(channels, channels) for _ in range(max(0, depth - 1))]
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Linear(channels, message_bits)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.features(image * 2.0 - 1.0)
        return self.classifier(features.mean(dim=(2, 3)))
