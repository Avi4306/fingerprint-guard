from dataclasses import dataclass

import torch
import torch.nn as nn

from ml.decoder import Decoder
from ml.encoder import Encoder


@dataclass(frozen=True)
class ModelConfig:
    message_bits: int = 64
    channels: int = 32
    encoder_depth: int = 4
    decoder_depth: int = 6


class HiddenModel(nn.Module):
    """HiDDeN-style encoder and decoder pair."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.message_bits, config.channels, config.encoder_depth)
        self.decoder = Decoder(config.message_bits, config.channels, config.decoder_depth)

    def encode(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return self.encoder(image, message)

    def decode(self, image: torch.Tensor) -> torch.Tensor:
        return self.decoder(image)

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return self.encode(image, message)


class Discriminator(nn.Module):
    """Optional adversarial critic. Returns one realism score per image."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels * 2, 1, kernel_size=3, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image * 2.0 - 1.0).mean(dim=(1, 2, 3))
