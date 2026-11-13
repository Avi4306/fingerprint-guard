from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml.noise_layers import gaussian_blur


@dataclass(frozen=True)
class LossWeights:
    message: float = 1.0
    image: float = 10.0  # MSE values are small, so this weight is large
    perceptual: float = 1.0
    adversarial: float = 0.0  # off by default


def message_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target)


def image_loss(encoded: torch.Tensor, cover: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(encoded, cover)


def ssim_index(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM over the image, using Gaussian-weighted local statistics. Inputs in [0, 1]."""
    c1, c2 = 0.01**2, 0.03**2
    mu_x = gaussian_blur(x, sigma)
    mu_y = gaussian_blur(y, sigma)
    var_x = gaussian_blur(x * x, sigma) - mu_x**2
    var_y = gaussian_blur(y * y, sigma) - mu_y**2
    cov = gaussian_blur(x * y, sigma) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return (numerator / denominator).mean()


def perceptual_loss(encoded: torch.Tensor, cover: torch.Tensor) -> torch.Tensor:
    """Structural dissimilarity. Lightweight stand-in for LPIPS, which needs external weights."""
    return 1.0 - ssim_index(encoded, cover)


def discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()


def adversarial_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    return -fake_scores.mean()


def bit_error_rate(logits: torch.Tensor, target: torch.Tensor) -> float:
    predicted = (logits > 0).float()
    return float((predicted != target).float().mean().item())
