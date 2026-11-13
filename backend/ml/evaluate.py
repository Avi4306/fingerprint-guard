"""
Per-distortion evaluation: bit error rate and PSNR.
Used by the training loop for validation, and by the CLI for reports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.checkpoints import load_checkpoint
from ml.dataset import ImageFolderDataset, collect_image_paths, split_train_val
from ml.device import get_device
from ml.hidden import HiddenModel, ModelConfig
from ml.layers import ste_quantize
from ml.losses import bit_error_rate
from ml.noise_layers import DISTORTIONS, apply_distortion


def psnr_tensor(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a - b) ** 2).mean().item())
    return 99.0 if mse <= 1e-12 else 10.0 * float(np.log10(1.0 / mse))


@torch.no_grad()
def evaluate_model(
    model: HiddenModel,
    loader: DataLoader,
    device: torch.device,
    distortion: str,
    strength: float,
    max_batches: int,
    message_bits: int,
    seed: int = 0,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed)

    bers: list[float] = []
    psnrs: list[float] = []
    try:
        for index, cover in enumerate(loader):
            if index >= max_batches:
                break
            cover = cover.to(device)
            bits = torch.randint(0, 2, (cover.size(0), message_bits), device=device).float()
            encoded = model.encode(cover, bits)
            attacked = apply_distortion(distortion, ste_quantize(encoded), strength)
            logits = model.decode(attacked)
            bers.append(bit_error_rate(logits, bits))
            psnrs.append(psnr_tensor(encoded, cover))
    finally:
        torch.random.set_rng_state(rng_state)
        model.train(was_training)

    if not bers:
        raise ValueError("Evaluation loader produced no batches")
    return {"ber": float(np.mean(bers)), "psnr_db": float(np.mean(psnrs))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure BER and PSNR per distortion.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Folder of images. The last 10%% are used.")
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    device = get_device(args.device)
    payload = load_checkpoint(Path(args.checkpoint), device)
    config = ModelConfig(**payload["model_config"])
    model = HiddenModel(config).to(device)
    model.load_state_dict(payload["model_state"])

    _, val_paths = split_train_val(collect_image_paths(Path(args.data)))
    loader = DataLoader(
        ImageFolderDataset(val_paths, args.crop, train=False), batch_size=args.batch_size
    )

    report: dict[str, dict[str, dict[str, float]]] = {}
    print(f"{'distortion':<12} {'strength':>8} {'BER':>8} {'PSNR (dB)':>10}")
    for name in DISTORTIONS:
        report[name] = {}
        for strength in (0.0, 0.5, 1.0):
            result = evaluate_model(
                model, loader, device, name, strength, args.batches, config.message_bits
            )
            report[name][str(strength)] = result
            print(f"{name:<12} {strength:>8.1f} {result['ber']:>8.4f} {result['psnr_db']:>10.2f}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
