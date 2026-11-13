from __future__ import annotations

import argparse
import random
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ml.checkpoints import load_checkpoint, save_checkpoint
from ml.dataset import ImageFolderDataset, SyntheticTextureDataset, collect_image_paths, split_train_val
from ml.device import get_device
from ml.evaluate import evaluate_model
from ml.hidden import Discriminator, HiddenModel, ModelConfig
from ml.layers import ste_quantize
from ml.losses import (
    LossWeights,
    adversarial_loss,
    bit_error_rate,
    discriminator_loss,
    image_loss,
    message_loss,
    perceptual_loss,
)
from ml.noise_layers import apply_distortion

DEFAULT_TRAIN_DISTORTIONS = (
    "jpeg", "webp", "blur", "noise", "resize", "crop",
    "rotate", "perspective", "color", "sharpen", "screenshot",
)
DEFAULT_VAL_DISTORTIONS = ("identity", "jpeg", "blur", "noise", "resize", "crop", "screenshot")


@dataclass
class TrainConfig:
    data_dir: str | None = None
    synthetic_images: int = 0
    output_dir: str = "./data/models"
    checkpoint_name: str = "hidden_active.pt"
    total_steps: int = 10_000
    batch_size: int = 8
    crop_size: int = 128
    learning_rate: float = 2e-4
    model: ModelConfig = field(default_factory=ModelConfig)
    distortions: tuple[str, ...] = DEFAULT_TRAIN_DISTORTIONS
    max_strength: float = 1.0
    p_clean: float = 0.2
    weights: LossWeights = field(default_factory=LossWeights)
    log_every: int = 50
    val_every: int = 500
    save_every: int = 500
    val_batches: int = 4
    val_distortions: tuple[str, ...] = DEFAULT_VAL_DISTORTIONS
    val_strength: float = 0.5
    device: str = "auto"
    num_workers: int = 0
    seed: int = 42
    resume: bool = True
    tensorboard: bool = True


@dataclass
class TrainResult:
    start_step: int
    final_step: int
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    checkpoint_path: Path


def build_datasets(cfg: TrainConfig) -> tuple[Dataset, Dataset]:
    if cfg.data_dir:
        train_paths, val_paths = split_train_val(collect_image_paths(Path(cfg.data_dir)))
        return (
            ImageFolderDataset(train_paths, cfg.crop_size, train=True),
            ImageFolderDataset(val_paths, cfg.crop_size, train=False),
        )
    count = cfg.synthetic_images or 64
    return (
        SyntheticTextureDataset(count, cfg.crop_size, seed=cfg.seed),
        SyntheticTextureDataset(max(2, count // 4), cfg.crop_size, seed=cfg.seed + 1),
    )


def _infinite(loader: DataLoader) -> Iterator[torch.Tensor]:
    while True:
        for batch in loader:
            yield batch


def _sample_distortion(cfg: TrainConfig) -> tuple[str, float]:
    if random.random() < cfg.p_clean:
        return "identity", 0.0
    return random.choice(cfg.distortions), random.uniform(0.0, cfg.max_strength)


def _make_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(str(log_dir))


def _validate(model: HiddenModel, loader: DataLoader, device: torch.device, cfg: TrainConfig) -> dict[str, Any]:
    per_distortion: dict[str, dict[str, float]] = {}
    for name in cfg.val_distortions:
        per_distortion[name] = evaluate_model(
            model, loader, device, name, cfg.val_strength, cfg.val_batches,
            cfg.model.message_bits, seed=cfg.seed,
        )
    return {
        "val_ber": float(np.mean([v["ber"] for v in per_distortion.values()])),
        "val_psnr_db": float(np.mean([v["psnr_db"] for v in per_distortion.values()])),
        "val_strength": cfg.val_strength,
        "per_distortion": {k: v["ber"] for k, v in per_distortion.items()},
    }


def train(cfg: TrainConfig, progress: Callable[[dict[str, Any]], None] | None = None) -> TrainResult:
    if not cfg.distortions:
        raise ValueError("At least one training distortion is required")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = get_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / cfg.checkpoint_name

    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    model = HiddenModel(cfg.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    use_adversarial = cfg.weights.adversarial > 0
    disc = Discriminator().to(device) if use_adversarial else None
    disc_opt = torch.optim.Adam(disc.parameters(), lr=cfg.learning_rate) if disc is not None else None

    step = 0
    if cfg.resume and ckpt_path.exists():
        payload = load_checkpoint(ckpt_path, device)
        if payload["model_config"] != asdict(cfg.model):
            raise ValueError(
                "Checkpoint was trained with a different model configuration. "
                "Use the same --channels/--message-bits settings or a new output directory."
            )
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        if disc is not None and payload.get("discriminator_state") is not None:
            disc.load_state_dict(payload["discriminator_state"])
            disc_opt.load_state_dict(payload["discriminator_optimizer_state"])
        step = int(payload["step"])
    start_step = step

    writer = _make_writer(out_dir / "tensorboard") if cfg.tensorboard else None
    history: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    batches = _infinite(train_loader)
    model.train()

    def save() -> None:
        save_checkpoint(
            ckpt_path,
            model_config=asdict(cfg.model),
            model_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            step=step,
            metrics=metrics,
            discriminator_state=disc.state_dict() if disc is not None else None,
            discriminator_optimizer_state=disc_opt.state_dict() if disc_opt is not None else None,
            provenance="local",
            source="local training",
        )

    while step < cfg.total_steps:
        cover = next(batches).to(device)
        bits = torch.randint(0, 2, (cover.size(0), cfg.model.message_bits), device=device).float()
        name, strength = _sample_distortion(cfg)

        encoded = model.encode(cover, bits)
        attacked = apply_distortion(name, ste_quantize(encoded), strength)
        logits = model.decode(attacked)

        l_msg = message_loss(logits, bits)
        l_img = image_loss(encoded, cover)
        l_perc = perceptual_loss(encoded, cover)
        l_adv = torch.zeros((), device=device)
        if disc is not None and disc_opt is not None:
            d_loss = discriminator_loss(disc(cover), disc(encoded.detach()))
            disc_opt.zero_grad()
            d_loss.backward()
            disc_opt.step()
            l_adv = adversarial_loss(disc(encoded))

        w = cfg.weights
        total = w.message * l_msg + w.image * l_img + w.perceptual * l_perc + w.adversarial * l_adv
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        step += 1

        if step % cfg.log_every == 0 or step == cfg.total_steps:
            entry = {
                "step": step,
                "loss": float(total.item()),
                "msg_loss": float(l_msg.item()),
                "img_loss": float(l_img.item()),
                "perc_loss": float(l_perc.item()),
                "adv_loss": float(l_adv.item()),
                "ber": bit_error_rate(logits.detach(), bits),
                "distortion": name,
                "strength": strength,
            }
            history.append(entry)
            if writer is not None:
                for key in ("loss", "msg_loss", "img_loss", "perc_loss", "ber"):
                    writer.add_scalar(f"train/{key}", entry[key], step)
            if progress is not None:
                progress(entry)

        if step % cfg.val_every == 0 or step == cfg.total_steps:
            metrics = _validate(model, val_loader, device, cfg)
            model.train()
            if writer is not None:
                writer.add_scalar("val/ber", metrics["val_ber"], step)
                writer.add_scalar("val/psnr_db", metrics["val_psnr_db"], step)
            if progress is not None:
                progress({"step": step, "validation": metrics})

        if step % cfg.save_every == 0 or step == cfg.total_steps:
            save()

    if writer is not None:
        writer.close()
    return TrainResult(
        start_step=start_step,
        final_step=step,
        metrics=metrics,
        history=history,
        checkpoint_path=ckpt_path,
    )


def _print_progress(entry: dict[str, Any]) -> None:
    if "validation" in entry:
        v = entry["validation"]
        print(f"  [val @ {entry['step']}] BER={v['val_ber']:.4f} PSNR={v['val_psnr_db']:.2f} dB")
    else:
        print(
            f"step {entry['step']:>6}  loss={entry['loss']:.4f}  "
            f"msg={entry['msg_loss']:.4f}  img={entry['img_loss']:.6f}  "
            f"ber={entry['ber']:.3f}  [{entry['distortion']} @ {entry['strength']:.2f}]"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the HiDDeN-style watermark model.")
    parser.add_argument("--data", help="Folder of training images (recursive).")
    parser.add_argument("--synthetic", type=int, default=0, help="Use N generated textures instead of --data.")
    parser.add_argument("--out", default="./data/models")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--message-bits", type=int, default=64)
    parser.add_argument("--adversarial", type=float, default=0.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args(argv)

    if not args.data and not args.synthetic:
        parser.error("Provide --data or --synthetic")

    cfg = TrainConfig(
        data_dir=args.data,
        synthetic_images=args.synthetic,
        output_dir=args.out,
        total_steps=args.steps,
        batch_size=args.batch,
        crop_size=args.crop,
        learning_rate=args.lr,
        model=ModelConfig(message_bits=args.message_bits, channels=args.channels),
        weights=LossWeights(adversarial=args.adversarial),
        device=args.device,
        seed=args.seed,
        resume=not args.no_resume,
        tensorboard=not args.no_tensorboard,
    )
    result = train(cfg, progress=_print_progress)
    print(f"Saved {result.checkpoint_path} at step {result.final_step}")


if __name__ == "__main__":
    main()
