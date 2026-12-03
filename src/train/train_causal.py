"""Entraînement from scratch des runs causaux R1..R6 (ConvNeXt-Micro) sur ImageNet-100-RB.
Recette strictement identique entre runs : AdamW, cosine LR + warmup, 60 époques à 128 px,
augmentations légères (RandomResizedCrop + HorizontalFlip), AMP (bf16/fp16) et graine fixe.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.train.convnext_micro import RUN_CONFIGS, build_convnext_micro, theoretical_rf

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(data_dir: Path, img_size: int, batch_size: int, num_workers: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    return train_loader, val_loader, train_ds.classes


def lr_for_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_val(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        loss_sum += loss.item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return loss_sum / max(1, total), correct / max(1, total)


def train_one_run(
    run_id: str,
    data_dir: Path,
    ckpt_dir: Path,
    log_dir: Path,
    epochs: int = 60,
    img_size: int = 128,
    batch_size: int = 256,
    grad_accum: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    warmup_epochs: int = 5,
    seed: int = 42,
    num_workers: int = 6,
) -> Path:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    train_loader, val_loader, classes = build_loaders(data_dir, img_size, batch_size, num_workers)
    model = build_convnext_micro(run_id, num_classes=len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    rf = theoretical_rf(RUN_CONFIGS[run_id])
    print(f"[{run_id}] {RUN_CONFIGS[run_id].description} | params={n_params:.2f}M | RF_theo={rf}px | classes={len(classes)} | seed={seed}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    steps_per_epoch = len(train_loader) // grad_accum
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_id}_seed{seed}.pt"
    log_path = log_dir / f"{run_id}_seed{seed}_log.csv"

    best_acc = 0.0
    global_step = 0

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "lr", "epoch_sec"])
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, n_seen = 0.0, 0

            for step_idx, (images, targets) in enumerate(train_loader, start=1):
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    loss = criterion(model(images), targets) / grad_accum

                scaler.scale(loss).backward()
                loss_sum += loss.item() * grad_accum * targets.size(0)
                n_seen += targets.size(0)

                if step_idx % grad_accum == 0:
                    cur_lr = lr_for_step(global_step, total_steps, warmup_steps, lr)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

            val_loss, val_acc = evaluate_val(model, val_loader, device, amp_dtype)
            dt = time.perf_counter() - t0
            train_loss = loss_sum / max(1, n_seen)
            cur_lr = optimizer.param_groups[0]["lr"]
            writer.writerow({"epoch": epoch, "train_loss": f"{train_loss:.4f}", "val_loss": f"{val_loss:.4f}", "val_acc": f"{val_acc:.4f}", "lr": f"{cur_lr:.6f}", "epoch_sec": f"{dt:.1f}"})
            f.flush()
            print(f"  Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}% | {dt:.1f}s")

            if val_acc >= best_acc:
                best_acc = val_acc
                torch.save({
                    "run_id": run_id,
                    "seed": seed,
                    "img_size": img_size,
                    "classes": classes,
                    "val_acc": best_acc,
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                }, ckpt_path)

    print(f"[{run_id}] Terminé | best val_acc={best_acc*100:.2f}% -> {ckpt_path}")
    return ckpt_path


def benchmark_runs(runs: list[str], img_size: int = 128, batch_size: int = 128, n_steps: int = 15, n_train_images: int = 130_000, epochs: int = 60) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"\n=== Benchmark synthétique ({device}, {img_size}x{img_size}, batch={batch_size}, {n_train_images} imgs × {epochs} ep) ===")
    for run_id in runs:
        model = build_convnext_micro(run_id, num_classes=100).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(batch_size, 3, img_size, img_size, device=device)
        y = torch.randint(0, 100, (batch_size,), device=device)
        criterion = nn.CrossEntropyLoss()

        # Warmup
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_steps
        img_per_s = batch_size / dt
        est_hours = (n_train_images * epochs) / img_per_s / 3600.0
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  {run_id} ({RUN_CONFIGS[run_id].description:<27}) | {n_params:5.2f}M | RF={theoretical_rf(RUN_CONFIGS[run_id]):4d}px | {img_per_s:7.0f} img/s | ~{est_hours:4.2f} h")
        del model, opt, x, y
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=list(RUN_CONFIGS), help="Run unique à lancer (R1..R6)")
    parser.add_argument("--all", action="store_true", help="Lancer tous les runs R1..R6")
    parser.add_argument("--data-dir", type=Path, default=Path("data/imagenet100_rb"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/causal"))
    parser.add_argument("--log-dir", type=Path, default=Path("results/causal"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--benchmark", action="store_true", help="Estimer la vitesse sur le GPU courant")
    args = parser.parse_args()

    runs = list(RUN_CONFIGS) if args.all else ([args.run] if args.run else [])
    if not runs:
        parser.error("Spécifiez --run R1..R6 ou --all.")

    if args.benchmark:
        benchmark_runs(runs, img_size=args.img_size, batch_size=args.batch_size, epochs=args.epochs)
        return

    for r in runs:
        train_one_run(
            run_id=r,
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            log_dir=args.log_dir,
            epochs=args.epochs,
            img_size=args.img_size,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            seed=args.seed,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
