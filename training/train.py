"""Stage 1 MERT training loop.

Usage:
    python -m training.train \
        --renders-dir renders_v52 \
        --backing-dir dataset_ready/backing_tracks \
        --epochs 20 \
        --batch-size 1 \
        --accum-steps 8 \
        --device cuda \
        --checkpoint-dir training/checkpoints

Resumes from ``--resume`` checkpoint if provided. Saves best (by val loss)
and latest checkpoints, plus a TensorBoard log under ``training/logs/``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from . import config as train_config
from .data import make_dataloaders
from .loss import MultiTaskLoss
from .model import DualStreamMERT


def get_param_groups(model: DualStreamMERT, lr_heads: float, lr_backbone: float, weight_decay: float):
    """Split parameters into backbone (unfrozen) and heads for differential LR."""
    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone"):
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": lr_heads, "weight_decay": weight_decay})
    return groups


def cosine_with_warmup_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer, lrs: list) -> None:
    for group, lr in zip(optimizer.param_groups, lrs):
        group["lr"] = lr


def train_epoch(
    model: DualStreamMERT,
    loader,
    criterion: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    accum_steps: int,
    epoch: int,
    writer,
    global_step: int,
) -> Dict[str, float]:
    model.train()
    running = {"loss": 0.0, "ce": 0.0, "reg": 0.0, "con": 0.0}
    n_batches = 0

    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for batch_idx, batch in enumerate(pbar):
        audio_a = batch["audio_a"].to(device)
        audio_b = batch["audio_b"].to(device)
        rig_labels = {k: v.to(device) for k, v in batch["rig_labels"].items()}
        slots = batch["slots"].to(device)
        active_mask = batch["active_mask"].to(device)

        with torch.cuda.amp.autocast(enabled=(train_config.MIXED_PRECISION == "fp16")):
            out = model(audio_a, audio_b, return_embeddings=True)
            loss_dict = criterion(
                out["logits"], out["slots"], rig_labels, slots, active_mask,
                out.get("emb_a"), out.get("emb_b"),
            )
            loss = loss_dict["loss"] / accum_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % accum_steps == 0:
            if train_config.GRAD_CLIP_NORM > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for k in running:
            running[k] += loss_dict.get(k, loss_dict["loss"]).item() if k != "loss" else loss_dict["loss"].item()
        n_batches += 1
        global_step += 1

        pbar.set_postfix({k: f"{running[k] / max(n_batches, 1):.4f}" for k in running})

        if writer and global_step % 50 == 0:
            for k, v in running.items():
                writer.add_scalar(f"train/{k}", v / max(n_batches, 1), global_step)

    return {k: running[k] / max(n_batches, 1) for k in running}, global_step


@torch.no_grad()
def validate(
    model: DualStreamMERT,
    loader,
    criterion: MultiTaskLoss,
    device: torch.device,
    writer,
    global_step: int,
    prefix: str = "val",
) -> Dict[str, float]:
    model.eval()
    running = {"loss": 0.0, "ce": 0.0, "reg": 0.0, "con": 0.0}
    top3_correct = 0
    total = 0
    slot_mae_sum = 0.0
    slot_count = 0

    for batch in tqdm(loader, desc=f"validate {prefix}", leave=False):
        audio_a = batch["audio_a"].to(device)
        audio_b = batch["audio_b"].to(device)
        rig_labels = {k: v.to(device) for k, v in batch["rig_labels"].items()}
        slots = batch["slots"].to(device)
        active_mask = batch["active_mask"].to(device)

        with torch.cuda.amp.autocast(enabled=(train_config.MIXED_PRECISION == "fp16")):
            out = model(audio_a, audio_b, return_embeddings=True)
            loss_dict = criterion(
                out["logits"], out["slots"], rig_labels, slots, active_mask,
                out.get("emb_a"), out.get("emb_b"),
            )

        # Top-3 recall on amp head (primary rig head)
        amp_logits = out["logits"]["amp"]
        amp_targets = rig_labels["amp"]
        top3 = amp_logits.topk(3, dim=1).indices
        top3_correct += (top3 == amp_targets.unsqueeze(1)).any(dim=1).sum().item()
        total += amp_targets.size(0)

        # Slot MAE on active slots
        pred = out["slots"]
        mae = torch.abs(pred - slots) * active_mask
        slot_mae_sum += mae.sum().item()
        slot_count += active_mask.sum().item()

        for k in running:
            running[k] += loss_dict.get(k, loss_dict["loss"]).item() if k != "loss" else loss_dict["loss"].item()

    n_batches = max(len(loader), 1)
    metrics = {
        "loss": running["loss"] / n_batches,
        "ce": running["ce"] / n_batches,
        "reg": running["reg"] / n_batches,
        "con": running["con"] / n_batches,
        "top3_recall": top3_correct / max(total, 1),
        "slot_mae": slot_mae_sum / max(slot_count, 1.0),
    }

    if writer:
        for k, v in metrics.items():
            writer.add_scalar(f"{prefix}/{k}", v, global_step)

    return metrics


def save_checkpoint(
    model: DualStreamMERT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    global_step: int,
    metrics: Dict[str, float],
    path: Path,
    is_best: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "metrics": metrics,
    }
    torch.save(state, str(path))
    if is_best:
        best_path = path.parent / "best.pt"
        torch.save(state, str(best_path))


def load_checkpoint(
    path: Path,
    model: DualStreamMERT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
) -> Dict:
    state = torch.load(str(path), map_location=device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Dual-Stream MERT training")
    parser.add_argument("--renders-dir", type=Path, default=train_config.RENDERS_DIR)
    parser.add_argument("--backing-dir", type=Path, default=train_config.BACKING_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=train_config.CHECKPOINT_DIR)
    parser.add_argument("--log-dir", type=Path, default=train_config.LOG_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=train_config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=train_config.DataConfig.batch_size)
    parser.add_argument("--accum-steps", type=int, default=train_config.DataConfig.gradient_accumulation)
    parser.add_argument("--lr-heads", type=float, default=train_config.LEARNING_RATE_HEADS)
    parser.add_argument("--lr-backbone", type=float, default=train_config.LEARNING_RATE_BACKBONE)
    parser.add_argument("--weight-decay", type=float, default=train_config.WEIGHT_DECAY)
    parser.add_argument("--grad-clip", type=float, default=train_config.GRAD_CLIP_NORM)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=train_config.DataConfig.num_workers)
    parser.add_argument("--seed", type=int, default=train_config.DataConfig.seed)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # Data
    train_loader, val_loader, test_loader = make_dataloaders(
        renders_dir=args.renders_dir,
        backing_dir=args.backing_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # Model
    model = DualStreamMERT(
        gradient_checkpointing=train_config.GRADIENT_CHECKPOINTING,
    ).to(device)

    # Loss
    criterion = MultiTaskLoss(
        w_ce=train_config.W_CE,
        w_reg=train_config.W_REG,
        w_con=train_config.W_CON,
        label_smoothing=train_config.LABEL_SMOOTHING,
        temperature=train_config.INFO_NCE_TEMP,
    ).to(device)

    # Optimizer + scheduler
    param_groups = get_param_groups(model, args.lr_heads, args.lr_backbone, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    total_steps = args.epochs * max(len(train_loader), 1)
    warmup_steps = int(train_config.WARMUP_FRAC * total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(train_config.MIXED_PRECISION == "fp16"))

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0

    if args.resume and args.resume.exists():
        state = load_checkpoint(args.resume, model, optimizer, scaler, device)
        start_epoch = state.get("epoch", 0) + 1
        global_step = state.get("global_step", 0)
        best_val_loss = state.get("metrics", {}).get("loss", float("inf"))
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}")

    # TensorBoard
    args.log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(args.log_dir))

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] device={device} epochs={args.epochs} batch={args.batch_size} accum={args.accum_steps}")
    print(f"[train] total_steps={total_steps} warmup_steps={warmup_steps}")

    for epoch in range(start_epoch, args.epochs):
        # LR schedule
        lrs = []
        for i, group in enumerate(optimizer.param_groups):
            base_lr = args.lr_backbone if i == 0 and len(optimizer.param_groups) > 1 else args.lr_heads
            lr = cosine_with_warmup_lr(global_step, warmup_steps, total_steps, base_lr)
            lrs.append(lr)
        set_lr(optimizer, lrs)

        train_metrics, global_step = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            args.accum_steps, epoch, writer, global_step,
        )
        val_metrics = validate(model, val_loader, criterion, device, writer, global_step)

        print(
            f"epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"top3={val_metrics['top3_recall']:.3f} slot_mae={val_metrics['slot_mae']:.4f}"
        )

        writer.add_scalar("lr/heads", optimizer.param_groups[-1]["lr"], global_step)

        # Checkpointing
        is_best = val_metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
        else:
            patience_counter += 1

        save_checkpoint(
            model, optimizer, scaler, epoch, global_step, val_metrics,
            args.checkpoint_dir / "latest.pt", is_best=is_best,
        )

        # Early stopping
        if patience_counter >= train_config.EARLY_STOPPING_PATIENCE:
            print(f"[train] early stopping at epoch {epoch} (patience {train_config.EARLY_STOPPING_PATIENCE})")
            break

    # Final test evaluation
    test_metrics = validate(model, test_loader, criterion, device, writer, global_step, prefix="test")
    print(f"[train] test | loss={test_metrics['loss']:.4f} top3={test_metrics['top3_recall']:.3f} slot_mae={test_metrics['slot_mae']:.4f}")

    # Acceptance gate
    passed = (
        test_metrics["top3_recall"] >= train_config.TOP3_RECALL_TARGET
        and test_metrics["slot_mae"] <= train_config.KNOB_MAE_TARGET
    )
    print(f"[train] acceptance gate: {'PASSED' if passed else 'FAILED'} "
          f"(top3>={train_config.TOP3_RECALL_TARGET}, slot_mae<={train_config.KNOB_MAE_TARGET})")

    writer.close()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
