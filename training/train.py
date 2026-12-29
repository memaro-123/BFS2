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
import json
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
        return base_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return 0.0
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer, lrs: list) -> None:
    for group, lr in zip(optimizer.param_groups, lrs):
        group["lr"] = lr


def compute_step_lrs(
    optimizer: torch.optim.Optimizer,
    step: int,
    warmup_steps: int,
    total_steps: int,
    lr_heads: float,
    lr_backbone: float,
) -> list:
    lrs = []
    has_backbone = len(optimizer.param_groups) > 1
    for i, _group in enumerate(optimizer.param_groups):
        base_lr = lr_backbone if (has_backbone and i == 0) else lr_heads
        lrs.append(cosine_with_warmup_lr(step, warmup_steps, total_steps, base_lr))
    return lrs


def write_progress(path: Path, **fields) -> None:
    """Atomically write training/checkpoints/progress.json for watchdogs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"phase": "none", "updated": time.time()}
    payload.update(fields)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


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
    progress_path: Path | None = None,
    total_steps: int = 0,
    warmup_steps: int = 0,
    lr_heads: float = train_config.LEARNING_RATE_HEADS,
    lr_backbone: float = train_config.LEARNING_RATE_BACKBONE,
    epochs_total: int = 0,
    best_val_loss: float = float("inf"),
    grad_clip: float = train_config.GRAD_CLIP_NORM,
) -> Dict[str, float]:
    model.train()
    running = {"loss": 0.0, "ce": 0.0, "reg": 0.0, "con": 0.0}
    n_batches = 0
    train_start = time.time()
    last_progress_write = 0.0

    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    n_loader = len(loader)
    for batch_idx, batch in enumerate(pbar):
        # Update LR every step so warmup and cosine decay apply continuously
        # (and epoch 0 does not run at LR = 0.0).
        if total_steps > 0:
            lrs = compute_step_lrs(
                optimizer, global_step, warmup_steps, total_steps, lr_heads, lr_backbone
            )
            set_lr(optimizer, lrs)

        audio_a = batch["audio_a"].to(device, non_blocking=True)
        audio_b = batch["audio_b"].to(device, non_blocking=True)
        rig_labels = {k: v.to(device, non_blocking=True) for k, v in batch["rig_labels"].items()}
        slots = batch["slots"].to(device, non_blocking=True)
        active_mask = batch["active_mask"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(train_config.MIXED_PRECISION == "fp16")):
            out = model(audio_a, audio_b, return_embeddings=True)
            loss_dict = criterion(
                out["logits"], out["slots"], rig_labels, slots, active_mask,
                out.get("emb_a"), out.get("emb_b"),
            )
            loss = loss_dict["loss"] / accum_steps

        scaler.scale(loss).backward()

        is_last_batch = (batch_idx + 1) == n_loader
        if (batch_idx + 1) % accum_steps == 0 or is_last_batch:
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for k in running:
            loss_key = "loss" if k == "loss" else f"loss_{k}"
            running[k] = running[k] + loss_dict[loss_key].detach()
        n_batches += 1
        global_step += 1

        now = time.time()
        should_sync = (batch_idx + 1) % 10 == 0 or (writer and global_step % 50 == 0)
        if should_sync:
            scalars = {k: (v.item() if torch.is_tensor(v) else v) / max(n_batches, 1) for k, v in running.items()}
            pbar.set_postfix({k: f"{scalars[k]:.4f}" for k in running})
            if progress_path is not None and (
                (batch_idx + 1) % 10 == 0 or now - last_progress_write >= 3600
            ):
                write_progress(
                    progress_path,
                    phase="epoch",
                    epoch=epoch,
                    epochs_total=epochs_total,
                    global_step=global_step,
                    total_steps=total_steps,
                    train_loss=scalars["loss"],
                    lr_heads=optimizer.param_groups[-1]["lr"],
                    lr_backbone=optimizer.param_groups[0]["lr"] if len(optimizer.param_groups) > 1 else optimizer.param_groups[-1]["lr"],
                    elapsed_s=now - train_start,
                    best_val_loss=best_val_loss,
                )
                last_progress_write = now

            if writer and global_step % 50 == 0:
                for k, v in scalars.items():
                    writer.add_scalar(f"train/{k}", v, global_step)
                writer.add_scalar("lr/heads", optimizer.param_groups[-1]["lr"], global_step)
                if len(optimizer.param_groups) > 1:
                    writer.add_scalar("lr/backbone", optimizer.param_groups[0]["lr"], global_step)

    return {k: (v.item() if torch.is_tensor(v) else v) / max(n_batches, 1) for k, v in running.items()}, global_step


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
    per_slot_mae_sum = torch.zeros(train_config.NUM_SLOTS, dtype=torch.float64)
    per_slot_count = torch.zeros(train_config.NUM_SLOTS, dtype=torch.float64)
    head_correct: Dict[str, int] = {}
    head_total: Dict[str, int] = {}
    full_rig_correct = 0
    full_rig_total = 0

    for batch in tqdm(loader, desc=f"validate {prefix}", leave=False):
        audio_a = batch["audio_a"].to(device, non_blocking=True)
        audio_b = batch["audio_b"].to(device, non_blocking=True)
        rig_labels = {k: v.to(device, non_blocking=True) for k, v in batch["rig_labels"].items()}
        slots = batch["slots"].to(device, non_blocking=True)
        active_mask = batch["active_mask"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(train_config.MIXED_PRECISION == "fp16")):
            out = model(audio_a, audio_b, return_embeddings=True)
            loss_dict = criterion(
                out["logits"], out["slots"], rig_labels, slots, active_mask,
                out.get("emb_a"), out.get("emb_b"),
            )

        # Top-3 recall on amp head (excluding IGNORE_INDEX samples)
        amp_logits = out["logits"]["amp"]
        amp_targets = rig_labels["amp"]
        amp_valid = amp_targets != train_config.IGNORE_INDEX
        if amp_valid.any():
            top3 = amp_logits[amp_valid].topk(min(3, amp_logits.size(1)), dim=1).indices
            top3_correct += (top3 == amp_targets[amp_valid].unsqueeze(1)).any(dim=1).sum().item()
            total += int(amp_valid.sum().item())

        bsz = audio_a.size(0)
        all_valid = torch.ones(bsz, dtype=torch.bool, device=device)
        all_corr = torch.ones(bsz, dtype=torch.bool, device=device)
        for key, h_logits in out["logits"].items():
            h_targets = rig_labels[key]
            h_valid = h_targets != train_config.IGNORE_INDEX
            all_valid &= h_valid
            if h_valid.any():
                preds = h_logits[h_valid].argmax(dim=1)
                head_correct[key] = head_correct.get(key, 0) + int((preds == h_targets[h_valid]).sum().item())
                head_total[key] = head_total.get(key, 0) + int(h_valid.sum().item())
                all_corr[h_valid] &= (preds == h_targets[h_valid])
        full_rig_correct += int((all_valid & all_corr).sum().item())
        full_rig_total += int(all_valid.sum().item())

        # Slot MAE on active slots (overall + per-slot)
        pred = out["slots"]
        mae = torch.abs(pred - slots) * active_mask
        slot_mae_sum += mae.sum().item()
        slot_count += active_mask.sum().item()
        per_slot_mae_sum += mae.detach().double().sum(dim=0).cpu()
        per_slot_count += active_mask.detach().double().sum(dim=0).cpu()

        for k in running:
            loss_key = "loss" if k == "loss" else f"loss_{k}"
            running[k] += loss_dict[loss_key].item()

    n_batches = max(len(loader), 1)
    per_slot_mae = [
        (per_slot_mae_sum[i] / per_slot_count[i]).item() if per_slot_count[i] > 0 else None
        for i in range(train_config.NUM_SLOTS)
    ]
    metrics = {
        "loss": running["loss"] / n_batches,
        "ce": running["ce"] / n_batches,
        "reg": running["reg"] / n_batches,
        "con": running["con"] / n_batches,
        "top3_recall": top3_correct / max(total, 1),
        "slot_mae": slot_mae_sum / max(slot_count, 1.0),
        "per_slot_mae": per_slot_mae,
    }
    if full_rig_total > 0:
        metrics["full_rig_top1"] = full_rig_correct / full_rig_total
    for key in sorted(head_total):
        metrics[f"{key}_top1"] = head_correct[key] / max(head_total[key], 1)

    if writer:
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                writer.add_scalar(f"{prefix}/{k}", v, global_step)

    return metrics


def _atomic_torch_save(state: Dict, path: Path) -> None:
    """Write a PyTorch checkpoint atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(state, str(tmp))
    os.replace(tmp, path)


def save_checkpoint(
    model: DualStreamMERT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    global_step: int,
    metrics: Dict[str, float],
    path: Path,
    is_best: bool = False,
    best_val_loss: float = float("inf"),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "last_completed_epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "metrics": metrics,
    }
    _atomic_torch_save(state, path)
    if is_best:
        best_path = path.parent / "best.pt"
        _atomic_torch_save(state, best_path)


def load_checkpoint(
    path: Path,
    model: DualStreamMERT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
) -> Dict:
    state = torch.load(str(path), map_location=device, weights_only=False)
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
    parser.add_argument("--init-weights", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=train_config.DataConfig.num_workers)
    parser.add_argument("--seed", type=int, default=train_config.DataConfig.seed)
    parser.add_argument("--roformer-dir", type=Path, default=None, help="Optional BS-RoFormer-SW pairs dir")
    parser.add_argument("--roformer-prob", type=float, default=0.5, help="Train prob of using RoFormer pairs")
    parser.add_argument("--roformer-val-prob", type=float, default=1.0, help="Val/test prob of using RoFormer pairs")
    parser.add_argument("--w-reg", type=float, default=train_config.W_REG, help="Knob regression loss weight (0 freezes knob head)")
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
        roformer_dir=args.roformer_dir,
        roformer_prob=args.roformer_prob,
        roformer_val_prob=args.roformer_val_prob,
    )
    total_steps = args.epochs * max(len(train_loader), 1)
    progress_path = args.checkpoint_dir / "progress.json"
    write_progress(
        progress_path,
        phase="data_loaded",
        epoch=0,
        epochs_total=args.epochs,
        global_step=0,
        total_steps=total_steps,
        elapsed_s=0.0,
    )

    # Model
    model = DualStreamMERT(
        gradient_checkpointing=train_config.GRADIENT_CHECKPOINTING,
    ).to(device)

    if args.w_reg == 0:
        for p in model.slot_head.parameters():
            p.requires_grad = False

    # Loss
    criterion = MultiTaskLoss(
        w_ce=train_config.W_CE,
        w_reg=args.w_reg,
        w_con=train_config.W_CON,
        label_smoothing=train_config.LABEL_SMOOTHING,
        temperature=train_config.INFO_NCE_TEMP,
        huber_delta=train_config.HUBER_DELTA,
        ignore_index=train_config.IGNORE_INDEX,
    ).to(device)

    # Optimizer + scheduler
    param_groups = get_param_groups(model, args.lr_heads, args.lr_backbone, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    warmup_steps = int(train_config.WARMUP_FRAC * total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(train_config.MIXED_PRECISION == "fp16"))

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    last_completed_epoch = -1
    train_metrics: Dict[str, float] = {}
    last_val_loss: Optional[float] = None

    if args.resume and args.resume.exists():
        state = load_checkpoint(args.resume, model, optimizer, scaler, device)
        last_completed_epoch = int(state.get("last_completed_epoch", state.get("epoch", 0)))
        start_epoch = last_completed_epoch + 1
        steps_per_epoch = max(len(train_loader), 1)
        expected_step = start_epoch * steps_per_epoch
        ckpt_step = int(state.get("global_step", expected_step))
        if ckpt_step != expected_step:
            print(
                f"[train] WARNING: checkpoint global_step={ckpt_step} != "
                f"expected epoch*steps_per_epoch={expected_step}; aligning global_step",
                flush=True,
            )
        global_step = expected_step
        best_val_loss = min(
            float(state.get("best_val_loss", float("inf"))),
            float(state.get("metrics", {}).get("loss", float("inf"))),
        )
        # Preserve best.pt's val loss so resuming from a worse latest.pt never overwrites it
        best_ckpt_path = args.resume.parent / "best.pt"
        if best_ckpt_path.exists() and best_ckpt_path.resolve() != args.resume.resolve():
            try:
                best_state = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
                best_val_loss = min(
                    best_val_loss,
                    float(best_state.get("metrics", {}).get("loss", float("inf"))),
                )
            except Exception:
                pass
        print(
            f"[train] resumed from {args.resume} at epoch {start_epoch} "
            f"(global_step={global_step}, best_val_loss={best_val_loss:.4f})"
        )

    if args.init_weights:
        if args.resume:
            raise ValueError("--init-weights and --resume cannot be used together")
        init_path = Path(args.init_weights)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-weights checkpoint not found: {init_path}")
        state = torch.load(str(init_path), map_location=device, weights_only=False)
        sd = state.get("model_state_dict", state.get("model", state))
        model.load_state_dict(sd)
        print(f"[train] initialized weights from {init_path} (start_epoch=0, best_val_loss=inf)")

    # TensorBoard
    args.log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(args.log_dir))

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] device={device} epochs={args.epochs} batch={args.batch_size} accum={args.accum_steps}")
    print(f"[train] total_steps={total_steps} warmup_steps={warmup_steps}")
    write_progress(
        progress_path,
        phase="data_loaded",
        epoch=start_epoch,
        epochs_total=args.epochs,
        global_step=global_step,
        total_steps=total_steps,
        best_val_loss=best_val_loss,
        elapsed_s=0.0,
    )

    train_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        # Preview and log LR at epoch start (actual LR is updated every step in train_epoch)
        start_lrs = compute_step_lrs(
            optimizer, global_step, warmup_steps, total_steps, args.lr_heads, args.lr_backbone
        )
        set_lr(optimizer, start_lrs)
        lr_backbone_str = f"{start_lrs[0]:.2e}" if len(start_lrs) > 1 else f"{start_lrs[-1]:.2e}"
        print(f"[train] epoch {epoch:03d} start | global_step={global_step} lr_heads={start_lrs[-1]:.2e} lr_backbone={lr_backbone_str}")

        train_metrics, global_step = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            args.accum_steps, epoch, writer, global_step,
            progress_path=progress_path,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            lr_heads=args.lr_heads,
            lr_backbone=args.lr_backbone,
            epochs_total=args.epochs,
            best_val_loss=best_val_loss,
            grad_clip=args.grad_clip,
        )
        val_metrics = validate(model, val_loader, criterion, device, writer, global_step)
        last_val_loss = val_metrics["loss"]
        last_completed_epoch = epoch

        print(
            f"epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} (ce={train_metrics['ce']:.4f} reg={train_metrics['reg']:.4f} con={train_metrics['con']:.4f}) | "
            f"val_loss={val_metrics['loss']:.4f} (ce={val_metrics['ce']:.4f} reg={val_metrics['reg']:.4f} con={val_metrics['con']:.4f}) | "
            f"top3={val_metrics['top3_recall']:.3f} slot_mae={val_metrics['slot_mae']:.4f}"
        )

        writer.add_scalar("lr/heads", optimizer.param_groups[-1]["lr"], global_step)
        if len(optimizer.param_groups) > 1:
            writer.add_scalar("lr/backbone", optimizer.param_groups[0]["lr"], global_step)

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
            best_val_loss=best_val_loss,
        )
        write_progress(
            progress_path,
            phase="epoch",
            epoch=epoch,
            epochs_total=args.epochs,
            global_step=global_step,
            total_steps=total_steps,
            train_loss=train_metrics["loss"],
            val_loss=val_metrics["loss"],
            top3_recall=val_metrics["top3_recall"],
            slot_mae=val_metrics["slot_mae"],
            best_val_loss=best_val_loss,
            elapsed_s=time.time() - train_start,
        )

        # Early stopping
        if patience_counter >= train_config.EARLY_STOPPING_PATIENCE:
            print(f"[train] early stopping at epoch {epoch} (patience {train_config.EARLY_STOPPING_PATIENCE})")
            break

    # Final test evaluation on best.pt (fallback to current weights if missing)
    try:
        best_path = args.checkpoint_dir / "best.pt"
        eval_checkpoint = "current"
        if best_path.exists():
            best_state = torch.load(str(best_path), map_location=device, weights_only=False)
            model.load_state_dict(best_state["model"])
            eval_checkpoint = f"best.pt (epoch {best_state.get('last_completed_epoch', best_state.get('epoch', '?'))})"
        test_metrics = validate(model, test_loader, criterion, device, writer, global_step, prefix="test")
        print(
            f"[train] test [{eval_checkpoint}] | loss={test_metrics['loss']:.4f} "
            f"(ce={test_metrics['ce']:.4f} reg={test_metrics['reg']:.4f} con={test_metrics['con']:.4f}) "
            f"top3={test_metrics['top3_recall']:.3f} slot_mae={test_metrics['slot_mae']:.4f}"
        )
        head_summary = " ".join(
            f"{k}={v:.3f}" for k, v in test_metrics.items() if k.endswith("_top1")
        )
        if head_summary:
            print(f"[train] test top1 | {head_summary}")
        slot_summary = " ".join(
            f"s{i}={v:.3f}" for i, v in enumerate(test_metrics.get("per_slot_mae", [])) if v is not None
        )
        if slot_summary:
            print(f"[train] test per_slot_mae | {slot_summary}")

        # Acceptance gate
        passed = (
            test_metrics["top3_recall"] >= train_config.TOP3_RECALL_TARGET
            and test_metrics["slot_mae"] <= train_config.KNOB_MAE_TARGET
        )
        print(f"[train] acceptance gate: {'PASSED' if passed else 'FAILED'} "
              f"(top3>={train_config.TOP3_RECALL_TARGET}, slot_mae<={train_config.KNOB_MAE_TARGET})")
        write_progress(
            progress_path,
            phase="finished",
            epoch=max(last_completed_epoch, 0),
            epochs_total=args.epochs,
            global_step=global_step,
            total_steps=total_steps,
            train_loss=train_metrics.get("loss"),
            val_loss=last_val_loss,
            test_loss=test_metrics["loss"],
            top3_recall=test_metrics["top3_recall"],
            slot_mae=test_metrics["slot_mae"],
            best_val_loss=best_val_loss,
            eval_checkpoint=eval_checkpoint,
            passed=passed,
            elapsed_s=time.time() - train_start,
        )
        return 0 if passed else 1
    except Exception as exc:
        write_progress(
            progress_path,
            phase="failed",
            error=f"{type(exc).__name__}: {exc}",
            elapsed_s=time.time() - train_start,
        )
        raise
    finally:
        writer.close()


if __name__ == "__main__":
    sys.exit(main())
