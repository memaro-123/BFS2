"""Evaluate a trained Stage 1 MERT checkpoint on the test split.

Usage:
    python -m training.eval --checkpoint training/checkpoints/best.pt --device cuda
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from . import config as train_config
from .data import make_dataloaders
from .loss import MultiTaskLoss
from .model import DualStreamMERT
from .train import validate


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate MERT checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--renders-dir", type=Path, default=train_config.RENDERS_DIR)
    parser.add_argument("--backing-dir", type=Path, default=train_config.BACKING_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=train_config.DataConfig.batch_size)
    parser.add_argument("--num-workers", type=int, default=train_config.DataConfig.num_workers)
    parser.add_argument("--seed", type=int, default=train_config.DataConfig.seed)
    args = parser.parse_args()

    device = torch.device(args.device)

    _, _, test_loader = make_dataloaders(
        renders_dir=args.renders_dir,
        backing_dir=args.backing_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = DualStreamMERT().to(device)
    criterion = MultiTaskLoss().to(device)

    state = torch.load(str(args.checkpoint), map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    print(f"[eval] loaded checkpoint from {args.checkpoint} (epoch {state.get('epoch', '?')})")

    metrics = validate(model, test_loader, criterion, device, writer=None, global_step=0, prefix="test")

    print(f"[eval] test_loss={metrics['loss']:.4f}")
    print(f"[eval] top3_recall={metrics['top3_recall']:.3f} (target >= {train_config.TOP3_RECALL_TARGET})")
    print(f"[eval] slot_mae={metrics['slot_mae']:.4f} (target <= {train_config.KNOB_MAE_TARGET})")

    passed = (
        metrics["top3_recall"] >= train_config.TOP3_RECALL_TARGET
        and metrics["slot_mae"] <= train_config.KNOB_MAE_TARGET
    )
    print(f"[eval] acceptance gate: {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
