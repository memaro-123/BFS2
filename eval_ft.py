import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import training.config as train_config
from training.data import make_dataloaders
from training.model import DualStreamMERT

HEADS = ("amp", "drive", "mod", "delay", "reverb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="training/checkpoints_ft/best.pt")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    device = torch.device(args.device)
    _, _, test_loader = make_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=train_config.DataConfig.seed,
    )

    model = DualStreamMERT(gradient_checkpointing=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    model.load_state_dict(sd)
    model.eval()

    ignore = train_config.IGNORE_INDEX
    top1 = {h: 0 for h in HEADS}
    top3 = {h: 0 for h in HEADS}
    tot = {h: 0 for h in HEADS}
    all_correct = 0
    all_total = 0
    slot_abs = 0.0
    slot_n = 0.0

    with torch.no_grad():
        for batch in test_loader:
            audio_a = batch["audio_a"].to(device, non_blocking=True)
            audio_b = batch["audio_b"].to(device, non_blocking=True)
            labels = {k: v.to(device, non_blocking=True) for k, v in batch["rig_labels"].items()}
            slots = batch["slots"].to(device, non_blocking=True)
            active = batch["active_mask"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(train_config.MIXED_PRECISION == "fp16")):
                out = model(audio_a, audio_b)

            logits = out["logits"]
            B = audio_a.size(0)
            valid_mask = torch.ones(B, dtype=torch.bool, device=device)
            correct_mask = torch.ones(B, dtype=torch.bool, device=device)
            for h in HEADS:
                lg = logits[h]
                tg = labels[h]
                valid = tg != ignore
                valid_mask = valid_mask & valid
                if valid.any():
                    p = lg[valid].argmax(dim=1)
                    top3i = lg[valid].topk(min(3, lg.size(1)), dim=1).indices
                    top1[h] += int((p == tg[valid]).sum().item())
                    top3[h] += int((top3i == tg[valid].unsqueeze(1)).any(dim=1).sum().item())
                    tot[h] += int(valid.sum().item())
                    corr_h = (p == tg[valid])
                    correct_mask[valid] &= corr_h
            # full rig: samples where every head is valid and every head top-1 correct
            full_valid = valid_mask
            all_correct += int((full_valid & correct_mask).sum().item())
            all_total += int(full_valid.sum().item())

            # slot MAE on active slots
            pred_slots = out["slots"]
            mae = torch.abs(pred_slots - slots) * active
            slot_abs += mae.sum().item()
            slot_n += active.sum().item()

    report = {
        "checkpoint": args.checkpoint,
        "n_samples": {h: tot[h] for h in HEADS},
        "top1": {h: (top1[h] / max(tot[h], 1)) for h in HEADS},
        "top3": {h: (top3[h] / max(tot[h], 1)) for h in HEADS},
        "full_rig_top1": (all_correct / max(all_total, 1)) if all_total else None,
        "full_rig_n": all_total,
        "slot_mae_active": (slot_abs / max(slot_n, 1.0)),
    }

    print("=" * 60)
    print(f"Full-rig eval: {args.checkpoint}")
    print("=" * 60)
    for h in HEADS:
        print(f"  {h:8s} top1={report['top1'][h]:.4f}  top3={report['top3'][h]:.4f}  (n={tot[h]})")
    fr = report["full_rig_top1"]
    print(f"  FULL RIG (all 5 heads top1 correct): {fr:.4f}  (n={all_total})" if fr is not None else "  FULL RIG: n/a (no fully-valid samples)")
    print(f"  slot_mae (active slots):             {report['slot_mae_active']:.4f}")
    print("=" * 60)

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()