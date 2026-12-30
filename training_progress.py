import json
import sys
import time
from pathlib import Path

PROGRESS = Path(__file__).resolve().parent / "training" / "checkpoints" / "progress.json"
CHECKPOINT = PROGRESS.parent / "latest.pt"


def main():
    if not PROGRESS.exists():
        print(f"Waiting for {PROGRESS} ...")
        return 0

    p = json.loads(PROGRESS.read_text(encoding="utf-8"))
    phase = p.get("phase", "?")
    elapsed = float(p.get("elapsed_s", 0))
    print(f"phase={phase} elapsed={elapsed/60:.1f}m")

    if phase == "epoch":
        total_steps = float(p.get("total_steps") or 0)
        step = float(p.get("global_step") or 0)
        if total_steps > 0 and step > 0:
            frac = step / total_steps
            eta = elapsed * (1 - frac) / frac if frac > 0 else 0
            print(f"epoch={p.get('epoch')}/{p.get('epochs_total')} step={int(step)}/{int(total_steps)} "
                  f"({frac*100:.1f}%)")
            print(f"ETA: {eta/60:.1f}m remaining")
            print(f"train_loss={p.get('train_loss')} val_loss={p.get('val_loss')} "
                  f"top3={p.get('top3_recall')} slot_mae={p.get('slot_mae')} best={p.get('best_val_loss')}")
    elif phase in ("data_loaded", "starting"):
        print("initializing (data/model load or first batch separation/download)...")
    elif phase in ("finished", "failed"):
        print(f"done phase={phase} passed={p.get('passed')}")

    if CHECKPOINT.exists():
        print(f"latest.pt mtime={CHECKPOINT.stat().st_mtime:.0f} size={CHECKPOINT.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
