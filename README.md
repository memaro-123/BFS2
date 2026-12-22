# BFS2 — BIAS FX 2 AI Guitar Tone Matcher

Dual-Stream MERT (Top-K Retrieval & Regression) + Direct VST3 CMA-ES Optimization pipeline that takes any unsplit song and generates a ready-to-load BIAS FX 2 `.vstpreset` preset replicating the guitar tone.

## Project Status

| Stage | Status |
|-------|--------|
| Dataset generation (rendering via BIAS FX 2 VST3) | Complete — ~27,500 clips across 4 passes in `renders_v52/` |
| Dataset validation (`dataset_ready/`) | Complete — 3,648 DI clips, 44.1kHz mono, no issues |
| Stage 1: Dual-Stream MERT training | Greenfield — `training/` package added |
| Stage 2: Direct VST3 CMA-ES polishing + `.vstpreset` export | Not started (Windows-only, requires BIAS FX 2) |

## Repo Layout

```
ai slop/
├── training/               # Stage 1 MERT training pipeline
│   ├── __init__.py
│   ├── config.py           # Hyperparameters (6 GB VRAM tuned)
│   ├── data.py             # MERTDataset: manifest + dual-stream audio pairs
│   ├── model.py            # DualStreamMERT: MERT-v1-95M + multi-task heads
│   ├── loss.py             # MultiTaskLoss: CE + masked Huber + InfoNCE
│   ├── train.py            # Training loop (fp16, grad accumulation, ckpt)
│   └── eval.py             # Checkpoint evaluation on test split
├── rendering/              # VST3 render pipeline (Windows, pedalboard)
├── scripts/                # Batch re-amp / preset parsing scripts
├── dataset_ready/          # Validated DI clips, backing tracks, manifests
├── renders_v52/            # ~27,500 rendered wet clips (gitignored)
├── .gitignore
├── requirements.txt        # Training deps (torch, transformers, etc.)
└── PRESET_FORMAT.md        # .vstpreset binary container format spec
```

## Training Setup (6 GB VRAM Laptop)

### 1. Install dependencies

```bash
cd "/mnt/c/users/andre/ai slop"
pip install -r requirements.txt
```

`requirements.txt` installs: `torch`, `torchaudio`, `transformers`, `numpy`, `soundfile`, `tqdm`, `tensorboard`.

> `pedalboard`, `librosa`, `cma`, `scipy`, `audio-separator[gpu]` are Windows-only / used by the rendering pipeline and are commented out in `requirements.txt`. Install them separately on the Windows box for Stage 2.

### 2. Train Stage 1

```bash
python -m training.train \
  --renders-dir renders_v52 \
  --backing-dir dataset_ready/backing_tracks \
  --epochs 20 \
  --batch-size 1 \
  --accum-steps 8 \
  --device cuda \
  --checkpoint-dir training/checkpoints
```

Key 6 GB VRAM settings (already in `training/config.py`):
- Batch size 1 + gradient accumulation 8 → effective batch ~8
- MERT-v1-95M, bottom ~70% frozen, top ~30% + heads trainable
- fp16 mixed precision + gradient checkpointing
- 5.0s clips @ 16 kHz (MERT native rate)

### 3. Evaluate a checkpoint

```bash
python -m training.eval --checkpoint training/checkpoints/best.pt --device cuda
```

Acceptance gate: top-3 rig recall ≥ 85% and knob MAE ≤ 0.10 on the test split.

### 4. Stage 2 (Windows machine)

Stage 2 runs on the Windows execution machine with BIAS FX 2 VST3 at `C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3`. Use the `rendering.cli`:

```cmd
.venv_win\Scripts\python.exe -m rendering.cli run-all --skip-gate1
```

Then CMA-ES direct-VST3 polishing exports verified `.vstpreset` files to BIAS FX 2 user presets.

## Key Hyperparameters (Stage 1)

| Hyperparameter | Value |
|---|---|
| Backbone | `m-a-p/MERT-v1-95M` |
| Frozen backbone | ~70% bottom layers |
| Precision | fp16 |
| Batch size | 1 + accum 8 (effective ~8) |
| LR (heads) | 1e-4 |
| LR (backbone) | 1e-5 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Loss weights | CE=1.0, Reg=1.0, Contrastive=1.0 |
| InfoNCE temperature | 0.07 |
| Clip duration | 5.0s |
| Sample rate | 16 kHz |
| Train/val/test split | 80/10/10 |

## GitHub

This repo is mirrored at https://github.com/memaro-123/BFS2. The upstream repo was empty; this push seeds it with the Stage 1 training package.
