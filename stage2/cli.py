"""CLI entrypoint: ``python -m stage2 --input song.wav --output my_tone``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from rendering import config as render_config
from training import config as train_config
from .optimize import run_stage2_optimization
from .separation import load_audio_mono_44k, select_best_window, separate_guitar_bs_roformer_sw


def _default_checkpoint() -> Path:
    ft = train_config.ROOT / "training" / "checkpoints_ft" / "best.pt"
    if ft.exists():
        return ft
    return train_config.CHECKPOINT_DIR / "best.pt"


def _default_model_dir() -> Path:
    repo_dir = render_config.DATASET_DIR / "roformer_models"
    home_dir = train_config.DATASET_DIR / "roformer_models"
    if (repo_dir / "BS-Roformer-SW.ckpt").exists():
        return repo_dir
    if (home_dir / "BS-Roformer-SW.ckpt").exists():
        return home_dir
    return repo_dir


def _default_di_dir() -> Path:
    repo_dir = render_config.DI_ROOT
    home_dir = train_config.DI_DIR
    if repo_dir.exists():
        return repo_dir
    if home_dir.exists():
        return home_dir
    return repo_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stage2", description="Stage 2 BIAS FX 2 BO tone matcher")
    ap.add_argument("--input", type=Path, required=True, help="Target song mix WAV/audio")
    ap.add_argument("--stem", type=Path, default=None, help="Optional pre-separated guitar stem WAV (skips BS-RoFormer-SW)")
    ap.add_argument("--checkpoint", type=Path, default=_default_checkpoint())
    ap.add_argument("--output", required=True, help="Output preset/bank name in BIAS FX 2 GlobalPresets")
    ap.add_argument("--di", type=Path, action="append", default=None, help="Optional calibration DI WAV (repeatable)")
    ap.add_argument("--num-di", type=int, default=1, help="Number of matched DI clips per BO eval (default: 1)")
    ap.add_argument("--di-dir", type=Path, default=_default_di_dir())
    ap.add_argument("--model-dir", type=Path, default=_default_model_dir(), help="Directory containing BS-Roformer-SW.ckpt")
    ap.add_argument("--out-dir", type=Path, default=render_config.ROOT / "stage2" / "outputs")
    ap.add_argument("--max-iter", type=int, default=48)
    ap.add_argument("--top-k-rigs", type=int, default=4)
    ap.add_argument("--trust-delta", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=3, help="Parallel BIAS FX 2 render workers (default: 3)")
    ap.add_argument("--core-iter", type=int, default=None, help="Override Phase B (core tone) eval budget")
    ap.add_argument("--fx-iter", type=int, default=None, help="Override Phase C (post-FX + EQ) eval budget")
    ap.add_argument("--polish-iter", type=int, default=6, help="Phase D 44.1 kHz polish eval budget (default: 6)")
    ap.add_argument("--no-post-eq", action="store_true", help="Disable global 4-band output EQ optimization")
    ap.add_argument("--screen-threshold", type=float, default=0.80, help="Confidence threshold for screening runner-up FX")
    ap.add_argument("--start-sec", type=float, default=None, help="Manual 5.0s window start (auto picks peak guitar energy)")
    ap.add_argument("--no-bleed-mask", action="store_true", help="Disable 60Hz-8.5kHz bleed mask (use for clean studio stems)")
    ap.add_argument("--render-sr", type=int, default=44100, choices=[44100, 22050], help="Render sample rate (44100 default, 22050 faster; never 16000 which cuts the 8.5 kHz FDL upper bound)")
    ap.add_argument("--win-python", type=Path, default=None, help="Path to Windows .venv_win python.exe when running from WSL")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=52)
    args = ap.parse_args(argv)

    mix_44k = load_audio_mono_44k(args.input)
    if args.stem is not None:
        stem_44k = load_audio_mono_44k(args.stem)
    else:
        print(f"[stage2] isolating guitar stem with BS-RoFormer-SW from {args.input} ...", flush=True)
        stem_44k = separate_guitar_bs_roformer_sw(args.input, model_dir=args.model_dir)

    mix_win, stem_win, start_sec = select_best_window(mix_44k, stem_44k, start_sec=args.start_sec)
    print(f"[stage2] selected 5.0s window @ {start_sec:.2f}s", flush=True)

    result = run_stage2_optimization(
        mix_44k=mix_win,
        stem_44k=stem_win,
        checkpoint_path=args.checkpoint,
        output_name=args.output,
        di_dir=args.di_dir,
        out_dir=args.out_dir,
        device=torch.device(args.device),
        max_iter=args.max_iter,
        top_k_rigs=args.top_k_rigs,
        trust_delta=args.trust_delta,
        bleed_mask=not args.no_bleed_mask,
        user_dis=args.di,
        num_di=args.num_di,
        win_python=args.win_python,
        render_sr=args.render_sr,
        seed=args.seed,
        workers=args.workers,
        core_iter=args.core_iter,
        fx_iter=args.fx_iter,
        polish_iter=args.polish_iter,
        enable_post_eq=not args.no_post_eq,
        screen_threshold=args.screen_threshold,
    )
    print(f"[stage2] done! Exported '{args.output}' -> bank {result['bank_folder']} / preset {result['preset_uuid']}", flush=True)
    print(f"[stage2] best rig={result['best_rig_ids']} loss={result['best_metrics']['loss']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())