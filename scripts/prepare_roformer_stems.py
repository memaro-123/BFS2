#!/usr/bin/env python3
"""Generate (Stream A full mix, Stream B BS-RoFormer-SW guitar stem) training pairs
for Stage 1 fine-tuning on real guitar passes (default: Pass 1 & Pass 4).

Outputs 16 kHz mono PCM_16 WAV pairs under ``<out-dir>/pass{p}/{shard}/``
and ``<out-dir>/roformer_manifest.jsonl`` without touching ``renders_v52/`` or
``dataset_ready/``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import config as train_config
from training.data import ClipRecord, scan_manifests

def _default_model_dir() -> Path:
    repo_dir = ROOT / "dataset_ready" / "roformer_models"
    home_dir = train_config.DATASET_DIR / "roformer_models"
    if (repo_dir / "BS-Roformer-SW.ckpt").exists():
        return repo_dir
    if (home_dir / "BS-Roformer-SW.ckpt").exists():
        return home_dir
    return repo_dir

MODEL_FILENAME = "BS-Roformer-SW.ckpt"
YAML_FILENAME = "BS-Roformer-SW.yaml"
FALLBACK_MODEL_URLS = {
    MODEL_FILENAME: "https://huggingface.co/lainlives/audio-separator-models/resolve/main/BS-Roformer-SW.ckpt",
    YAML_FILENAME: "https://huggingface.co/lainlives/audio-separator-models/resolve/main/BS-Roformer-SW.yaml",
}
RENDER_SR = 44100
ROFORMER_CHUNK_SAMPLES = 588800  # BS-Roformer-SW native 13.35s window @ 44.1 kHz
CLIP_SAMPLES_44K = int(RENDER_SR * train_config.CLIP_SECONDS)  # 220500


def _download_if_missing(model_dir: Path, filename: str) -> Path:
    dest = model_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = FALLBACK_MODEL_URLS.get(filename)
    if not url:
        return dest
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{filename}.downloading")
    print(f"[roformer] downloading {filename} from mirror -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "BiasFX2-Stage2/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    os.replace(tmp, dest)
    return dest


def load_bs_roformer_separator(model_dir: Path, work_dir: Path, overlap: int = 2, batch_size: int = 1):
    """Initialize audio-separator with BS-RoFormer-SW loaded once in VRAM."""
    import logging
    from audio_separator.separator import Separator

    _download_if_missing(model_dir, YAML_FILENAME)
    _download_if_missing(model_dir, MODEL_FILENAME)

    sep = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(model_dir),
        output_dir=str(work_dir),
        output_format="WAV",
        sample_rate=RENDER_SR,
        use_autocast=torch.cuda.is_available(),
        use_soundfile=True,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": batch_size,
            "overlap": overlap,
            "pitch_shift": 0,
        },
    )
    sep.load_model(model_filename=MODEL_FILENAME)
    return sep


def _write_wav_atomic(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp.wav")
    os.close(fd)
    try:
        sf.write(tmp, np.asarray(audio, dtype=np.float32), sr, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _resample_to_16k(audio_44k: np.ndarray, resampler: torchaudio.transforms.Resample) -> np.ndarray:
    x = np.asarray(audio_44k, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    y = resampler(torch.from_numpy(np.ascontiguousarray(x))).numpy()
    if len(y) >= train_config.CLIP_SAMPLES:
        return np.ascontiguousarray(y[: train_config.CLIP_SAMPLES], dtype=np.float32)
    out = np.zeros(train_config.CLIP_SAMPLES, dtype=np.float32)
    out[: len(y)] = y
    return out


def _load_backing_44k(backing_dir: Path) -> List[Tuple[str, np.ndarray, float]]:
    items: List[Tuple[str, np.ndarray, float]] = []
    if not backing_dir.exists():
        raise FileNotFoundError(f"Backing dir not found: {backing_dir}")
    resamplers: Dict[int, torchaudio.transforms.Resample] = {}
    for p in sorted(backing_dir.glob("*.wav")):
        x, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = np.ascontiguousarray(x, dtype=np.float32)
        if sr != RENDER_SR:
            rs = resamplers.get(sr)
            if rs is None:
                rs = torchaudio.transforms.Resample(sr, RENDER_SR)
                resamplers[sr] = rs
            x = rs(torch.from_numpy(x)).numpy()
        if len(x) < CLIP_SAMPLES_44K:
            pad = np.zeros(CLIP_SAMPLES_44K, dtype=np.float32)
            pad[: len(x)] = x
            x = pad
        else:
            x = np.ascontiguousarray(x[:CLIP_SAMPLES_44K], dtype=np.float32)
        pwr = float(np.mean(x ** 2) + 1e-12)
        items.append((p.name, x, pwr))
    if not items:
        raise RuntimeError(f"No backing WAVs found under {backing_dir}")
    return items


def _find_guitar_stem_path(output_files: List[str], work_dir: Path) -> Path:
    for rel in output_files:
        p = Path(rel)
        if not p.is_absolute():
            p = work_dir / p
        if "(guitar)" in p.name.lower() and p.exists():
            return p
    raise RuntimeError(f"BS-RoFormer-SW did not emit a guitar stem: {output_files}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Precompute BS-RoFormer-SW (mix, guitar_stem) pairs")
    ap.add_argument("--renders-dir", type=Path, default=train_config.RENDERS_DIR)
    ap.add_argument("--backing-dir", type=Path, default=train_config.BACKING_DIR)
    ap.add_argument("--out-dir", type=Path, default=train_config.DATASET_DIR / "separated")
    ap.add_argument("--model-dir", type=Path, default=_default_model_dir())
    ap.add_argument("--passes", default="1,4", help="Comma-separated pass IDs (default: 1,4)")
    ap.add_argument("--pack", type=int, default=2, choices=[1, 2],
                    help="Pack 2x 5s clips with 1.67s silence into one 13.35s BS-RoFormer-SW chunk")
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=train_config.DataConfig.seed)
    ap.add_argument("--limit", type=int, default=0, help="Optional max clips (smoke test)")
    args = ap.parse_args()

    target_passes = {int(x.strip()) for x in args.passes.split(",") if x.strip()}
    records = [r for r in scan_manifests(args.renders_dir) if r.pass_id in target_passes and r.wet_path.exists()]
    if args.limit > 0:
        records = records[: args.limit]
    if not records:
        raise RuntimeError(f"No clips found for passes {sorted(target_passes)} in {args.renders_dir}")

    backings = _load_backing_44k(args.backing_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = args.out_dir / "roformer_manifest.jsonl"

    pending: List[Tuple[ClipRecord, Path, Path]] = []
    for rec in records:
        sdir = args.out_dir / f"pass{rec.pass_id}" / rec.shard
        mix_p = sdir / f"{rec.index:05d}_mix.wav"
        stem_p = sdir / f"{rec.index:05d}_stem.wav"
        if mix_p.exists() and stem_p.exists() and mix_p.stat().st_size > 0 and stem_p.stat().st_size > 0:
            continue
        pending.append((rec, mix_p, stem_p))

    print(f"[roformer] total={len(records)} pending={len(pending)} passes={sorted(target_passes)} pack={args.pack}")
    if not pending:
        return 0

    resampler_16k = torchaudio.transforms.Resample(RENDER_SR, train_config.SAMPLE_RATE)
    resamplers_in: Dict[int, torchaudio.transforms.Resample] = {}
    rng = random.Random(args.seed)

    with tempfile.TemporaryDirectory(prefix="bsrofo_work_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        sep = load_bs_roformer_separator(args.model_dir, work_dir, overlap=args.overlap, batch_size=args.batch_size)

        pbar = tqdm(total=len(pending), desc="BS-RoFormer-SW")
        with open(manifest_out, "a", encoding="utf-8") as mf:
            idx = 0
            while idx < len(pending):
                group = pending[idx : idx + args.pack]
                idx += len(group)

                mixes_44k: List[np.ndarray] = []
                metas: List[Tuple[ClipRecord, Path, Path, str, float]] = []
                for rec, mix_p, stem_p in group:
                    g, sr = sf.read(str(rec.wet_path), dtype="float32", always_2d=False)
                    if g.ndim > 1:
                        g = g.mean(axis=1)
                    g = np.ascontiguousarray(g, dtype=np.float32)
                    if sr != RENDER_SR:
                        rs = resamplers_in.get(sr)
                        if rs is None:
                            rs = torchaudio.transforms.Resample(sr, RENDER_SR)
                            resamplers_in[sr] = rs
                        g = rs(torch.from_numpy(g)).numpy()
                    if len(g) < CLIP_SAMPLES_44K:
                        gp = np.zeros(CLIP_SAMPLES_44K, dtype=np.float32)
                        gp[: len(g)] = g
                        g = gp
                    else:
                        g = np.ascontiguousarray(g[:CLIP_SAMPLES_44K], dtype=np.float32)

                    b_name, b_wav, b_pwr = backings[rng.randrange(len(backings))]
                    snr_db = rng.uniform(*train_config.MIX_SNR_DB)
                    g_pwr = float(np.mean(g ** 2) + 1e-12)
                    scale = np.float32(np.sqrt(g_pwr / (b_pwr * (10.0 ** (snr_db / 10.0)))))
                    mix = g + b_wav * scale
                    peak = float(np.max(np.abs(mix)))
                    if peak > 0.98:
                        mix = mix * np.float32(0.98 / peak)
                    mixes_44k.append(mix.astype(np.float32, copy=False))
                    metas.append((rec, mix_p, stem_p, b_name, snr_db))

                if len(mixes_44k) == 2:
                    buf = np.zeros(ROFORMER_CHUNK_SAMPLES, dtype=np.float32)
                    half = ROFORMER_CHUNK_SAMPLES // 2  # 294400 (leaves 1.676s silence gap)
                    buf[:CLIP_SAMPLES_44K] = mixes_44k[0]
                    buf[half : half + CLIP_SAMPLES_44K] = mixes_44k[1]
                    offsets = [0, half]
                else:
                    buf = mixes_44k[0]
                    offsets = [0]

                in_wav = work_dir / "batch_in.wav"
                stereo = np.stack([buf, buf], axis=-1)
                sf.write(str(in_wav), stereo, RENDER_SR, subtype="FLOAT", format="WAV")

                out_files = sep.separate(str(in_wav))
                guitar_path = _find_guitar_stem_path(out_files, work_dir)
                sep_audio, _ = sf.read(str(guitar_path), dtype="float32", always_2d=False)
                if sep_audio.ndim > 1:
                    sep_audio = sep_audio.mean(axis=1)

                for out_f in out_files:
                    fp = Path(out_f) if Path(out_f).is_absolute() else work_dir / out_f
                    if fp.exists():
                        fp.unlink()

                for off, mix_44k, (rec, mix_p, stem_p, b_name, snr_db) in zip(offsets, mixes_44k, metas):
                    stem_44k = sep_audio[off : off + CLIP_SAMPLES_44K]
                    mix_16k = _resample_to_16k(mix_44k, resampler_16k)
                    stem_16k = _resample_to_16k(stem_44k, resampler_16k)
                    _write_wav_atomic(mix_p, mix_16k, train_config.SAMPLE_RATE)
                    _write_wav_atomic(stem_p, stem_16k, train_config.SAMPLE_RATE)
                    mf.write(json.dumps({
                        "pass_id": rec.pass_id,
                        "shard": rec.shard,
                        "index": rec.index,
                        "backing": b_name,
                        "snr_db": round(snr_db, 3),
                        "mix_rel": str(mix_p.relative_to(args.out_dir)),
                        "stem_rel": str(stem_p.relative_to(args.out_dir)),
                    }) + "\n")
                    pbar.update(1)
                mf.flush()
        pbar.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
