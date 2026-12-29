#!/usr/bin/env python3
"""Task 3: Parallel DI slicer, normalizer, and playing-style classifier."""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

from audio_utils import (
    MIN_RMS_DBFS,
    TARGET_PEAK_DBFS,
    TARGET_SR,
    compute_rms_dbfs,
    load_audio_mono_44k,
    save_standard_wav,
    setup_failure_logger,
    silence_fraction,
    trim_silence_edges,
)

WINDOW_SEC = 5.0
WINDOW_SAMPLES = int(TARGET_SR * WINDOW_SEC)
AUDIO_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}


def classify_di_clip(audio: np.ndarray, sr: int = TARGET_SR) -> str:
    """Classify a 5s DI guitar clip into 'chugs', 'chords', or 'lead'."""
    y = audio.astype(np.float32)

    # Spectral centroid (Hz)
    centroid = float(np.median(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # Onset strength
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_mean = float(np.mean(onset_env)) if onset_env.size else 0.0
    onset_p90 = float(np.percentile(onset_env, 90)) if onset_env.size else 0.0

    # Low-end energy ratio (80-250 Hz vs 80-6000 Hz)
    stft_pow = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    band_low = (freqs >= 80.0) & (freqs <= 250.0)
    band_all = (freqs >= 80.0) & (freqs <= 6000.0)
    total_energy = float(np.sum(stft_pow[band_all])) + 1e-12
    low_ratio = float(np.sum(stft_pow[band_low])) / total_energy

    # Chroma polyphonic density (average active pitch classes per frame)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=4096, hop_length=512)
    frame_max = np.max(chroma, axis=0, keepdims=True) + 1e-12
    norm_chroma = chroma / frame_max
    poly_density = float(np.mean(np.sum(norm_chroma > 0.45, axis=0)))

    # RMS sustain envelope ratio
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_p90 = float(np.percentile(rms, 90)) + 1e-12
    rms_sustain = float(np.median(rms)) / rms_p90

    # Decision rules aligned with acoustic feature definitions
    if centroid < 1200.0 and (low_ratio >= 0.22 or onset_p90 >= 1.8) and poly_density < 3.6:
        return "chugs"
    if centroid > 1400.0 and poly_density < 3.0:
        return "lead"
    if poly_density >= 2.8 or (rms_sustain >= 0.42 and onset_mean < 1.8):
        return "chords"
    if centroid < 1200.0:
        return "chugs"
    if centroid > 1400.0:
        return "lead"
    return "chords"


def _is_clean_guitar_di(path: Path) -> bool:
    """Filter out AppleDouble metadata files, backing/archives, and mic recordings."""
    if path.name.startswith("._"):
        return False
    parts_low = {p.lower() for p in path.parts}
    if "backing" in parts_low or "multitracks" in parts_low or "archives" in parts_low:
        return False
    if "acoustic_mic" in parts_low:
        return False
    name_low = path.name.lower()
    if "mic" in name_low and "pickup" not in name_low:
        return False
    return True


def process_single_di_file(task: tuple[str, str, str]) -> tuple[str, dict[str, int], str]:
    """Worker function: load, resample, trim, slice into 5s clips, classify, and save."""
    src_str, out_dir_str, _log_str = task
    src = Path(src_str)
    out_dir = Path(out_dir_str)
    counts = {"chugs": 0, "chords": 0, "lead": 0}

    try:
        info = sf.info(str(src))
        if info.samplerate <= 0 or (info.frames / info.samplerate) < WINDOW_SEC:
            return src_str, counts, ""
        audio = load_audio_mono_44k(src)
        trimmed = trim_silence_edges(audio, top_db=45.0)
        if trimmed.size < WINDOW_SAMPLES:
            return src_str, counts, ""

        file_hash = hashlib.md5(src_str.encode("utf-8")).hexdigest()[:8]
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in src.stem)[:40]

        n_windows = trimmed.size // WINDOW_SAMPLES
        for idx in range(n_windows):
            win = trimmed[idx * WINDOW_SAMPLES : (idx + 1) * WINDOW_SAMPLES]
            if silence_fraction(win, TARGET_SR) > 0.30:
                continue
            if compute_rms_dbfs(win) < MIN_RMS_DBFS:
                continue

            label = classify_di_clip(win, TARGET_SR)
            out_path = out_dir / label / f"{stem}_{file_hash}_w{idx:03d}.wav"
            save_standard_wav(out_path, win, TARGET_SR, normalize_dbfs=TARGET_PEAK_DBFS)
            counts[label] += 1

        return src_str, counts, ""
    except Exception as exc:
        return src_str, counts, f"{type(exc).__name__}: {exc}"


def discover_di_files(raw_dir: Path, local_folder: Path | None = None) -> list[Path]:
    """Collect candidate raw DI audio files using fast pruned os.walk."""
    skip_dirs = {"archives", "backing", "multitracks", "annotation", "annotations", "acoustic_mic"}
    files: list[Path] = []
    roots: list[Path] = []
    if raw_dir.exists():
        # Scan DI subfolders directly if present, skipping non-DI directories
        for child in raw_dir.iterdir():
            if child.is_dir() and child.name.lower() not in skip_dirs:
                roots.append(child)
    if local_folder and local_folder.exists():
        roots.append(local_folder)

    for search_root in roots:
        for dirpath, dirnames, filenames in os.walk(search_root):
            dirnames[:] = [d for d in dirnames if d.lower() not in skip_dirs and not d.startswith(".")]
            for fn in filenames:
                if fn.startswith("._"):
                    continue
                p = Path(dirpath) / fn
                if p.suffix.lower() in AUDIO_EXTS and _is_clean_guitar_di(p):
                    files.append(p)

    seen: set[str] = set()
    unique: list[Path] = []
    for p in sorted(files):
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Process raw guitar DI audio into 5s classified clips.")
    parser.add_argument("--raw-dir", type=Path, default=root / "raw_downloads")
    parser.add_argument("--local-folder", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=root / "dataset_ready" / "di_clips")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2))))
    args = parser.parse_args()

    for sub in ("chugs", "chords", "lead"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_path = root / "failed_files.log"
    logger = setup_failure_logger(log_path)

    di_files = discover_di_files(args.raw_dir, args.local_folder)
    print(f"Found {len(di_files)} raw DI files to process with {args.workers} workers.")

    totals = {"chugs": 0, "chords": 0, "lead": 0}
    failed = 0
    tasks = [(str(p), str(args.out_dir), str(log_path)) for p in di_files]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_single_di_file, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing DI"):
            src_str, counts, err = fut.result()
            if err:
                failed += 1
                logger.info("DI file failed %s | %s", src_str, err)
            else:
                for k, v in counts.items():
                    totals[k] += v

    print(f"DI processing complete: {totals} (failed={failed})")


if __name__ == "__main__":
    main()
