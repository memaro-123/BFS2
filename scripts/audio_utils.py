"""Shared audio preprocessing, validation, and logging helpers."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 44100
TARGET_PEAK_DBFS = -1.0
MIN_RMS_DBFS = -45.0
SILENCE_THRESHOLD_DBFS = -50.0


def setup_failure_logger(log_path: Path) -> logging.Logger:
    """Create a logger that records corrupted or unreadable files without crashing."""
    logger = logging.getLogger("failed_files")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel audio to 1D float32 mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Handle both (samples, channels) and (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return np.mean(arr, axis=0, dtype=np.float32)
        return np.mean(arr, axis=1, dtype=np.float32)
    raise ValueError(f"Unsupported audio shape: {arr.shape}")


def resample_to_target(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample 1D audio to target_sr using scipy.signal.resample_poly."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    if orig_sr <= 0:
        raise ValueError(f"Invalid sample rate: {orig_sr}")
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    resampled = resample_poly(audio.astype(np.float64), up, down)
    return resampled.astype(np.float32)


def dbfs_to_linear(dbfs: float) -> float:
    """Convert decibels relative to full scale into linear amplitude."""
    return float(10.0 ** (dbfs / 20.0))


def linear_to_dbfs(val: float) -> float:
    """Convert linear amplitude to dBFS, flooring near zero."""
    return float(20.0 * math.log10(max(float(val), 1e-12)))


def compute_rms_dbfs(audio: np.ndarray) -> float:
    """Return RMS energy in dBFS."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    return linear_to_dbfs(rms)


def peak_normalize(audio: np.ndarray, target_dbfs: float = TARGET_PEAK_DBFS) -> np.ndarray:
    """Peak-normalize audio to target_dbfs."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-12:
        return audio.astype(np.float32, copy=False)
    target_amp = dbfs_to_linear(target_dbfs)
    return (audio * (target_amp / peak)).astype(np.float32)


def trim_silence_edges(
    audio: np.ndarray,
    top_db: float = 45.0,
    abs_floor_dbfs: float = SILENCE_THRESHOLD_DBFS,
) -> np.ndarray:
    """Trim leading/trailing silence using librosa top_db and an absolute -50 dBFS floor."""
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio.astype(np.float32), top_db=top_db)
    if trimmed.size == 0:
        return trimmed
    floor_lin = dbfs_to_linear(abs_floor_dbfs)
    above = np.flatnonzero(np.abs(trimmed) >= floor_lin)
    if above.size == 0:
        return np.empty(0, dtype=np.float32)
    return trimmed[above[0] : above[-1] + 1].astype(np.float32, copy=False)


def silence_fraction(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    silence_dbfs: float = SILENCE_THRESHOLD_DBFS,
    frame_ms: float = 25.0,
) -> float:
    """Compute fraction of short frames whose RMS is below silence_dbfs."""
    if audio.size == 0:
        return 1.0
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = max(1, audio.size // frame_len)
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(trimmed.astype(np.float64)), axis=1))
    thresh = dbfs_to_linear(silence_dbfs)
    return float(np.mean(frame_rms < thresh))


def load_audio_mono_44k(path: Path) -> np.ndarray:
    """Load an audio file, convert to mono, and resample to 44,100 Hz."""
    audio, sr = sf.read(str(path), always_2d=False, dtype="float32")
    mono = to_mono(audio)
    return resample_to_target(mono, sr, TARGET_SR)


def save_standard_wav(
    path: Path,
    audio: np.ndarray,
    sr: int = TARGET_SR,
    normalize_dbfs: Optional[float] = TARGET_PEAK_DBFS,
) -> None:
    """Write a 32-bit float mono 44.1 kHz WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.asarray(audio, dtype=np.float32)
    if normalize_dbfs is not None:
        out = peak_normalize(out, normalize_dbfs)
    # Guard against accidental clipping above 0 dBFS
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.999:
        out = out * (dbfs_to_linear(TARGET_PEAK_DBFS) / peak)
    sf.write(str(path), out, sr, subtype="FLOAT", format="WAV")
