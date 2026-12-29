"""BS-RoFormer-SW guitar stem extraction and active 5.0s window selection."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

from rendering import config as render_config
from training import config as train_config

MODEL_FILENAME = "BS-Roformer-SW.ckpt"
YAML_FILENAME = "BS-Roformer-SW.yaml"
FALLBACK_URLS = {
    MODEL_FILENAME: "https://huggingface.co/lainlives/audio-separator-models/resolve/main/BS-Roformer-SW.ckpt",
    YAML_FILENAME: "https://huggingface.co/lainlives/audio-separator-models/resolve/main/BS-Roformer-SW.yaml",
}


def _ensure_model_files(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in FALLBACK_URLS.items():
        dest = model_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            continue
        tmp = dest.with_name(f".{fname}.downloading")
        print(f"[stage2] downloading {fname} -> {dest}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "BiasFX2-Stage2/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
        os.replace(tmp, dest)


def load_audio_mono_44k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if sr != render_config.SAMPLE_RATE:
        audio = torchaudio.transforms.Resample(sr, render_config.SAMPLE_RATE)(
            torch.from_numpy(audio)
        ).numpy()
    return np.ascontiguousarray(audio, dtype=np.float32)


def separate_guitar_bs_roformer_sw(
    input_path: Path,
    model_dir: Path,
    overlap: int = 2,
) -> np.ndarray:
    """Run BS-RoFormer-SW on ``input_path`` and return mono 44.1 kHz guitar stem."""
    from audio_separator.separator import Separator

    _ensure_model_files(model_dir)
    with tempfile.TemporaryDirectory(prefix="stage2_rofo_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        # Stage input to a neutral filename so the stem matcher below is not
        # fooled by "guitar" in the user's input filename.
        neutral_input = tmp_dir / "input_mix.wav"
        mix_44k = load_audio_mono_44k(input_path)
        sf.write(str(neutral_input), mix_44k, render_config.SAMPLE_RATE, subtype="PCM_16")
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_dir),
            output_dir=str(tmp_dir),
            output_format="WAV",
            sample_rate=render_config.SAMPLE_RATE,
            use_autocast=torch.cuda.is_available(),
            use_soundfile=True,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": 1,
                "overlap": overlap,
                "pitch_shift": 0,
            },
        )
        sep.load_model(model_filename=MODEL_FILENAME)
        outputs = sep.separate(str(neutral_input))
        guitar_file: Optional[Path] = None
        for rel in outputs:
            p = Path(rel) if Path(rel).is_absolute() else tmp_dir / rel
            if "(guitar)" in p.name.lower() and p.exists():
                guitar_file = p
                break
        if guitar_file is None:
            raise RuntimeError(f"BS-RoFormer-SW did not output a guitar stem: {outputs}")
        return load_audio_mono_44k(guitar_file)


def select_best_window(
    mix_44k: np.ndarray,
    stem_44k: np.ndarray,
    start_sec: Optional[float] = None,
    seconds: float = train_config.CLIP_SECONDS,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract aligned 5.0s segments from mix and stem (highest guitar-energy window if auto)."""
    sr = render_config.SAMPLE_RATE
    win_len = int(round(seconds * sr))
    n = min(len(mix_44k), len(stem_44k))
    if n <= win_len:
        m_out = np.zeros(win_len, dtype=np.float32)
        s_out = np.zeros(win_len, dtype=np.float32)
        m_out[: len(mix_44k[:win_len])] = mix_44k[:win_len]
        s_out[: len(stem_44k[:win_len])] = stem_44k[:win_len]
        return m_out, s_out, 0.0

    if start_sec is not None:
        start = max(0, min(int(round(start_sec * sr)), n - win_len))
    else:
        hop = sr // 2  # 0.5s sliding step
        sq = stem_44k[:n].astype(np.float64) ** 2
        csum = np.concatenate([[0.0], np.cumsum(sq)])
        best_start = 0
        best_energy = -1.0
        for s in range(0, n - win_len + 1, hop):
            energy = csum[s + win_len] - csum[s]
            if energy > best_energy:
                best_energy = energy
                best_start = s
        start = best_start

    return (
        np.ascontiguousarray(mix_44k[start : start + win_len], dtype=np.float32),
        np.ascontiguousarray(stem_44k[start : start + win_len], dtype=np.float32),
        start / float(sr),
    )
