#!/usr/bin/env python3
"""Task 4: Generate 50 deterministic 5.0-second synthetic DDSP probing signals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, chirp, sosfilt

from audio_utils import (
    TARGET_PEAK_DBFS,
    TARGET_SR,
    dbfs_to_linear,
    peak_normalize,
    save_standard_wav,
)

DURATION_SEC = 5.0
NUM_SAMPLES = int(TARGET_SR * DURATION_SEC)


def apply_short_fade(signal: np.ndarray, fade_ms: float = 5.0) -> np.ndarray:
    """Apply brief linear fade-in/fade-out without introducing edge silence."""
    n_fade = max(1, int(TARGET_SR * fade_ms / 1000.0))
    if signal.size < 2 * n_fade:
        return signal
    out = signal.astype(np.float32, copy=True)
    ramp = np.linspace(0.05, 1.0, n_fade, dtype=np.float32)
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def generate_log_sweep(
    f0: float,
    f1: float,
    level_dbfs: float,
    reverse: bool = False,
) -> np.ndarray:
    """Generate a 5.0s logarithmic sine sweep at a specified peak level in dBFS."""
    t = np.linspace(0.0, DURATION_SEC, NUM_SAMPLES, endpoint=False, dtype=np.float64)
    start_f, end_f = (f1, f0) if reverse else (f0, f1)
    sig = chirp(t, f0=start_f, f1=end_f, t1=DURATION_SEC, method="logarithmic")
    sig = apply_short_fade(sig.astype(np.float32), fade_ms=4.0)
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig * (dbfs_to_linear(level_dbfs) / peak)
    return sig.astype(np.float32)


def pink_noise(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """Generate 1/f pink noise via Voss-McCartney spectral shaping."""
    white = rng.standard_normal(n_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / TARGET_SR)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    scale[0] = 0.0
    pink = np.fft.irfft(spectrum * scale, n=n_samples)
    pink = pink / (np.max(np.abs(pink)) + 1e-12)
    return pink.astype(np.float32)


def generate_pink_noise_bursts(
    rng: np.random.Generator,
    low_hz: float,
    high_hz: float,
    bursts_per_clip: int,
) -> np.ndarray:
    """Generate band-limited pink noise bursts filling a 5.0s window."""
    raw = pink_noise(rng, NUM_SAMPLES)
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=TARGET_SR, output="sos")
    filtered = sosfilt(sos, raw).astype(np.float32)

    # Build burst envelope with low-level floor (-32 dB) so edges/gaps stay measurable
    env = np.full(NUM_SAMPLES, 0.025, dtype=np.float32)
    seg_len = NUM_SAMPLES // bursts_per_clip
    active_len = max(1, int(seg_len * 0.65))
    fade = max(1, int(TARGET_SR * 0.015))
    for i in range(bursts_per_clip):
        start = i * seg_len
        end = min(NUM_SAMPLES, start + active_len)
        if end <= start:
            continue
        burst_env = np.ones(end - start, dtype=np.float32)
        f = min(fade, (end - start) // 3)
        if f > 0:
            burst_env[:f] = np.linspace(0.025, 1.0, f, dtype=np.float32)
            burst_env[-f:] = np.linspace(1.0, 0.025, f, dtype=np.float32)
        env[start:end] = burst_env
    # Keep start/end non-silent
    env[: min(NUM_SAMPLES, int(0.05 * TARGET_SR))] = np.maximum(
        env[: min(NUM_SAMPLES, int(0.05 * TARGET_SR))], 0.25
    )
    env[-min(NUM_SAMPLES, int(0.05 * TARGET_SR)) :] = np.maximum(
        env[-min(NUM_SAMPLES, int(0.05 * TARGET_SR)) :], 0.25
    )
    out = peak_normalize(filtered * env, TARGET_PEAK_DBFS)
    return out


def karplus_strong_pluck(
    rng: np.random.Generator,
    freq_hz: float,
    n_samples: int,
    damping: float = 0.9975,
    brightness: float = 0.5,
) -> np.ndarray:
    """Synthesize a plucked guitar string using the Karplus-Strong algorithm."""
    period = max(2, int(round(TARGET_SR / freq_hz)))
    # Fractional delay correction via simple low-pass blending
    buf = rng.uniform(-1.0, 1.0, size=period).astype(np.float64)
    # Initial pick low-pass smoothing for realistic string body
    for _ in range(2):
        buf = 0.5 * buf + 0.5 * np.roll(buf, 1)
    out = np.zeros(n_samples, dtype=np.float32)
    idx = 0
    for n in range(n_samples):
        nxt = (idx + 1) % period
        val = buf[idx]
        out[n] = float(val)
        filtered = brightness * buf[idx] + (1.0 - brightness) * buf[nxt]
        buf[idx] = damping * filtered
        idx = nxt
    return out


def generate_ks_sequence(
    rng: np.random.Generator,
    freqs_hz: list[float],
    damping: float = 0.9985,
    brightness: float = 0.52,
) -> np.ndarray:
    """Render a sequence of Karplus-Strong plucks across 5.0 seconds without dead tail."""
    out = np.zeros(NUM_SAMPLES, dtype=np.float32)
    n_plucks = len(freqs_hz)
    step = NUM_SAMPLES // n_plucks
    for i, f_hz in enumerate(freqs_hz):
        start = i * step
        rem = NUM_SAMPLES - start
        pluck = karplus_strong_pluck(rng, f_hz, rem, damping=damping, brightness=brightness)
        out[start:] += pluck
    return peak_normalize(out, TARGET_PEAK_DBFS)


def build_all_signals(output_dir: Path) -> int:
    """Generate all 50 deterministic probing WAVs in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=42)
    count = 0

    # 1) 15 Logarithmic Sine Sweeps (40 Hz -> 10 kHz at -24, -12, -3 dBFS)
    sweep_specs = [
        # 5 at -24 dBFS
        (40.0, 10000.0, -24.0, False, "up_full"),
        (40.0, 10000.0, -24.0, True, "down_full"),
        (40.0, 5000.0, -24.0, False, "up_mid"),
        (80.0, 10000.0, -24.0, False, "up_gtr"),
        (50.0, 8000.0, -24.0, True, "down_gtr"),
        # 5 at -12 dBFS
        (40.0, 10000.0, -12.0, False, "up_full"),
        (40.0, 10000.0, -12.0, True, "down_full"),
        (40.0, 5000.0, -12.0, False, "up_mid"),
        (80.0, 10000.0, -12.0, False, "up_gtr"),
        (50.0, 8000.0, -12.0, True, "down_gtr"),
        # 5 at -3 dBFS
        (40.0, 10000.0, -3.0, False, "up_full"),
        (40.0, 10000.0, -3.0, True, "down_full"),
        (40.0, 5000.0, -3.0, False, "up_mid"),
        (80.0, 10000.0, -3.0, False, "up_gtr"),
        (50.0, 8000.0, -3.0, True, "down_gtr"),
    ]
    for idx, (f0, f1, lvl, rev, tag) in enumerate(sweep_specs, start=1):
        sig = generate_log_sweep(f0, f1, lvl, reverse=rev)
        fname = f"synth_{idx:02d}_logsweep_{tag}_{int(abs(lvl))}dbfs.wav"
        # Preserve exact probing level for sweeps (-24/-12/-3 dBFS)
        save_standard_wav(output_dir / fname, sig, TARGET_SR, normalize_dbfs=None)
        count += 1

    # 2) 15 Band-limited Pink Noise Bursts
    noise_bands = [
        (60.0, 350.0, 4, "sub_low"),
        (80.0, 600.0, 5, "low_chug"),
        (120.0, 1200.0, 4, "low_mid"),
        (250.0, 2500.0, 6, "mid_body"),
        (400.0, 4000.0, 5, "presence"),
        (800.0, 6500.0, 4, "high_bite"),
        (1200.0, 9000.0, 6, "fizz_probe"),
        (60.0, 6000.0, 3, "wide_slow"),
        (60.0, 6000.0, 8, "wide_fast"),
        (80.0, 3500.0, 5, "gtr_core"),
        (150.0, 5000.0, 4, "amp_voicing"),
        (100.0, 8000.0, 6, "cab_ir_probe"),
        (200.0, 1800.0, 7, "honk_band"),
        (500.0, 7500.0, 5, "treble_probe"),
        (70.0, 9500.0, 4, "full_band"),
    ]
    for offset, (lo, hi, bursts, tag) in enumerate(noise_bands, start=1):
        sig = generate_pink_noise_bursts(rng, lo, hi, bursts)
        fname = f"synth_{15 + offset:02d}_pinkburst_{tag}.wav"
        save_standard_wav(output_dir / fname, sig, TARGET_SR, normalize_dbfs=TARGET_PEAK_DBFS)
        count += 1

    # 3) 20 Karplus-Strong Plucked Synthetic Guitar Strings (E2=82.41 Hz to E6=1318.51 Hz)
    # Standard tuning open strings & fretboard pitches up to E6
    note_sequences = [
        ("E2_chug", [82.41, 82.41, 82.41, 82.41], 0.9980, 0.40),
        ("A2_chug", [110.00, 110.00, 110.00, 110.00], 0.9982, 0.42),
        ("D3_riff", [146.83, 164.81, 146.83, 196.00], 0.9986, 0.48),
        ("G3_riff", [196.00, 220.00, 246.94, 196.00], 0.9987, 0.50),
        ("B3_melody", [246.94, 293.66, 329.63, 246.94], 0.9988, 0.54),
        ("E4_lead", [329.63, 392.00, 440.00, 329.63], 0.9990, 0.56),
        ("open_strings_asc", [82.41, 110.00, 146.83, 196.00, 246.94, 329.63], 0.9990, 0.50),
        ("open_strings_desc", [329.63, 246.94, 196.00, 146.83, 110.00, 82.41], 0.9990, 0.50),
        ("power_chord_E2", [82.41, 123.47, 164.81, 82.41, 123.47], 0.9985, 0.45),
        ("power_chord_A2", [110.00, 164.81, 220.00, 110.00, 164.81], 0.9985, 0.45),
        ("Em_arpeggio", [82.41, 123.47, 164.81, 196.00, 246.94, 329.63], 0.9991, 0.52),
        ("Am_arpeggio", [110.00, 164.81, 220.00, 261.63, 329.63, 440.00], 0.9991, 0.52),
        ("mid_octave_E4_A4", [329.63, 369.99, 440.00, 493.88], 0.9990, 0.58),
        ("high_lead_B4_E5", [493.88, 554.37, 587.33, 659.25], 0.9991, 0.60),
        ("upper_fret_G5_B5", [783.99, 880.00, 987.77, 783.99], 0.9992, 0.62),
        ("top_range_C6_E6", [1046.50, 1174.66, 1318.51, 1046.50], 0.9993, 0.64),
        ("E2_to_E6_sweep", [82.41, 164.81, 329.63, 659.25, 1318.51], 0.9992, 0.55),
        ("E6_to_E2_sweep", [1318.51, 659.25, 329.63, 164.81, 82.41], 0.9992, 0.55),
        ("bright_pick_E3_E5", [164.81, 246.94, 329.63, 493.88, 659.25], 0.9989, 0.72),
        ("warm_neck_E2_G4", [82.41, 146.83, 246.94, 392.00], 0.9991, 0.30),
    ]
    for offset, (tag, freqs, damp, bright) in enumerate(note_sequences, start=1):
        sig = generate_ks_sequence(rng, freqs, damping=damp, brightness=bright)
        fname = f"synth_{30 + offset:02d}_ks_{tag}.wav"
        save_standard_wav(output_dir / fname, sig, TARGET_SR, normalize_dbfs=TARGET_PEAK_DBFS)
        count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 50 deterministic synthetic DDSP probing signals.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset_ready" / "di_clips" / "synth_sweeps",
        help="Destination folder for generated WAV files.",
    )
    args = parser.parse_args()
    total = build_all_signals(args.output_dir)
    print(f"Generated {total} deterministic 5.0s WAV files in {args.output_dir}")


if __name__ == "__main__":
    main()
