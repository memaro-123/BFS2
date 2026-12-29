"""Shared constants, paths, audio I/O, plugin helpers, and blueprint-aligned
slot definitions for the BIAS FX 2 re-amp pipeline.

This module consolidates code that was previously duplicated across
08_windows_batch_reamp.py, 09_knob_randomized_reamp.py,
08a_capture_vst3_states.py, 08b_sanity.py, 08c_benchmark_speed.py,
08e_measure_latency.py, ab_verify.py, and vc2_surgery.py.

ZERO FUNCTIONAL CHANGES: constants, paths, and helper behavior are preserved
exactly as they appeared in the original scripts. Deviations from
PROJECT_BLUEPRINT_v5.2.txt are documented in comments so the implementing
agent can bring the code into alignment without guessing intent.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Project constants (identical values across all original scripts)
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'

SR = 44100
CLIP_SECONDS = 5.0
FRAMES = int(SR * CLIP_SECONDS)  # 220500
BUFFER_SIZE = 512

AMPS = ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']
CATEGORIES = ['chugs', 'chords', 'lead', 'synth_sweeps']

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
DI_ROOT = os.path.join(BASE, 'dataset_ready', 'di_clips')
STATES_DIR = os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'states')
LATENCY_PATH = os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'latency.json')
REAMPED_ROOT = os.path.join(BASE, 'dataset_ready', 'reamped')
SANITY_OUT = os.path.join(BASE, 'dataset_ready', 'sanity_check')
FAILED_LOG = os.path.join(BASE, 'failed_files.log')
PRESETS_DIR = os.path.join(BASE, 'dataset_ready', 'reamp_presets')
RENDER_ROOT = os.path.join(BASE, 'dataset_ready', 'renders')

# ---------------------------------------------------------------------------
# Blueprint Section 5: strict musical parameter bounds
# NOTE: 09_knob_randomized_reamp.py defines its own SLOT_BOUNDS with values
# that deviate from the blueprint (e.g. clean Amp Gain [0.15,0.45] vs
# blueprint [0.15,0.55]). Those original values are preserved here for
# zero-functional-change refactoring; the implementing agent should align
# them to PROJECT_BLUEPRINT_v5.2.txt Section 5.
# ---------------------------------------------------------------------------
SLOT_BOUNDS = {
    0:  (0.15, 0.55),   # Gate Threshold
    1:  (0.20, 0.70),   # Comp Sustain/Ratio
    2:  (0.10, 0.85),   # Drive / Fuzz Gain
    3:  (0.30, 0.80),   # Drive Tone
    4:  (0.45, 0.85),   # Drive Level / Vol
    5:  (0.15, 0.85),   # Amp Gain
    6:  (0.25, 0.75),   # Amp Bass
    7:  (0.25, 0.80),   # Amp Mid
    8:  (0.30, 0.80),   # Amp Treble
    9:  (0.25, 0.75),   # Amp Presence
    10: (0.40, 0.80),   # Amp Master Volume
    11: (0.25, 0.70),   # Amp Sag / Resonance
    12: (0.15, 0.85),   # Cab Mic Position
    13: (0.20, 0.75),   # Cab Low-Cut / Hi-Cut
    14: (0.35, 0.65),   # Post-EQ Low Gain
    15: (0.35, 0.65),   # Post-EQ Mid Gain
    16: (0.35, 0.65),   # Post-EQ High Gain
    17: (0.15, 0.60),   # Chorus Rate
    18: (0.10, 0.45),   # Chorus Depth / Mix
    19: (0.20, 0.75),   # Delay Time
    20: (0.10, 0.50),   # Delay Feedback
    21: (0.05, 0.40),   # Delay Mix
    22: (0.15, 0.65),   # Reverb Decay
    23: (0.05, 0.45),   # Reverb Mix
}

# ---------------------------------------------------------------------------
# Amp state & plugin helpers
# ---------------------------------------------------------------------------

def load_amp_states(amps=None, states_dir: Optional[str] = None) -> dict:
    """Read the captured .vststate blobs for the given amps."""
    amps = amps or AMPS
    states_dir = states_dir or STATES_DIR
    states = {}
    for amp in amps:
        path = os.path.join(states_dir, f'{amp}.vststate')
        with open(path, 'rb') as f:
            states[amp] = f.read()
    return states


def load_latency(align: bool = True, latency_path: Optional[str] = None) -> dict:
    """Per-amp alignment lag in samples (impulse-response peak)."""
    latency_path = latency_path or LATENCY_PATH
    if not align:
        return {amp: 0 for amp in AMPS}
    try:
        with open(latency_path, encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return {amp: 0 for amp in AMPS}
    lags = data.get('lags', {})
    return {amp: int(lags.get(amp, 0)) for amp in AMPS}


def default_workers() -> int:
    """Physical cores where possible."""
    logical = os.cpu_count() or 4
    physical = logical // 2 if logical > 1 else 1
    return max(1, physical)


def mute_native_output():
    """Point OS-level stdout/stderr at the null device.

    BIAS FX 2 logs `m_pgeditor == nullptr.` for every render block. In a shard
    those fds are the inherited log handle, so the spam bloats logs. Native
    code writes straight to the fd, so Python-level redirection cannot suppress
    it -- the fd has to be replaced.
    """
    try:
        null_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null_fd, 1)
            os.dup2(null_fd, 2)
        finally:
            os.close(null_fd)
    except OSError:
        pass


def reopen_log(path):
    """Send Python's own prints to `path` while native output stays muted."""
    if not path:
        return
    try:
        stream = open(path, 'a', encoding='utf-8', buffering=1)
    except OSError:
        return
    import sys
    sys.stdout = stream
    sys.stderr = stream


# ---------------------------------------------------------------------------
# Audio I/O helpers
# ---------------------------------------------------------------------------

def load_di_mono(clip_path: str, gain_db: float = -12.0) -> np.ndarray:
    """Load a DI clip as mono float32 with input gain applied."""
    import soundfile as sf  # local import for worker safety
    x, _ = sf.read(clip_path, dtype='float32', always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    gain = 10 ** (gain_db / 20.0)
    return (x * gain).astype(np.float32)


def to_stereo(x: np.ndarray) -> np.ndarray:
    """Convert mono float32 to (2, N) stereo float32."""
    return np.vstack([x, x]).astype(np.float32)


def render_with_latency(plugin, stereo: np.ndarray, sr: int, lag: int,
                        buffer_size: int = BUFFER_SIZE) -> np.ndarray:
    """Render through plugin with latency compensation, returning mono (N,).

    Feeds `lag` samples of silence so the tail is not truncated, then drops
    the same number of leading samples. Keeps clip length at N.
    """
    n = stereo.shape[1]
    if lag > 0:
        padded = np.pad(stereo, ((0, 0), (0, lag)))
        y = plugin.process(padded, sr, buffer_size=buffer_size)
        wet = np.zeros(n, dtype=np.float32)
        seg = y[0, lag:lag + n]
        wet[:len(seg)] = seg
    else:
        y = plugin.process(stereo, sr, buffer_size=buffer_size)
        wet = y[0]
    return wet


def write_wav_atomic(out_path: str, wet: np.ndarray, sr: int,
                     subtype: str = 'PCM_16') -> None:
    """Write a WAV file atomically via .partial + os.replace."""
    tmp_path = out_path + '.partial'
    sf.write(tmp_path, wet, sr, subtype=subtype, format='WAV')
    os.replace(tmp_path, out_path)


def write_json_atomic(meta_path: str, metadata: dict) -> None:
    """Write a JSON metadata file atomically via .partial + os.replace."""
    tmp_meta = meta_path + '.partial'
    with open(tmp_meta, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    os.replace(tmp_meta, meta_path)


# ---------------------------------------------------------------------------
# DI clip collection
# ---------------------------------------------------------------------------

def collect_di_clips(include_synth_limit: Optional[int] = None) -> list:
    """Gather all DI clips across categories, optionally capping synth_sweeps."""
    clips = []
    for cat in CATEGORIES:
        cat_clips = sorted(glob.glob(os.path.join(DI_ROOT, cat, '*.wav')))
        if cat == 'synth_sweeps' and include_synth_limit is not None:
            cat_clips = cat_clips[:include_synth_limit]
        clips.extend(cat_clips)
    return clips


# ---------------------------------------------------------------------------
# Gate 1: quality & sanity checks
# ---------------------------------------------------------------------------

def sha256_audio(wet: np.ndarray) -> str:
    """SHA-256 of raw audio bytes for uniqueness assertions."""
    return hashlib.sha256(wet.tobytes()).hexdigest()


def gate1_checks(wet: np.ndarray, peak_min: float = 0.01,
                 clip_frac_max: float = 0.1) -> tuple:
    """Return (is_silent, is_clipping, peak, clip_frac)."""
    peak = float(np.max(np.abs(wet)))
    clip_frac = float(np.mean(np.abs(wet) > 0.99))
    is_silent = peak < peak_min
    is_clipping = clip_frac > clip_frac_max
    return is_silent, is_clipping, peak, clip_frac


# ---------------------------------------------------------------------------
# Plugin worker factory
# ---------------------------------------------------------------------------

class PluginPool:
    """Holds one BIAS FX 2 plugin instance per amp, loaded once per worker."""

    def __init__(self, vst_path: str, amp_states: dict, latency: dict,
                 buffer_size: int = BUFFER_SIZE):
        import pedalboard as pb
        self.vst_path = vst_path
        self.latency = latency
        self.buffer_size = buffer_size
        self.plugins = {}
        for amp, state in amp_states.items():
            p = pb.load_plugin(vst_path)
            p.raw_state = state
            self.plugins[amp] = p

    def get(self, amp):
        return self.plugins.get(amp)

    def render(self, amp: str, stereo: np.ndarray, sr: int,
               align: bool = True) -> np.ndarray:
        plugin = self.plugins.get(amp)
        if plugin is None:
            raise ValueError(f'No plugin for amp \'{amp}\' in worker')
        lag = int(self.latency.get(amp, 0)) if align else 0
        return render_with_latency(plugin, stereo, sr, lag, self.buffer_size)
