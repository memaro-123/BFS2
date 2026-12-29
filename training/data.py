"""Dataset and dataloader for Stage 1 Dual-Stream MERT training.

Reads rendered clips + manifests from ``renders_v52/pass{1-4}/{shard}/``,
builds (Stream A full mix, Stream B guitar stem) audio pairs, and returns
rig labels + 22-slot knob targets with an active-slot mask.

Stream A = wet guitar render optionally remixed with a backing track
(blueprint: guitar-to-mix SNR -3 to +6 dB).
Stream B = wet guitar alone as a clean-stem proxy, with p=0.2 "degradation"
where the full mix is fed instead (robustness to RoFormer separation artifacts).
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torchaudio.functional.functional import _fix_waveform_shape, _stretch_waveform
from torch.utils.data import Dataset

try:
    import soxr as _soxr
except ImportError:  # pragma: no cover - fallback if libsoxr is unavailable
    _soxr = None

from . import config as train_config


# ---------------------------------------------------------------------------
# Slot -> rig component mapping (blueprint v6.0 §4 signal order)
# ---------------------------------------------------------------------------
SLOT_TO_COMPONENT: Dict[int, str] = {
    0: "gate",
    1: "comp",
    2: "drive",
    3: "drive",
    4: "drive",
    5: "amp",
    6: "amp",
    7: "amp",
    8: "amp",
    9: "amp",
    10: "amp",
    # Slot 11 is the cab mic position (old slot 13 after dropping 11/12).
    11: "amp",
    # Old slots 14-23 were compacted by two: chorus 12-14, delay 15-17,
    # reverb 18-20, fixed output trim 21.
    12: "chorus",
    13: "chorus",
    14: "chorus",
    15: "delay",
    16: "delay",
    17: "delay",
    18: "reverb",
    19: "reverb",
    20: "reverb",
    # Slot 21 (output trim) is fixed 0.5 at inference -> not trained
}

COMPONENT_SLOTS: Dict[str, List[int]] = {}
for _slot, _comp in SLOT_TO_COMPONENT.items():
    COMPONENT_SLOTS.setdefault(_comp, []).append(_slot)

# Canonical key aliases between render manifests and training heads/slots.
_MASK_KEY_ALIASES: Dict[str, str] = {
    "pedal": "drive",
    "mod": "chorus",
}
_LABEL_KEY_ALIASES: Dict[str, str] = {
    "pedal": "drive",
    "chorus": "mod",
}
_BLOCK_PREFIX_TO_HEAD: Tuple[Tuple[str, str], ...] = (
    ("mod_", "mod"),
    ("delay_", "delay"),
    ("reverb_", "reverb"),
)


def normalize_rig_ids_for_labels(rig_ids: Dict[str, object]) -> Dict[str, object]:
    """Normalize manifest ``rig_ids`` keys to canonical classification head keys.

    Maps ``pedal`` -> ``drive``, ``chorus`` -> ``mod``, and pass3 ``block``
    entries to their corresponding head when applicable (without overwriting
    an already-present truthy canonical value).
    """
    out: Dict[str, object] = {}
    for key, value in rig_ids.items():
        if key == "block" and isinstance(value, str):
            for prefix, head in _BLOCK_PREFIX_TO_HEAD:
                if value.startswith(prefix):
                    if out.get(head) in (None, False, "", "none"):
                        out[head] = value
                    break
            continue
        canon = _LABEL_KEY_ALIASES.get(key, key)
        if canon not in out or out[canon] in (None, False, "", "none"):
            out[canon] = value
    return out


def rig_ids_to_active_mask(rig_ids: Dict[str, object]) -> np.ndarray:
    """Build a length-22 mask of trainable slots from ``rig_ids``.

    A slot is active (trainable) if its component appears in ``rig_ids`` with
    a truthy / non-None value. Handles ``pedal`` -> ``drive`` and ``mod`` ->
    ``chorus`` aliases. Slot 21 (fixed output trim) is always masked.
    """
    mask = np.zeros(train_config.NUM_SLOTS, dtype=np.float32)
    active_components = set()
    for key, value in rig_ids.items():
        if value is None or value is False or value == "":
            continue
        active_components.add(_MASK_KEY_ALIASES.get(key, key))
    # "amp" being present means the amp is active regardless of value
    if "amp" in rig_ids and rig_ids["amp"] not in (None, False, ""):
        active_components.add("amp")
    for comp in active_components:
        for slot in COMPONENT_SLOTS.get(comp, []):
            mask[slot] = 1.0
    return mask


def validate_and_log_coverage(records: List["ClipRecord"]) -> None:
    """Validate non-zero slots match active masks and log per-pass coverage."""
    by_pass: Dict[int, Dict[str, object]] = {}
    unmasked_nonzero_total = 0
    first_unmasked: Optional[Tuple[int, str, int, List[int]]] = None

    for rec in records:
        mask = rig_ids_to_active_mask(rec.rig_ids)
        norm_labels = normalize_rig_ids_for_labels(rec.rig_ids)
        stats = by_pass.setdefault(
            rec.pass_id,
            {
                "count": 0,
                "active_slots": set(),
                "amp_missing": 0,
                "amps": set(),
                "drives": set(),
                "mods": set(),
                "unmasked_nonzero": 0,
            },
        )
        stats["count"] += 1
        stats["active_slots"].update(int(s) for s in np.nonzero(mask)[0].tolist())
        amp_val = norm_labels.get("amp")
        if amp_val in (None, False, "", "none"):
            stats["amp_missing"] += 1
        else:
            stats["amps"].add(str(amp_val))
        if norm_labels.get("drive") not in (None, False, "", "none"):
            stats["drives"].add(str(norm_labels["drive"]))
        if norm_labels.get("mod") not in (None, False, "", "none"):
            stats["mods"].add(str(norm_labels["mod"]))

        bad_slots = [
            i
            for i, val in enumerate(rec.slots)
            if i != train_config.OUTPUT_TRIM_SLOT and val != 0.0 and mask[i] == 0.0
        ]
        if bad_slots:
            stats["unmasked_nonzero"] += 1
            unmasked_nonzero_total += 1
            if first_unmasked is None:
                first_unmasked = (rec.pass_id, rec.shard, rec.index, bad_slots)

    for pass_id in sorted(by_pass):
        s = by_pass[pass_id]
        slots_sorted = sorted(s["active_slots"])
        print(
            f"[data] pass{pass_id}: n={s['count']} active_slots={slots_sorted} "
            f"amp_ignored={s['amp_missing']} amps={len(s['amps'])} "
            f"drives={sorted(s['drives'])} mods={sorted(s['mods'])} "
            f"unmasked_nonzero={s['unmasked_nonzero']}",
            flush=True,
        )
    if unmasked_nonzero_total > 0 and first_unmasked is not None:
        p, sh, idx, bslots = first_unmasked
        print(
            f"[data] WARNING: {unmasked_nonzero_total} records have non-zero slots "
            f"with active_mask==0 (first: pass{p}/{sh}/{idx} slots={bslots})",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Manifest scanning
# ---------------------------------------------------------------------------
@dataclass
class ClipRecord:
    index: int
    pass_id: int
    shard: str
    wet_path: Path
    di_path: str
    rig_ids: Dict[str, object]
    slots: List[float]
    peak: float
    rms: float
    clip_frac: float


def scan_manifests(renders_dir: Path = train_config.RENDERS_DIR) -> List[ClipRecord]:
    """Walk all pass shard manifests and collect ``done`` records."""
    records: List[ClipRecord] = []
    if not renders_dir.exists():
        return records
    for pass_dir in sorted(renders_dir.glob("pass*")):
        try:
            pass_id = int(pass_dir.name.replace("pass", ""))
        except ValueError:
            continue
        for shard_dir in sorted(pass_dir.iterdir()):
            if not shard_dir.is_dir():
                continue
            manifest_path = shard_dir / "manifest.jsonl"
            if not manifest_path.exists():
                continue
            with open(manifest_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("status") != "done":
                        continue
                    wet_rel = rec.get("wet_path", "").replace("\\", "/")
                    # rendering/manifest.py writes wet_path relative to the
                    # renders root ("pass1/<shard>/wav/00000.wav"); older
                    # manifests may use a shard-relative path. Prefer a path
                    # that exists, so both layouts load.
                    wet_path = shard_dir / wet_rel
                    if not wet_path.exists():
                        wet_path = renders_dir / wet_rel
                    if not wet_path.exists():
                        wet_path = shard_dir / wet_rel
                    records.append(
                        ClipRecord(
                            index=int(rec["index"]),
                            pass_id=pass_id,
                            shard=rec.get("shard", shard_dir.name),
                            wet_path=wet_path,
                            di_path=rec.get("di_path", ""),
                            rig_ids=rec.get("rig_ids", {}),
                            slots=[float(s) for s in rec.get("slots", [0.0] * train_config.NUM_SLOTS)],
                            peak=float(rec.get("peak", 0.0)),
                            rms=float(rec.get("rms", 0.0)),
                            clip_frac=float(rec.get("clip_frac", 0.0)),
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# Audio helpers & per-process caches
# ---------------------------------------------------------------------------
_RESAMPLERS: Dict[Tuple[int, int], torchaudio.transforms.Resample] = {}
_PITCH_SHIFT_WINDOWS: Dict[int, torch.Tensor] = {}
_BACKING_CACHE: Dict[Tuple[str, Optional[int], int], Tuple[List[np.ndarray], List[float]]] = {}
_WAV_INT16_CACHE: Dict[Tuple[str, int], np.ndarray] = {}
_MAX_WAV_CACHE_ITEMS: int = 25000
_NP_RNG: Optional[np.random.Generator] = None
_NP_RNG_PID: int = -1


def _get_resampler(orig_sr: int, target_sr: int) -> torchaudio.transforms.Resample:
    """Return a cached torchaudio Resample module (avoids rebuilding sinc kernels)."""
    key = (orig_sr, target_sr)
    resampler = _RESAMPLERS.get(key)
    if resampler is None:
        resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)
        _RESAMPLERS[key] = resampler
    return resampler


def _get_hann_window(win_length: int) -> torch.Tensor:
    win = _PITCH_SHIFT_WINDOWS.get(win_length)
    if win is None:
        win = torch.hann_window(window_length=win_length)
        _PITCH_SHIFT_WINDOWS[win_length] = win
    return win


def _get_np_rng() -> np.random.Generator:
    """Return a per-process NumPy RNG, re-seeding automatically after fork."""
    global _NP_RNG, _NP_RNG_PID
    pid = os.getpid()
    if _NP_RNG is None or _NP_RNG_PID != pid:
        _NP_RNG = np.random.default_rng()
        _NP_RNG_PID = pid
    return _NP_RNG


def _fast_pitch_shift(
    waveform: np.ndarray,
    sample_rate: int,
    n_steps: float,
    bins_per_octave: int = 12,
    n_fft: int = 512,
) -> np.ndarray:
    """Pitch-shift a 1D float32 waveform using torchaudio's phase vocoder + libsoxr.

    Matches ``torchaudio.functional.pitch_shift`` (same STFT/phase vocoder and
    exact continuous ``n_steps``) while replacing uncached coprime-ratio sinc
    kernel synthesis with libsoxr HQ resampling.
    """
    if n_steps == 0.0:
        return waveform
    x_t = torch.from_numpy(waveform).unsqueeze(0)
    if _soxr is None:
        return (
            torchaudio.functional.pitch_shift(x_t, sample_rate, n_steps=n_steps)
            .squeeze(0)
            .numpy()
            .astype(np.float32, copy=False)
        )
    win = _get_hann_window(n_fft)
    ws = _stretch_waveform(x_t, n_steps, bins_per_octave, n_fft, n_fft, n_fft // 4, win)
    rate = 2.0 ** (-float(n_steps) / bins_per_octave)
    orig_freq = int(sample_rate / rate)
    if orig_freq != sample_rate:
        shifted_np = _soxr.resample(
            ws.squeeze(0).numpy(), orig_freq, sample_rate, quality="HQ"
        )
    else:
        shifted_np = ws.squeeze(0).numpy()
    shifted_t = _fix_waveform_shape(torch.from_numpy(shifted_np).unsqueeze(0), x_t.size())
    return np.ascontiguousarray(shifted_t.squeeze(0).numpy(), dtype=np.float32)


def _load_backing_bank(
    backing_dir: Path,
    clip_samples: Optional[int] = train_config.CLIP_SAMPLES,
    target_sr: int = train_config.SAMPLE_RATE,
) -> Tuple[List[np.ndarray], List[float]]:
    """Load and cache backing WAVs as mono float32 arrays at ``target_sr`` + powers.

    Reads each WAV, averages multi-channel to mono, resamples to ``target_sr``
    if needed, and pads/clips to ``clip_samples``.
    """
    key = (str(backing_dir.resolve()), clip_samples, target_sr)
    cached = _BACKING_CACHE.get(key)
    if cached is not None:
        return cached
    clips: List[np.ndarray] = []
    powers: List[float] = []
    if backing_dir.exists():
        for backing_path in sorted(backing_dir.glob("*.wav")):
            backing, sr = sf.read(str(backing_path), dtype="float32", always_2d=False)
            if backing.ndim > 1:
                backing = backing.mean(axis=1)
            backing = np.ascontiguousarray(backing, dtype=np.float32)
            if sr != target_sr:
                if _soxr is not None:
                    backing = np.ascontiguousarray(_soxr.resample(backing, sr, target_sr, quality='HQ'), dtype=np.float32)
                else:
                    resampler = _get_resampler(sr, target_sr)
                    backing = resampler(torch.from_numpy(backing)).numpy()
            if clip_samples is not None:
                if len(backing) < clip_samples:
                    padded = np.zeros(clip_samples, dtype=np.float32)
                    padded[: len(backing)] = backing
                    backing = padded
                elif len(backing) > clip_samples:
                    backing = np.ascontiguousarray(backing[:clip_samples], dtype=np.float32)
            clips.append(backing)
            powers.append(float(np.mean(backing ** 2) + 1e-12))
    result = (clips, powers)
    _BACKING_CACHE[key] = result
    return result


def load_wav_mono(path: Path, target_sr: int = train_config.SAMPLE_RATE) -> np.ndarray:
    """Load WAV as mono float32, resampling to ``target_sr`` if needed."""
    cache_key = (str(path), int(target_sr))
    cached = _WAV_INT16_CACHE.get(cache_key)
    if cached is not None:
        return cached.astype(np.float32) * (1.0 / 32768.0)
    waveform, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if sr != target_sr:
        if _soxr is not None:
            waveform = np.ascontiguousarray(_soxr.resample(waveform, sr, target_sr, quality='HQ'), dtype=np.float32)
        else:
            resampler = _get_resampler(sr, target_sr)
            waveform = resampler(torch.from_numpy(waveform)).numpy()
    if len(_WAV_INT16_CACHE) < _MAX_WAV_CACHE_ITEMS:
        clipped = np.clip(waveform * 32768.0, -32768.0, 32767.0).astype(np.int16)
        _WAV_INT16_CACHE[cache_key] = clipped
    return waveform


def _is_readable_wav(path: Path) -> bool:
    """True if the WAV header and first chunk are readable by libsndfile."""
    try:
        with sf.SoundFile(str(path)) as f:
            if f.frames <= 0:
                return False
            f.read(4096, dtype="float32", always_2d=False)
        return True
    except Exception:
        return False


def pad_or_clip(waveform: np.ndarray, n_samples: int) -> np.ndarray:
    """Pad with zeros or clip to exactly ``n_samples``."""
    if len(waveform) >= n_samples:
        return waveform[:n_samples].copy()
    out = np.zeros(n_samples, dtype=np.float32)
    out[: len(waveform)] = waveform
    return out


def apply_gain(waveform: np.ndarray, gain_db: float, rng: random.Random) -> np.ndarray:
    """Apply random gain jitter within ±``gain_db`` dB."""
    g = rng.uniform(-gain_db, gain_db)
    gain = np.float32(10.0 ** (g / 20.0))
    return waveform * gain


def apply_noise(waveform: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    """Add white noise at ``snr_db`` dB SNR."""
    signal_power = float(np.mean(waveform ** 2) + 1e-12)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_std = np.float32(np.sqrt(noise_power))
    noise = _get_np_rng().standard_normal(waveform.shape, dtype=np.float32) * noise_std
    return waveform + noise


def apply_time_shift(waveform: np.ndarray, max_ms: float, sr: int, rng: random.Random) -> np.ndarray:
    """Circular shift by up to ±``max_ms`` ms."""
    max_shift = int(sr * max_ms / 1000.0)
    shift = rng.randint(-max_shift, max_shift)
    if shift == 0:
        return waveform
    return np.roll(waveform, shift)


def _mix_with_backing_bank(
    guitar: np.ndarray,
    clips: List[np.ndarray],
    powers: List[float],
    snr_db: float,
    rng: random.Random,
) -> np.ndarray:
    """Mix guitar with a random preloaded backing track at ``snr_db`` dB SNR."""
    if not clips:
        return guitar
    idx = rng.randrange(len(clips))
    backing = clips[idx]
    if len(backing) != len(guitar):
        if len(backing) < len(guitar):
            backing = np.pad(backing, (0, len(guitar) - len(backing)))
        else:
            backing = backing[: len(guitar)]
        backing_power = float(np.mean(backing ** 2) + 1e-12)
    else:
        backing_power = powers[idx]
    guitar_power = float(np.mean(guitar ** 2) + 1e-12)
    scale = np.float32(np.sqrt(guitar_power / (backing_power * (10.0 ** (snr_db / 10.0)))))
    return guitar + backing * scale


def mix_with_backing(
    guitar: np.ndarray, backing_dir: Path, snr_db: float, rng: random.Random
) -> np.ndarray:
    """Mix guitar with a random backing track at ``snr_db`` dB SNR."""
    clips, powers = _load_backing_bank(backing_dir, clip_samples=train_config.CLIP_SAMPLES)
    return _mix_with_backing_bank(guitar, clips, powers, snr_db, rng)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MERTDataset(Dataset):
    """PyTorch Dataset for dual-stream MERT training.

    Each sample returns:
        audio_a: (T,) float32  -- Stream A full mix
        audio_b: (T,) float32  -- Stream B guitar stem proxy
        rig_labels: dict[str, Tensor]  -- class indices per rig head
        slots: (24,) float32  -- target knob vector
        active_mask: (24,) float32  -- 1.0 for trainable slots
    """

    def __init__(
        self,
        records: List[ClipRecord],
        rng: Optional[random.Random] = None,
        augment: bool = True,
        backing_dir: Optional[Path] = None,
        roformer_dir: Optional[Path] = None,
        roformer_prob: float = 0.5,
    ):
        # Compact storage to avoid forked-worker copy-on-write bloat:
        # parallel numpy arrays / flat lists instead of a list of dataclass
        # objects holding dicts of strings.
        self.wet_paths = [str(r.wet_path) for r in records]
        self.roformer_dir = roformer_dir
        self.roformer_prob = float(roformer_prob)
        self.pass_ids = np.asarray([r.pass_id for r in records], dtype=np.int32)
        self.shards = [r.shard for r in records]
        self.indices = np.asarray([r.index for r in records], dtype=np.int32)
        self.slots_arr = np.asarray([r.slots for r in records], dtype=np.float32)
        # Store rig ids as a compact list of (key,value) tuple pairs.
        self.rig_ids_list = [tuple(sorted((k, v) for k, v in r.rig_ids.items())) for r in records]
        self.rng = rng or random.Random(train_config.DataConfig.seed)
        self.augment = augment
        self.backing_dir = backing_dir or train_config.BACKING_DIR
        self.label_maps = train_config.rig_label_maps()

        # Precompute rig labels and active masks once to avoid per-item dict work.
        self._components = ("amp", "drive", "mod", "delay", "reverb")
        self._rig_labels_arr = np.empty((len(records), len(self._components)), dtype=np.int64)
        self._active_masks_arr = np.empty((len(records), train_config.NUM_SLOTS), dtype=np.float32)
        for i, rec in enumerate(records):
            norm_ids = normalize_rig_ids_for_labels(rec.rig_ids)
            for j, comp in enumerate(self._components):
                self._rig_labels_arr[i, j] = self._rig_label(comp, norm_ids.get(comp, None))
            self._active_masks_arr[i] = rig_ids_to_active_mask(rec.rig_ids)

        # Preload backing tracks once (shared copy-on-write across forked workers).
        self._backing_clips: List[np.ndarray] = []
        self._backing_powers: List[float] = []
        if self.augment and self.backing_dir.exists():
            self._backing_clips, self._backing_powers = _load_backing_bank(
                self.backing_dir, clip_samples=train_config.CLIP_SAMPLES
            )
        self._roformer_mix_paths: List[Optional[str]] = [None] * len(records)
        self._roformer_stem_paths: List[Optional[str]] = [None] * len(records)
        if self.roformer_dir is not None and self.roformer_dir.exists():
            hits = 0
            for i, rec in enumerate(records):
                sdir = self.roformer_dir / f"pass{rec.pass_id}" / rec.shard
                mix_p = sdir / f"{rec.index:05d}_mix.wav"
                stem_p = sdir / f"{rec.index:05d}_stem.wav"
                if mix_p.exists() and stem_p.exists():
                    self._roformer_mix_paths[i] = str(mix_p)
                    self._roformer_stem_paths[i] = str(stem_p)
                    hits += 1
            print(f"[data] roformer pairs matched: {hits}/{len(records)} (prob={self.roformer_prob})", flush=True)

    def __len__(self) -> int:
        return len(self.wet_paths)

    def _augment_audio(self, waveform: np.ndarray) -> np.ndarray:
        if not self.augment:
            return waveform
        x = apply_gain(waveform, train_config.GAIN_JITTER_DB, self.rng)
        if self.rng.random() < train_config.PITCH_SHIFT_P:
            try:
                semitones = self.rng.uniform(
                    -train_config.PITCH_SHIFT_SEMITONES,
                    train_config.PITCH_SHIFT_SEMITONES,
                )
                x = _fast_pitch_shift(x, train_config.SAMPLE_RATE, semitones)
            except Exception:
                pass
        x = apply_time_shift(x, train_config.TIME_SHIFT_MS, train_config.SAMPLE_RATE, self.rng)
        snr = self.rng.uniform(*train_config.NOISE_SNR_DB)
        x = apply_noise(x, snr, self.rng)
        return x

    def _rig_ids(self, idx: int) -> Dict[str, object]:
        return dict(self.rig_ids_list[idx])

    def _rig_label(self, component: str, value: object) -> int:
        """Map a rig component value to its class index.

        Components without a ``__none__`` class (notably ``amp``) return
        ``train_config.IGNORE_INDEX`` when absent so they are excluded from
        cross-entropy loss instead of poisoning class 0.
        """
        label_map = self.label_maps.get(component, {})
        has_none = train_config.NONE_LABEL in label_map
        fallback_idx = label_map[train_config.NONE_LABEL] if has_none else train_config.IGNORE_INDEX
        if value is None or value is False or value == "" or value == "none":
            return fallback_idx
        return label_map.get(str(value), fallback_idx)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        wet_path = Path(self.wet_paths[idx])
        rf_mix = self._roformer_mix_paths[idx]
        rf_stem = self._roformer_stem_paths[idx]
        use_roformer = (
            rf_mix is not None
            and rf_stem is not None
            and (self.roformer_prob >= 1.0 or self.rng.random() < self.roformer_prob)
        )

        if use_roformer:
            audio_a = pad_or_clip(load_wav_mono(Path(rf_mix), train_config.SAMPLE_RATE), train_config.CLIP_SAMPLES)
            audio_b = pad_or_clip(load_wav_mono(Path(rf_stem), train_config.SAMPLE_RATE), train_config.CLIP_SAMPLES)
            audio_a = self._augment_audio(audio_a)
            audio_b = self._augment_audio(audio_b)
        else:
            # Load wet guitar render (lazy, never cached)
            guitar = load_wav_mono(wet_path, train_config.SAMPLE_RATE)
            guitar = pad_or_clip(guitar, train_config.CLIP_SAMPLES)

            # Stream A: full mix = guitar + optional backing at random SNR
            audio_a = guitar
            if self.augment and self._backing_clips:
                snr = self.rng.uniform(*train_config.MIX_SNR_DB)
                audio_a = _mix_with_backing_bank(
                    guitar, self._backing_clips, self._backing_powers, snr, self.rng
                )
            audio_a = self._augment_audio(audio_a)

            # Stream B: guitar stem proxy (clean), with p degradation = full mix
            if self.augment and self.rng.random() < train_config.STEM_DEGRADATION_P:
                audio_b = audio_a.copy()
            else:
                audio_b = guitar if self.augment else guitar.copy()
            audio_b = self._augment_audio(audio_b)

        # Rig labels (precomputed)
        label_row = self._rig_labels_arr[idx]
        rig_labels = {
            comp: torch.tensor(int(label_row[j]), dtype=torch.long)
            for j, comp in enumerate(self._components)
        }

        # Slots + active mask
        slots = self.slots_arr[idx]
        if slots.shape[0] != train_config.NUM_SLOTS:
            raise ValueError(
                f"record has {slots.shape[0]} slots, "
                f"expected {train_config.NUM_SLOTS}"
            )

        return {
            "audio_a": torch.from_numpy(audio_a),
            "audio_b": torch.from_numpy(audio_b),
            "rig_labels": rig_labels,
            "slots": torch.from_numpy(slots.copy()),
            "active_mask": torch.from_numpy(self._active_masks_arr[idx].copy()),
            "pass_id": int(self.pass_ids[idx]),
            "shard": self.shards[idx],
            "index": int(self.indices[idx]),
        }


def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Collate a list of samples into a batch."""
    audio_a = torch.stack([b["audio_a"] for b in batch])
    audio_b = torch.stack([b["audio_b"] for b in batch])
    slots = torch.stack([b["slots"] for b in batch])
    active_mask = torch.stack([b["active_mask"] for b in batch])

    rig_labels: Dict[str, torch.Tensor] = {}
    for key in batch[0]["rig_labels"]:
        rig_labels[key] = torch.stack([b["rig_labels"][key] for b in batch])

    return {
        "audio_a": audio_a,
        "audio_b": audio_b,
        "rig_labels": rig_labels,
        "slots": slots,
        "active_mask": active_mask,
        "indices": [(b["pass_id"], b["shard"], b["index"]) for b in batch],
    }


def _worker_init_fn(worker_id: int) -> None:
    """Give each forked DataLoader worker independent Python and NumPy RNG states."""
    global _NP_RNG, _NP_RNG_PID
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    _NP_RNG = np.random.default_rng(worker_seed)
    _NP_RNG_PID = os.getpid()
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        ds = getattr(worker_info.dataset, "dataset", worker_info.dataset)
        if hasattr(ds, "rng"):
            ds.rng = random.Random(worker_seed)


def make_dataloaders(
    renders_dir: Path = train_config.RENDERS_DIR,
    backing_dir: Path = train_config.BACKING_DIR,
    split: Tuple[float, float, float] = train_config.TRAIN_VAL_TEST_SPLIT,
    batch_size: int = train_config.DataConfig.batch_size,
    num_workers: int = train_config.DataConfig.num_workers,
    seed: int = train_config.DataConfig.seed,
    roformer_dir: Optional[Path] = None,
    roformer_prob: float = 0.5,
    roformer_val_prob: float = 1.0,
):
    """Build train / val / test dataloaders with a stratified split."""
    from torch.utils.data import DataLoader, Subset, random_split

    records = scan_manifests(renders_dir)
    if not records:
        raise RuntimeError(f"No done records found under {renders_dir}")

    missing = [r for r in records if not r.wet_path.exists()]
    if missing:
        print(
            f"[data] skipping {len(missing)} done records with missing audio "
            f"(first: {missing[0].wet_path})",
            flush=True,
        )
        records = [r for r in records if r.wet_path.exists()]

    corrupt_sidecar = Path(__file__).resolve().parent / "corrupt_wavs.json"
    corrupt_keys = set()
    if corrupt_sidecar.exists():
        try:
            payload = json.loads(corrupt_sidecar.read_text(encoding="utf-8"))
            for rec in payload.get("records", []):
                corrupt_keys.add((int(rec["pass_id"]), str(rec["shard"]), int(rec["index"])))
        except Exception:
            corrupt_keys = set()

    use_scan_sidecar = False
    if corrupt_keys:
        skipped_records = [r for r in records if (r.pass_id, r.shard, r.index) in corrupt_keys]
        records = [r for r in records if (r.pass_id, r.shard, r.index) not in corrupt_keys]
        print(
            f"[data] skipping {len(skipped_records)} done records listed in scan-verified "
            f"corrupt_wavs.json (data untouched)",
            flush=True,
        )
        for r in skipped_records[:10]:
            print(f"[data]   unreadable: {r.wet_path}", flush=True)
        if len(skipped_records) > 10:
            print(f"[data]   ... and {len(skipped_records) - 10} more", flush=True)
        use_scan_sidecar = True

    if not use_scan_sidecar:
        readable_records = []
        unreadable_records = []
        for r in records:
            if _is_readable_wav(r.wet_path):
                readable_records.append(r)
            else:
                unreadable_records.append(r)
        if unreadable_records:
            print(
                f"[data] skipping {len(unreadable_records)} done records with unreadable audio "
                f"(data untouched)",
                flush=True,
            )
            for r in unreadable_records[:10]:
                print(f"[data]   unreadable: {r.wet_path}", flush=True)
            if len(unreadable_records) > 10:
                print(f"[data]   ... and {len(unreadable_records) - 10} more", flush=True)
            records = readable_records

    bad_slots = [r for r in records if len(r.slots) != train_config.NUM_SLOTS]
    if bad_slots:
        r = bad_slots[0]
        raise RuntimeError(
            f"{len(bad_slots)} records have {len(r.slots)} slots but config.NUM_SLOTS="
            f"{train_config.NUM_SLOTS} (first: pass{r.pass_id}/{r.shard}/{r.index}); "
            "regenerate renders with the 22-slot format or update training/config.py"
        )

    validate_and_log_coverage(records)

    rng = random.Random(seed)
    # Stratify by amp for a balanced split
    by_amp: Dict[str, List[int]] = {}
    for i, rec in enumerate(records):
        amp = rec.rig_ids.get("amp", "unknown")
        by_amp.setdefault(amp, []).append(i)

    train_idx, val_idx, test_idx = [], [], []
    train_frac, val_frac, _ = split
    for amp, idxs in by_amp.items():
        rng.shuffle(idxs)
        n_train = max(1, int(len(idxs) * train_frac))
        n_val = max(1, int(len(idxs) * val_frac))
        train_idx.extend(idxs[:n_train])
        val_idx.extend(idxs[n_train : n_train + n_val])
        test_idx.extend(idxs[n_train + n_val :])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    train_ds = MERTDataset([records[i] for i in train_idx], rng=rng, augment=True, backing_dir=backing_dir, roformer_dir=roformer_dir, roformer_prob=roformer_prob)
    val_ds = MERTDataset([records[i] for i in val_idx], rng=rng, augment=False, backing_dir=backing_dir, roformer_dir=roformer_dir, roformer_prob=roformer_val_prob)
    test_ds = MERTDataset([records[i] for i in test_idx], rng=rng, augment=False, backing_dir=backing_dir, roformer_dir=roformer_dir, roformer_prob=roformer_val_prob)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=train_config.DataConfig.pin_memory,
        prefetch_factor=train_config.DataConfig.prefetch_factor if num_workers > 0 else None,
        persistent_workers=train_config.DataConfig.persistent_workers and num_workers > 0,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=train_config.DataConfig.pin_memory,
        prefetch_factor=train_config.DataConfig.prefetch_factor if num_workers > 0 else None,
        persistent_workers=False,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=train_config.DataConfig.pin_memory,
        prefetch_factor=train_config.DataConfig.prefetch_factor if num_workers > 0 else None,
        persistent_workers=False,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader
