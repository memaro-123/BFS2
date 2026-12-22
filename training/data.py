"""Dataset and dataloader for Stage 1 Dual-Stream MERT training.

Reads rendered clips + manifests from ``renders_v52/pass{1-4}/{shard}/``,
builds (Stream A full mix, Stream B guitar stem) audio pairs, and returns
rig labels + 24-slot knob targets with an active-slot mask.

Stream A = wet guitar render optionally remixed with a backing track
(blueprint: guitar-to-mix SNR -3 to +6 dB).
Stream B = wet guitar alone as a clean-stem proxy, with p=0.2 "degradation"
where the full mix is fed instead (robustness to RoFormer separation artifacts).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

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
    11: "amp",
    12: "amp",
    13: "amp",
    14: "chorus",
    15: "chorus",
    16: "chorus",
    17: "delay",
    18: "delay",
    19: "delay",
    20: "reverb",
    21: "reverb",
    22: "reverb",
    # Slot 23 (output trim) is fixed 0.5 at inference -> not trained
}

COMPONENT_SLOTS: Dict[str, List[int]] = {}
for _slot, _comp in SLOT_TO_COMPONENT.items():
    COMPONENT_SLOTS.setdefault(_comp, []).append(_slot)


def rig_ids_to_active_mask(rig_ids: Dict[str, object]) -> np.ndarray:
    """Build a length-24 bool mask of trainable slots from ``rig_ids``.

    A slot is active (trainable) if its component appears in ``rig_ids`` with
    a truthy / non-None value. Slot 23 (fixed output trim) is always masked.
    """
    mask = np.zeros(train_config.NUM_SLOTS, dtype=np.float32)
    active_components = set()
    for key, value in rig_ids.items():
        if value is None or value is False or value == "":
            continue
        active_components.add(key)
    # "amp" being present means the amp is active regardless of value
    if "amp" in rig_ids:
        active_components.add("amp")
    for comp in active_components:
        for slot in COMPONENT_SLOTS.get(comp, []):
            mask[slot] = 1.0
    return mask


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
                    wet_rel = rec.get("wet_path", "")
                    wet_path = shard_dir / wet_rel.replace("\\", "/")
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
# Audio helpers
# ---------------------------------------------------------------------------
def load_wav_mono(path: Path, target_sr: int = train_config.SAMPLE_RATE) -> np.ndarray:
    """Load WAV as mono float32, resampling to ``target_sr`` if needed."""
    import torchaudio

    waveform, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = waveform.astype(np.float32)
    if sr != target_sr:
        waveform = (
            torchaudio.functional.resample(
                torch.from_numpy(waveform), orig_freq=sr, new_freq=target_sr
            )
            .numpy()
            .astype(np.float32)
        )
    return waveform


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
    return (waveform * (10.0 ** (g / 20.0))).astype(np.float32)


def apply_noise(waveform: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    """Add white noise at ``snr_db`` dB SNR."""
    signal_power = np.mean(waveform ** 2) + 1e-12
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.gauss(0.0, 1.0, size=waveform.shape).astype(np.float32) * np.sqrt(noise_power)
    return (waveform + noise).astype(np.float32)


def apply_time_shift(waveform: np.ndarray, max_ms: float, sr: int, rng: random.Random) -> np.ndarray:
    """Circular shift by up to ±``max_ms`` ms."""
    max_shift = int(sr * max_ms / 1000.0)
    shift = rng.randint(-max_shift, max_shift)
    if shift == 0:
        return waveform
    return np.roll(waveform, shift).astype(np.float32)


def mix_with_backing(
    guitar: np.ndarray, backing_dir: Path, snr_db: float, rng: random.Random
) -> np.ndarray:
    """Mix guitar with a random backing track at ``snr_db`` dB SNR."""
    backing_files = sorted(backing_dir.glob("*.wav")) if backing_dir.exists() else []
    if not backing_files:
        return guitar
    backing_path = rng.choice(backing_files)
    backing, _ = sf.read(str(backing_path), dtype="float32", always_2d=False)
    if backing.ndim > 1:
        backing = backing.mean(axis=1)
    backing = backing.astype(np.float32)
    # Pad/clip backing to match guitar length
    if len(backing) < len(guitar):
        backing = np.pad(backing, (0, len(guitar) - len(backing)))
    backing = backing[: len(guitar)]
    guitar_power = np.mean(guitar ** 2) + 1e-12
    backing_power = np.mean(backing ** 2) + 1e-12
    scale = np.sqrt(guitar_power / (backing_power * (10.0 ** (snr_db / 10.0))))
    mix = guitar + backing * scale
    return mix.astype(np.float32)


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
    ):
        self.records = records
        self.rng = rng or random.Random(train_config.DataConfig.seed)
        self.augment = augment
        self.backing_dir = backing_dir or train_config.BACKING_DIR
        self.label_maps = train_config.rig_label_maps()

    def __len__(self) -> int:
        return len(self.records)

    def _rig_label(self, component: str, value: object) -> int:
        """Map a rig component value to its class index."""
        label_map = self.label_maps.get(component, {})
        none_idx = label_map.get("__none__", 0)
        if value is None or value is False or value == "" or value == "none":
            return none_idx
        return label_map.get(str(value), none_idx)

    def _augment_audio(self, waveform: np.ndarray) -> np.ndarray:
        if not self.augment:
            return waveform
        x = waveform.copy()
        x = apply_gain(x, train_config.GAIN_JITTER_DB, self.rng)
        if self.rng.random() < train_config.PITCH_SHIFT_P:
            # Pitch shift via torchaudio (kept simple: skip if unavailable)
            try:
                import torchaudio

                semitones = self.rng.uniform(
                    -train_config.PITCH_SHIFT_SEMITONES,
                    train_config.PITCH_SHIFT_SEMITONES,
                )
                x_t = torch.from_numpy(x).unsqueeze(0)
                x_t = torchaudio.functional.pitch_shift(
                    x_t, train_config.SAMPLE_RATE, n_steps=semitones
                )
                x = x_t.squeeze(0).numpy().astype(np.float32)
            except Exception:
                pass
        x = apply_time_shift(x, train_config.TIME_SHIFT_MS, train_config.SAMPLE_RATE, self.rng)
        snr = self.rng.uniform(*train_config.NOISE_SNR_DB)
        x = apply_noise(x, snr, self.rng)
        return x

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]

        # Load wet guitar render
        guitar = load_wav_mono(rec.wet_path, train_config.SAMPLE_RATE)
        guitar = pad_or_clip(guitar, train_config.CLIP_SAMPLES)

        # Stream A: full mix = guitar + optional backing at random SNR
        audio_a = guitar
        if self.augment and self.backing_dir.exists():
            snr = self.rng.uniform(*train_config.MIX_SNR_DB)
            audio_a = mix_with_backing(guitar, self.backing_dir, snr, self.rng)
        audio_a = self._augment_audio(audio_a)

        # Stream B: guitar stem proxy (clean), with p degradation = full mix
        if self.augment and self.rng.random() < train_config.STEM_DEGRADATION_P:
            audio_b = audio_a.copy()
        else:
            audio_b = guitar.copy()
        audio_b = self._augment_audio(audio_b)

        # Rig labels
        rig_labels = {}
        for component in ("amp", "drive", "mod", "delay", "reverb"):
            value = rec.rig_ids.get(component, None)
            rig_labels[component] = self._rig_label(component, value)

        # Slots + active mask
        slots = np.array(rec.slots, dtype=np.float32)
        if len(slots) != train_config.NUM_SLOTS:
            slots = np.pad(slots, (0, train_config.NUM_SLOTS - len(slots)))[: train_config.NUM_SLOTS]
        active_mask = rig_ids_to_active_mask(rec.rig_ids)

        return {
            "audio_a": torch.from_numpy(audio_a.astype(np.float32)),
            "audio_b": torch.from_numpy(audio_b.astype(np.float32)),
            "rig_labels": {k: torch.tensor(v, dtype=torch.long) for k, v in rig_labels.items()},
            "slots": torch.from_numpy(slots),
            "active_mask": torch.from_numpy(active_mask),
            "pass_id": rec.pass_id,
            "shard": rec.shard,
            "index": rec.index,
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


def make_dataloaders(
    renders_dir: Path = train_config.RENDERS_DIR,
    backing_dir: Path = train_config.BACKING_DIR,
    split: Tuple[float, float, float] = train_config.TRAIN_VAL_TEST_SPLIT,
    batch_size: int = train_config.DataConfig.batch_size,
    num_workers: int = train_config.DataConfig.num_workers,
    seed: int = train_config.DataConfig.seed,
):
    """Build train / val / test dataloaders with a stratified split."""
    from torch.utils.data import DataLoader, Subset, random_split

    records = scan_manifests(renders_dir)
    if not records:
        raise RuntimeError(f"No done records found under {renders_dir}")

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

    train_ds = MERTDataset([records[i] for i in train_idx], rng=rng, augment=True, backing_dir=backing_dir)
    val_ds = MERTDataset([records[i] for i in val_idx], rng=rng, augment=False, backing_dir=backing_dir)
    test_ds = MERTDataset([records[i] for i in test_idx], rng=rng, augment=False, backing_dir=backing_dir)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=train_config.DataConfig.pin_memory,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=train_config.DataConfig.pin_memory,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=train_config.DataConfig.pin_memory,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader
