"""Stage 1 MERT training hyperparameters and constants.

Values match PROJECT_BLUEPRINT v6.0 §6 (Stage 1 Training) and are tuned for a
6 GB VRAM laptop. Edit here, not in the training loop.
"""

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RENDERS_DIR = Path.home() / "datasets" / "bfs2" / "renders_v52"
DATASET_DIR = Path.home() / "datasets" / "bfs2" / "dataset_ready"
DI_DIR = DATASET_DIR / "di_clips"
BACKING_DIR = DATASET_DIR / "backing_tracks"
CHECKPOINT_DIR = ROOT / "training" / "checkpoints"
LOG_DIR = ROOT / "training" / "logs"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
BACKBONE = "m-a-p/MERT-v1-95M"
SAMPLE_RATE = 16000          # MERT native rate (resample from 44.1kHz)
CLIP_SECONDS = 5.0           # Matches rendered 5.0s clips (blueprint v6.0)
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)  # 80000
NUM_SLOTS = 22
OUTPUT_TRIM_SLOT = 21            # fixed 0.5 at inference -> not trained
SLOT23_VALUE = 0.5               # renamed legacy name; value of slot 21
SLOT21_VALUE = 0.5

# Head dims
CLASSIFIER_DIM = 256
REGRESSOR_DIM = 256
CONTRASTIVE_DIM = 128

# Frozen backbone: bottom ~70% of encoder layers frozen, top ~30% + heads trainable
FROZEN_LAYERS_RATIO = 0.70

# ---------------------------------------------------------------------------
# Rig / device label maps (from rendering/config.py canonical sets)
# ---------------------------------------------------------------------------
AMPS = ["clean_blackface", "crunch_lead800", "highgain_treadplate", "metal_satan"]
PEDALS = ["od_ts9", "od_klon_bd", "dist_ds1", "dist_metal", "fuzz_muff"]
MODS = ["mod_chorus"]
DELAYS = ["delay_digital", "delay_tape"]
REVERBS = ["reverb_plate", "reverb_hall"]

NONE_LABEL = "__none__"


def rig_label_maps():
    """Return dict mapping rig component -> {label: idx} including NONE."""
    return {
        "amp": {a: i for i, a in enumerate(AMPS)},
        "drive": {NONE_LABEL: 0, **{p: i + 1 for i, p in enumerate(PEDALS)}},
        "mod": {NONE_LABEL: 0, **{m: i + 1 for i, m in enumerate(MODS)}},
        "delay": {NONE_LABEL: 0, **{d: i + 1 for i, d in enumerate(DELAYS)}},
        "reverb": {NONE_LABEL: 0, **{r: i + 1 for i, r in enumerate(REVERBS)}},
    }


def num_classes_per_head():
    maps = rig_label_maps()
    return {k: len(v) for k, v in maps.items()}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
TRAIN_VAL_TEST_SPLIT = (0.80, 0.10, 0.10)
STRATIFY_BY_RIG = True

DI_CATEGORIES = ["chugs", "chords", "lead", "synth_sweeps"]

# Augmentation probabilities / ranges
GAIN_JITTER_DB = 3.0
TIME_SHIFT_MS = 100.0
NOISE_SNR_DB = (40.0, 30.0)      # noise added at -40 to -30 dB SNR
PITCH_SHIFT_SEMITONES = 2.0
PITCH_SHIFT_P = 0.3
SPEED_PERTURB_RANGE = (0.95, 1.05)
SPEED_PERTURB_P = 0.3
MIX_SNR_DB = (-3.0, 6.0)         # Stream A guitar:backing SNR
STEM_DEGRADATION_P = 0.2         # feed raw mix as Stream B sometimes


@dataclass
class DataConfig:
    batch_size: int = 1
    gradient_accumulation: int = 8          # effective batch ~8
    num_workers: int = 2
    pin_memory: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = True
    seed: int = 52


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
LEARNING_RATE_HEADS = 1e-4
LEARNING_RATE_BACKBONE = 1e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5
LR_SCHEDULER = "cosine"
WARMUP_FRAC = 0.05
MIXED_PRECISION = "fp16"
GRADIENT_CHECKPOINTING = True

# Loss weights
W_CE = 1.0
W_REG = 20.0
W_CON = 1.0
HUBER_DELTA = 0.1
INFO_NCE_TEMP = 0.07
LABEL_SMOOTHING = 0.1
IGNORE_INDEX = -100

# Validation acceptance
TOP3_RECALL_TARGET = 0.85
KNOB_MAE_TARGET = 0.10
