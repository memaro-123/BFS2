"""Blueprint v5.2 constants: devices, bounds, pass targets, Pass 4 templates."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset_ready"
DI_ROOT = DATASET_DIR / "di_clips"
TEMPLATES_DIR = DATASET_DIR / "templates_v52"
STATES_DIR = DATASET_DIR / "reamp_presets" / "states"
CATALOG_PATH = DATASET_DIR / "bias_schema_catalog.json"
RENDERS_DIR = ROOT / "renders_v52"
STOP_FILE = RENDERS_DIR / "STOP"
SUPERVISOR_PID = RENDERS_DIR / "supervisor.pid"
SUPERVISOR_LOG = RENDERS_DIR / "supervisor.log"

VST3_PATH = r"C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3"
SAMPLE_RATE = 44100
GAIN_DB = -12.0
BUFFER_SIZE = 512
WAV_SUBTYPE = "PCM_16"
DEFAULT_SEED = 52
SLOT23_VALUE = 0.5

AMPS = ["clean_blackface", "crunch_lead800", "highgain_treadplate", "metal_satan"]
HIGHGAIN_AMPS = {"highgain_treadplate", "metal_satan"}

PEDALS = {
    "od_ts9": "FX2.TS9",
    "od_klon_bd": "FX2.KlonCentaur",
    # Boss DS-1. Formerly mislabeled as the RAT: FX2.DsOne is NOT the ProCo
    # RAT. The RAT model ("Mouse") is a BiasDistortion variant and is not
    # captured by the verification bank; do not use DS-1 indices for it.
    "dist_ds1": "FX2.DsOne",
    # FX2.Distortion is the DistortionX model (7 params, see verified map).
    "dist_metal": "FX2.Distortion",
    "fuzz_muff": "FX2.HarmonixBigMuff",
}

ANALYTICAL = {
    "gate_noise": "FX2.NoiseGate",
    "comp_studio": "FX2.LA2A",
    # Verified device in preset 12 is the FX2.EQ4 *module* (4-band). The
    # renderer still drives the globalSettings 4-band EQ (preset.py
    # build_pass3/build_pass4), whose values are plain 0..1 band levels --
    # do NOT feed EQ4 dB-scaled values into it. EQ4's own knob->pN map and
    # +/-15 dB scaling live in VERIFIED_PARAM_MAP below.
    "eq_param": "FX2.EQ4",
    "mod_chorus": "FX2.ChorusStereo",
    "delay_digital": "FX2.Delay",
    "delay_tape": "FX2.Echoplex",
    "reverb_plate": "FX2.DigitalReverb",
    "reverb_hall": "FX2.AmbientReverb",
}
PASS3_BLOCKS = list(ANALYTICAL.keys())
PASS3_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
# gate: only threshold is sampled in bulk (sens/release/mode stay default).
# comp_studio: p0 is unmapped (Gate1-verified no audio effect) and p3 mode is
# inaudible at the catalog-default gain/peak-reduction the Pass-3 builder
# leaves in place -- sampling either only produces duplicate renders.
PASS3_KNOBS_OVERRIDE = {"gate_noise": [0], "comp_studio": [1, 2],
                       # bpm_sync knobs excluded from sweeps: renderings
                       # always run bpm_sync OFF (forced in preset.py).
                       "delay_digital": [0, 1, 2, 3], "delay_tape": [0, 1, 2, 3, 4, 5, 6]}

PASS_TARGETS = {1: 2500, 2: 1500, 3: 25, 4: 2500}
PASS_SHARDS = {
    1: AMPS,
    2: list(PEDALS.keys()),
    3: PASS3_BLOCKS,
    4: AMPS,
}

BOUNDS = {
    0: (0.35, 0.70),
    1: (0.20, 0.65),
    2: (0.25, 0.85),
    3: (0.30, 0.80),
    4: (0.45, 0.85),
    6: (0.25, 0.75),
    7: (0.20, 0.80),
    8: (0.30, 0.80),
    9: (0.25, 0.75),
    10: (0.40, 0.75),
    11: (0.30, 0.70),
    13: (0.20, 0.80),
    14: (0.15, 0.65),
    15: (0.15, 0.60),
    16: (0.10, 0.40),
    17: (0.15, 0.75),
    18: (0.10, 0.50),
    19: (0.05, 0.35),
    20: (0.15, 0.65),
    21: (0.30, 0.75),
    22: (0.05, 0.40),
}
AMP_GAIN_BOUNDS = {
    "clean_blackface": (0.15, 0.55),
    "crunch_lead800": (0.35, 0.85),
    "highgain_treadplate": (0.45, 0.85),
    "metal_satan": (0.40, 0.80),
}
BASS_BOUNDS_METAL_SATAN = (0.25, 0.55)
BOOST_DRIVE_BOUNDS = {2: (0.00, 0.25), 3: (0.30, 0.80), 4: (0.55, 0.95)}
DELAY_MIX_CAP_HIGHGAIN = 0.25
REVERB_MIX_CAP_HIGHGAIN = 0.20

AMP_PANEL_PARAMS = {5: 0, 6: 1, 7: 2, 8: 3, 9: 4, 10: 5}
# Embedded (panelData) sources the sigPath AmpHead params mirror on load.
# Verified on presets 01-04 + 18: gain=preamp p13 (note: gain tapers hard --
# UI "1" stores ~0.0-0.01), bass/mid/treble=tonestack p1/p2/p3,
# presence=poweramp p13, master=poweramp p2.
EMBEDDED_AMP_PANEL = {
    "gain": ("bias.preamp", 13),
    "bass": ("bias.tonestack", 1),
    "middle": ("bias.tonestack", 2),
    "treble": ("bias.tonestack", 3),
    "presence": ("bias.poweramp", 13),
    "master": ("bias.poweramp", 2),
}
SLOT11_EMBEDDED = ("bias.poweramp", (6, 7))
SLOT12_EMBEDDED = ("bias.preamp", 22)
# Slot 13: cab mic position -> cab sigPath param 7. VERIFIED by user export
# (presets 01/02/18 store exactly 0.1/0.9/0.1; presets 03/04 store the
# script-era 0.75/0.5 despite a 0.1 ground reading -- flagged in
# VERIFIED_MAPPINGS.md, p7 assignment itself is not in doubt)
# pair (micleft/micrigh differ ONLY in sigPath cab p7 0->1; see
# rigs_from_user/DIFF_REPORT.md). p7 is a symmetric axis: v and 1-v are
# bit-identical audio, center != edges. Former guess p9 (mic distance-ish,
# continuous) is a different param - do not revert. Embedded bias.cab2 copies
# are ignored by the loader; sigPath cab params govern audio.
SLOT13_CAB_PARAM = 7
DRIVE_PARAM_IDS = (0, 1, 2)
CHORUS_PARAM_IDS = (0, 1, 2)
DELAY_PARAM_IDS = (0, 1, 2)
REVERB_PARAM_IDS = (0, 1, 2)
# Verified 2026-12-10 against the Verify_Mappings bank (presets 01-20 with
# ground-truth UI readings). Full table: VERIFIED_MAPPINGS.md. Knob name ->
# sigPath param id (pN) per device.
VERIFIED_PARAM_MAP = {
    # --- drive pedals (preset 05-09) ---
    "FX2.TS9": {"drive": 0, "tone": 1, "level": 2},
    "FX2.KlonCentaur": {"gain": 0, "treble": 1, "output": 2},
    # DS-1 (preset 07): ground order tone/output/gain fits p1/p0/p2 by value.
    "FX2.DsOne": {"output": 0, "tone": 1, "gain": 2},
    # DistortionX (preset 08): mid_freq 819.8 Hz -> p2 (log freq scale);
    # boost is int switch p6 (ON=1); vol=10/10 -> p4=1.0; gain=9 -> p5.
    "FX2.Distortion": {"treble": 0, "mid": 1, "mid_freq": 2, "bass": 3,
                       "vol": 4, "gain": 5, "boost": 6},
    "FX2.HarmonixBigMuff": {"volume": 0, "tone": 1, "sustain": 2},
    # --- gate (preset 10, 18): p3 mode, mute=1 / reduction=0 (preset 18) ---
    "FX2.NoiseGate": {"threshold": 0, "sensitivity": 1, "release": 2, "mode": 3},
    # --- studio comp / LA2A (presets 11, 18): gain=85/100 -> p1=0.845,
    # peak_reduction=73/100 -> p2=0.725; p3 3-way mode: 0="+10 mode",
    # 0.5="gain reduction", 1.0="output +4" (factory sweep confirms {0,.5,1}).
    # p0 is UNMAPPED (0.25 in both verify presets is a script artifact).
    "FX2.LA2A": {"gain": 1, "peak_reduction": 2, "mode": 3},
    # --- 4-band parametric EQ module (preset 12): dB = (v - 0.5) * 30 ---
    "FX2.EQ4": {"low": 0, "middle": 1, "high": 2, "band4": 3},
    # --- chorus (preset 13). No resonance param exists in sigPath; the
    # "+4.53" ground reading matches EQ4 p3 under +/-15 dB, not chorus. ---
    "FX2.ChorusStereo": {"treble": 0, "bass": 1, "intensity": 2, "width": 3, "rate": 4},
    # --- digital delay (presets 14, 18): p0 = ms / 1000 exactly
    # (430 ms -> 0.429, 1000 ms -> 1.0) -- only valid with bpm_sync OFF.
    # p4 bpm_sync: ON=0 (preset 14), OFF=1. Renderings default/force OFF
    # (BPM_SYNC_OFF_VALUE) so p0 stays deterministic milliseconds. ---
    "FX2.Delay": {"time": 0, "feedback": 1, "level": 2, "tone": 3, "bpm_sync": 4},
    # --- tape echo (presets 15, 20; UI-confirmed on 04_SpotCheck_Metal_Tape
    # 2026-12-10 -- p3..p6 were shifted by one in the first extraction):
    # p3 = echo_time (0.50 -> 264 ms; preset 15's 0.626 -> 341 ms; NOT x1000),
    # p4 = treble, p5 = bass, p6 = pan, p7 bpm_sync (OFF=1, ON=0). ---
    "FX2.Echoplex": {"input_vol": 0, "sustain": 1, "vol": 2, "echo_time": 3,
                     "treble": 4, "bass": 5, "pan": 6, "bpm_sync": 7},
    # --- digital reverb (preset 16): p3 mode stored 0.65 for "plate".
    # Factory p3 sweep is discrete {0.35, 0.45, 0.55, 0.65} (+0.41 outliers),
    # so plate=0.65, hall=0.55, chamber=0.45, room=0.35 (inferred). ---
    "FX2.DigitalReverb": {"reverb": 0, "tone": 1, "length": 2, "mode": 3},
    # --- ambient reverb (presets 17, 18): p3 mode step 0.1 from plate ---
    "FX2.AmbientReverb": {"mix": 0, "liveness": 1, "decay": 2, "mode": 3},
}
# Canonical slot order (slots 2,3,4) -> pN per drive pedal (ground-truth order).
DRIVE_PARAM_IDS_BY_PEDAL = {
    "od_ts9": (0, 1, 2),       # drive, tone, level
    "od_klon_bd": (0, 1, 2),   # gain, treble, output
    "dist_ds1": (1, 0, 2),     # tone, output, gain
    "dist_metal": (0, 1, 2),   # treble, mid, mid_freq (bass/vol/gain/boost stay default)
    "fuzz_muff": (0, 1, 2),    # volume, tone, sustain
}
COMP_PARAM_ID = 1   # LA2A gain (verified; p0 is unmapped, do not use)
COMP_MODE_PARAM_ID = 3
GATE_PARAM_ID = 0   # NoiseGate threshold (verified; sens=p1, release=p2, mode=p3)
GATE_MODE_PARAM_ID = 3
GATE_MODE_MUTE = 1
GATE_MODE_REDUCTION = 0
EQ4_DB_SPAN = 30.0  # +/-15 dB: dB = (v - 0.5) * EQ4_DB_SPAN
# Renderings ALWAYS run with bpm_sync OFF (user requirement 2026-12-10):
# preset.py forces these params after building any delay module.
# FX2.Delay p4: ON=0/OFF=1; FX2.Echoplex p7: OFF=1.
BPM_SYNC_OFF_PARAM = {"FX2.Delay": 4, "FX2.Echoplex": 7}
BPM_SYNC_OFF_VALUE = 1
AMBIENT_MODE_STEP = 0.1  # plate=0.0, platemod=0.1, shimmer=0.2, shine=0.3, pherb=0.4
DIGITAL_REVERB_MODE_VALUES = {"plate": 0.65, "hall": 0.55, "chamber": 0.45, "room": 0.35}

PASS4_TEMPLATES = {
    "clean_blackface": {
        "gate": 0.0, "comp": 0.70,
        "drive": [("od_klon_bd", 0.30), ("fuzz_muff", 0.15), (None, 0.55)],
        "post_eq": 0.50, "chorus": 0.40, "delay": 0.45, "reverb": 0.80,
        "matched": ["chords", "lead"],
    },
    "crunch_lead800": {
        "gate": 0.0, "comp": 0.30,
        "drive": [("od_ts9", 0.35), ("od_klon_bd", 0.30), ("dist_ds1", 0.20), (None, 0.15)],
        "post_eq": 0.50, "chorus": 0.20, "delay": 0.50, "reverb": 0.65,
        "matched": ["chords", "lead"],
    },
    "highgain_treadplate": {
        "gate": 0.85, "comp": 0.0,
        "drive": [("od_ts9", 0.65), ("dist_ds1", 0.15), (None, 0.20)],
        "post_eq": 0.60, "chorus": 0.0, "delay": 0.35, "reverb": 0.45,
        "matched": ["chugs"],
    },
    "metal_satan": {
        "gate": 0.95, "comp": 0.0,
        "drive": [("od_ts9", 0.75), (None, 0.25)],
        "post_eq": 0.60, "chorus": 0.0, "delay": 0.25, "reverb": 0.30,
        "matched": ["chugs"],
    },
}
DI_CATEGORIES = ["chugs", "chords", "lead", "synth_sweeps"]
