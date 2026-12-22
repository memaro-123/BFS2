#!/usr/bin/env python3
"""Create Verify_Mappings preset bank in BIAS FX 2 GlobalPresets for visual parameter verification."""
import json
import uuid
import copy
import shutil
from pathlib import Path
from datetime import datetime

# Import from rendering module
import sys
sys.path.insert(0, '/mnt/c/Users/andre/ai slop')
from rendering import config
from rendering.preset import Catalog, PresetBuilder, pg_dumps, split_preset, get_inner, set_inner, build_preset, embedded_block, export_global_preset_bank
from rendering.config import AMP_PANEL_PARAMS, SLOT11_EMBEDDED, SLOT12_EMBEDDED, SLOT13_CAB_PARAM, DRIVE_PARAM_IDS, CHORUS_PARAM_IDS, DELAY_PARAM_IDS, REVERB_PARAM_IDS, COMP_PARAM_ID, GATE_PARAM_ID
from rendering import audio as audio_mod

# ---- Configuration ----
GLOBAL_PRESETS_DIR = Path(r"C:\Users\andre\OneDrive\Documents\PositiveGrid\BIAS_FX2\GlobalPresets")
BANK_NAME = "Verify_Mappings"
BANK_FOLDER = str(uuid.uuid4()).upper()

# Distinct test values for verification
TEST_VALUES = [0.00, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00]

# ---- Helpers ----
def now_iso():
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")[:-2] + ":" + datetime.now().strftime("%z")[-2:]

def create_meta(name):
    return {
        "add_time": now_iso(),
        "author": "Verify Script",
        "is_new": False,
        "licenseTierReq": {
            "Fx2LE": True,
            "Fx2License": 2,
            "expansion_acoustic": False,
            "expansion_bass": False,
            "expansion_metal": False,
            "modern_vintage": False,
            "celestion_classic": False,
            "pedalLicense": {"distortion": 0, "delay": 0, "modulation": 0}
        },
        "modified_time": now_iso(),
        "name": name
    }

def build_verification_presets():
    """Generate all verification presets using the PresetBuilder."""
    catalog = Catalog()
    builder = PresetBuilder(catalog)
    
    # Ensure templates are ready
    from rendering.runner import prepare_templates
    prepare_templates()
    
    presets = []
    
    # ============================================================
    # PRESET 1: Clean Blackface Amp + Cab (6 front-panel knobs)
    # ============================================================
    # '67 Blackface V2 only has 6 knobs: Gain, Bass, Mid, Treble, Presence, Master
    # We'll set them to distinct values: 0.10, 0.25, 0.50, 0.75, 0.90, 0.50
    amp_slots = [0.0]*24
    amp_slots[5] = 0.10   # Gain (slot 5 -> panel param 0)
    amp_slots[6] = 0.25   # Bass (slot 6 -> panel param 1)
    amp_slots[7] = 0.50   # Mid (slot 7 -> panel param 2)
    amp_slots[8] = 0.75   # Treble (slot 8 -> panel param 3)
    amp_slots[9] = 0.90   # Presence (slot 9 -> panel param 4)
    amp_slots[10] = 0.50  # Master (slot 10 -> panel param 5)
    # Embedded: slot 11 (resonance/depth) -> 0.25, slot 12 (bright/sag) -> 1.0, slot 13 (cab mic) -> 0.10
    amp_slots[11] = 0.25
    amp_slots[12] = 1.0
    amp_slots[13] = 0.10
    
    spec = {
        'rig_ids': {'amp': 'clean_blackface'},
        'slots': amp_slots
    }
    preset_bytes, expected, sig = builder.build(1, spec)
    presets.append(("01_Clean_Blackface_Amp_Cab", preset_bytes, expected, spec, "clean_blackface amp + matched cab (6 knobs + embedded)"))
    
    # ============================================================
    # PRESET 2: Crunch Lead800 Amp + Cab
    # ============================================================
    amp_slots2 = [0.0]*24
    amp_slots2[5] = 0.25  # Gain
    amp_slots2[6] = 0.50  # Bass
    amp_slots2[7] = 0.75  # Mid
    amp_slots2[8] = 0.10  # Treble
    amp_slots2[9] = 0.90  # Presence
    amp_slots2[10] = 0.50 # Master
    amp_slots2[11] = 0.75
    amp_slots2[12] = 0.0
    amp_slots2[13] = 0.90
    
    spec = {
        'rig_ids': {'amp': 'crunch_lead800'},
        'slots': amp_slots2
    }
    preset_bytes, expected, sig = builder.build(1, spec)
    presets.append(("02_Crunch_Lead800_Amp_Cab", preset_bytes, expected, spec, "crunch_lead800 amp + matched cab"))
    
    # ============================================================
    # PRESET 3: High Gain Treadplate Amp + Cab
    # ============================================================
    amp_slots3 = [0.0]*24
    amp_slots3[5] = 0.90  # Gain
    amp_slots3[6] = 0.10  # Bass
    amp_slots3[7] = 0.25  # Mid
    amp_slots3[8] = 0.50  # Treble
    amp_slots3[9] = 0.75  # Presence
    amp_slots3[10] = 0.50 # Master
    amp_slots3[11] = 0.50
    amp_slots3[12] = 1.0
    amp_slots3[13] = 0.75
    
    spec = {
        'rig_ids': {'amp': 'highgain_treadplate'},
        'slots': amp_slots3
    }
    preset_bytes, expected, sig = builder.build(1, spec)
    presets.append(("03_HighGain_Treadplate_Amp_Cab", preset_bytes, expected, spec, "highgain_treadplate amp + matched cab"))
    
    # ============================================================
    # PRESET 4: Metal Satan Amp + Cab
    # ============================================================
    amp_slots4 = [0.0]*24
    amp_slots4[5] = 0.75  # Gain
    amp_slots4[6] = 0.90  # Bass
    amp_slots4[7] = 0.10  # Mid
    amp_slots4[8] = 0.25  # Treble
    amp_slots4[9] = 0.50  # Presence
    amp_slots4[10] = 0.50 # Master
    amp_slots4[11] = 0.10
    amp_slots4[12] = 0.0
    amp_slots4[13] = 0.50
    
    spec = {
        'rig_ids': {'amp': 'metal_satan'},
        'slots': amp_slots4
    }
    preset_bytes, expected, sig = builder.build(1, spec)
    presets.append(("04_Metal_Satan_Amp_Cab", preset_bytes, expected, spec, "metal_satan amp + matched cab"))
    
    # ============================================================
    # PRESET 5: OD TS9 (Tube Screamer) - 3 params: Gain, Tone, Level
    # ============================================================
    pedal_slots = [0.0]*24
    pedal_slots[2] = 0.10  # Drive Gain
    pedal_slots[3] = 0.25  # Drive Tone
    pedal_slots[4] = 0.50  # Drive Level
    
    spec = {
        'rig_ids': {'pedal': 'od_ts9'},
        'slots': pedal_slots
    }
    preset_bytes, expected, sig = builder.build(2, spec)
    presets.append(("05_OD_TS9_TubeScreamer", preset_bytes, expected, spec, "FX2.TS9 (Tube Screamer): Gain=0.10, Tone=0.25, Level=0.50"))
    
    # ============================================================
    # PRESET 6: OD Klon BD (Klon Centaur) - 3 params
    # ============================================================
    pedal_slots2 = [0.0]*24
    pedal_slots2[2] = 0.50
    pedal_slots2[3] = 0.75
    pedal_slots2[4] = 0.90
    
    spec = {
        'rig_ids': {'pedal': 'od_klon_bd'},
        'slots': pedal_slots2
    }
    preset_bytes, expected, sig = builder.build(2, spec)
    presets.append(("06_OD_Klon_BD_Centaur", preset_bytes, expected, spec, "FX2.KlonCentaur: Gain=0.50, Tone=0.75, Level=0.90"))
    
    # ============================================================
    # PRESET 7: Dist RAT (ProCo Rat) - 3 params
    # ============================================================
    pedal_slots3 = [0.0]*24
    pedal_slots3[2] = 0.90
    pedal_slots3[3] = 0.50
    pedal_slots3[4] = 0.25
    
    spec = {
        'rig_ids': {'pedal': 'dist_ds1'},
        'slots': pedal_slots3
    }
    preset_bytes, expected, sig = builder.build(2, spec)
    presets.append(("07_Dist_DS1_Boss", preset_bytes, expected, spec, "FX2.DsOne (ProCo RAT): Gain=0.90, Tone=0.50, Level=0.25"))
    
    # ============================================================
    # PRESET 8: Dist Metal (DistortionX) - 3 params
    # ============================================================
    pedal_slots4 = [0.0]*24
    pedal_slots4[2] = 0.25
    pedal_slots4[3] = 0.90
    pedal_slots4[4] = 0.75
    
    spec = {
        'rig_ids': {'pedal': 'dist_metal'},
        'slots': pedal_slots4
    }
    preset_bytes, expected, sig = builder.build(2, spec)
    presets.append(("08_Dist_Metal_DistortionX", preset_bytes, expected, spec, "FX2.Distortion (DistortionX): Gain=0.25, Tone=0.90, Level=0.75"))
    
    # ============================================================
    # PRESET 9: Fuzz Muff (Big Muff) - 3 params
    # ============================================================
    pedal_slots5 = [0.0]*24
    pedal_slots5[2] = 0.75
    pedal_slots5[3] = 0.10
    pedal_slots5[4] = 0.50
    
    spec = {
        'rig_ids': {'pedal': 'fuzz_muff'},
        'slots': pedal_slots5
    }
    preset_bytes, expected, sig = builder.build(2, spec)
    presets.append(("09_Fuzz_Muff_BigMuff", preset_bytes, expected, spec, "FX2.HarmonixBigMuff: Gain=0.75, Tone=0.10, Level=0.50"))
    
    # ============================================================
    # PRESET 10: Noise Gate - 1 param (Threshold)
    # ============================================================
    gate_slots = [0.0]*24
    gate_slots[0] = 0.75  # Gate Threshold
    
    spec = {
        'rig_ids': {'block': 'gate_noise'},
        'slots': gate_slots,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.75}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0])
    presets.append(("10_Gate_NoiseGate", preset_bytes, expected, spec, "FX2.NoiseGate: Threshold=0.75"))
    
    # ============================================================
    # PRESET 11: Studio Compressor - 1 param (Sustain)
    # ============================================================
    comp_slots = [0.0]*24
    comp_slots[1] = 0.25  # Comp Sustain
    
    spec = {
        'rig_ids': {'block': 'comp_studio'},
        'slots': comp_slots,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.25}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0])
    presets.append(("11_Comp_Studio_LA2A", preset_bytes, expected, spec, "FX2.LA2A (Studio Comp): Sustain=0.25"))
    
    # ============================================================
    # PRESET 12: Parametric EQ - 4 params (4-band EQ)
    # ============================================================
    eq_slots = [0.0]*24
    eq_values = [0.10, 0.50, 0.90, 0.25]  # Low, Low-Mid, High-Mid, High
    
    spec = {
        'rig_ids': {'block': 'eq_param'},
        'slots': eq_slots,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.10}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0,1,2,3])
    presets.append(("12_EQ_Parametric_6Band", preset_bytes, expected, spec, "FX2.EQ6 (4-Band Parametric): Band1=0.10, Band2=0.50, Band3=0.90, Band4=0.25"))
    
    # ============================================================
    # PRESET 13: Chorus - 3 params (Rate, Depth, Mix)
    # ============================================================
    chorus_slots = [0.0]*24
    chorus_slots[14] = 0.10  # Rate
    chorus_slots[15] = 0.50  # Depth
    chorus_slots[16] = 0.90  # Mix
    
    spec = {
        'rig_ids': {'block': 'mod_chorus'},
        'slots': chorus_slots,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.10}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0,1,2])
    presets.append(("13_Mod_Chorus_Stereo", preset_bytes, expected, spec, "FX2.ChorusStereo: Rate=0.10, Depth=0.50, Mix=0.90"))
    
    # ============================================================
    # PRESET 14: Digital Delay - 3 params (Time, Feedback, Mix)
    # ============================================================
    delay_slots = [0.0]*24
    delay_slots[17] = 0.25  # Time
    delay_slots[18] = 0.75  # Feedback
    delay_slots[19] = 0.50  # Mix
    
    spec = {
        'rig_ids': {'block': 'delay_digital'},
        'slots': delay_slots,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.25}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0,1,2])
    presets.append(("14_Delay_Digital", preset_bytes, expected, spec, "FX2.Delay (Digital): Time=0.25, Feedback=0.75, Mix=0.50"))
    
    # ============================================================
    # PRESET 15: Tape Echo - 3 params
    # ============================================================
    delay_slots2 = [0.0]*24
    delay_slots2[17] = 0.90  # Time
    delay_slots2[18] = 0.25  # Feedback
    delay_slots2[19] = 0.10  # Mix
    
    spec = {
        'rig_ids': {'block': 'delay_tape'},
        'slots': delay_slots2,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.90}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0,1,2])
    presets.append(("15_Delay_Tape_Echoplex", preset_bytes, expected, spec, "FX2.Echoplex (Tape Echo): InputVol=0.90 (p0), Sustain=0.25 (p1), Vol=0.10 (p2)"))
    
    # ============================================================
    # PRESET 16: Plate Reverb - 3 params (Decay, Tone, Mix)
    # ============================================================
    reverb_slots = [0.0]*24
    reverb_slots[20] = 0.50  # Decay
    reverb_slots[21] = 0.10  # Tone/Damping
    reverb_slots[22] = 0.75  # Mix
    
    spec = {
        'rig_ids': {'block': 'reverb_plate'},
        'slots': reverb_slots,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.50}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0,1,2])
    presets.append(("16_Reverb_Plate", preset_bytes, expected, spec, "FX2.DigitalReverb (Plate): Decay=0.50, Tone=0.10, Mix=0.75"))
    
    # ============================================================
    # PRESET 17: Hall Reverb - 3 params
    # ============================================================
    reverb_slots2 = [0.0]*24
    reverb_slots2[20] = 0.90  # Decay
    reverb_slots2[21] = 0.75  # Tone/Damping
    reverb_slots2[22] = 0.25  # Mix
    
    spec = {
        'rig_ids': {'block': 'reverb_hall'},
        'slots': reverb_slots2,
        'aux': {'calibration': {'knob_pid': 0, 'step': 0.90}}
    }
    preset_bytes, expected, sig = builder.build(3, spec, [0,1,2])
    presets.append(("17_Reverb_Hall", preset_bytes, expected, spec, "FX2.AmbientReverb (Hall): Decay=0.90, Tone=0.75, Mix=0.25"))
    
    # ============================================================
    # PRESET 18: Full Chain - Clean Blackface with all FX
    # ============================================================
    full_slots = [0.0]*24
    # Gate
    full_slots[0] = 0.50
    # Comp
    full_slots[1] = 0.25
    # Drive (Klon BD)
    full_slots[2] = 0.75
    full_slots[3] = 0.50
    full_slots[4] = 0.90
    # Amp (Clean Blackface)
    full_slots[5] = 0.25  # Gain
    full_slots[6] = 0.50  # Bass
    full_slots[7] = 0.75  # Mid
    full_slots[8] = 0.10  # Treble
    full_slots[9] = 0.90  # Presence
    full_slots[10] = 0.50 # Master
    full_slots[11] = 0.25 # Resonance
    full_slots[12] = 1.0  # Bright/Sag
    full_slots[13] = 0.10 # Cab Mic
    # Post EQ
    full_slots[14] = 0.0  # Chorus Rate (not used)
    full_slots[15] = 0.0  # Chorus Depth
    full_slots[16] = 0.0  # Chorus Mix
    # Delay (Digital)
    full_slots[17] = 0.50  # Time
    full_slots[18] = 0.25  # Feedback
    full_slots[19] = 0.75  # Mix
    # Reverb (Hall)
    full_slots[20] = 0.75  # Decay
    full_slots[21] = 0.50  # Tone
    full_slots[22] = 0.25  # Mix
    full_slots[23] = 0.50  # Global Trim
    
    spec = {
        'rig_ids': {
            'amp': 'clean_blackface',
            'gate': True,
            'comp': True,
            'drive': 'od_klon_bd',
            'chorus': None,
            'delay': 'delay_digital',
            'reverb': 'reverb_hall',
            'post_eq': True
        },
        'slots': full_slots,
        'aux': {'eq_params': [0.10, 0.90, 0.25, 0.50]}
    }
    preset_bytes, expected, sig = builder.build(4, spec)
    presets.append(("18_FullChain_Clean_Blackface", preset_bytes, expected, spec, "Clean Blackface full chain: Gate+Comp+Klon+EQ+Delay+Reverb"))
    
    # ============================================================
    # PRESET 19: Full Chain - High Gain Treadplate
    # ============================================================
    full_slots2 = [0.0]*24
    full_slots2[0] = 0.90  # Gate
    full_slots2[1] = 0.0   # Comp (off)
    full_slots2[2] = 0.10  # Drive (TS9 boost)
    full_slots2[3] = 0.75
    full_slots2[4] = 0.50
    full_slots2[5] = 0.90  # Amp Gain
    full_slots2[6] = 0.25  # Bass
    full_slots2[7] = 0.50  # Mid
    full_slots2[8] = 0.75  # Treble
    full_slots2[9] = 0.25  # Presence
    full_slots2[10] = 0.50 # Master
    full_slots2[11] = 0.75
    full_slots2[12] = 0.0
    full_slots2[13] = 0.90
    full_slots2[17] = 0.25  # Delay Time
    full_slots2[18] = 0.50  # Delay Feedback
    full_slots2[19] = 0.10  # Delay Mix
    full_slots2[20] = 0.50  # Reverb Decay
    full_slots2[21] = 0.75  # Reverb Tone
    full_slots2[22] = 0.25  # Reverb Mix
    full_slots2[23] = 0.50
    
    spec = {
        'rig_ids': {
            'amp': 'highgain_treadplate',
            'gate': True,
            'comp': False,
            'drive': 'od_ts9',
            'chorus': None,
            'delay': 'delay_digital',
            'reverb': 'reverb_plate',
            'post_eq': True
        },
        'slots': full_slots2,
        'aux': {'eq_params': [0.90, 0.25, 0.75, 0.10]}
    }
    preset_bytes, expected, sig = builder.build(4, spec)
    presets.append(("19_FullChain_HighGain_Treadplate", preset_bytes, expected, spec, "High Gain Treadplate full chain: Gate+TS9+EQ+Delay+Reverb"))
    
    # ============================================================
    # PRESET 20: Full Chain - Metal Satan
    # ============================================================
    full_slots3 = [0.0]*24
    full_slots3[0] = 0.95  # Gate
    full_slots3[1] = 0.0
    full_slots3[2] = 0.25  # TS9 boost mode (low gain)
    full_slots3[3] = 0.50
    full_slots3[4] = 0.90
    full_slots3[5] = 0.75  # Amp Gain
    full_slots3[6] = 0.50  # Bass (capped for metal)
    full_slots3[7] = 0.10  # Mid
    full_slots3[8] = 0.90  # Treble
    full_slots3[9] = 0.25  # Presence
    full_slots3[10] = 0.50 # Master
    full_slots3[11] = 0.25
    full_slots3[12] = 1.0
    full_slots3[13] = 0.75
    full_slots3[17] = 0.10  # Delay Time
    full_slots3[18] = 0.25  # Delay Feedback
    full_slots3[19] = 0.05  # Delay Mix (capped for high-gain)
    full_slots3[20] = 0.25  # Reverb Decay
    full_slots3[21] = 0.50  # Reverb Tone
    full_slots3[22] = 0.10  # Reverb Mix (capped)
    full_slots3[23] = 0.50
    
    spec = {
        'rig_ids': {
            'amp': 'metal_satan',
            'gate': True,
            'comp': False,
            'drive': 'od_ts9',
            'chorus': None,
            'delay': 'delay_tape',
            'reverb': 'reverb_hall',
            'post_eq': True
        },
        'slots': full_slots3,
        'aux': {'eq_params': [0.25, 0.75, 0.10, 0.90]}
    }
    preset_bytes, expected, sig = builder.build(4, spec)
    presets.append(("20_FullChain_Metal_Satan", preset_bytes, expected, spec, "Metal Satan full chain: Gate+TS9+EQ+Tape+Hall"))
    
    return presets

def save_preset_bank(presets):
    """Save presets to the GlobalPresets bank via the permanent exporter."""
    inners = []
    for name, preset_bytes, _expected, _spec, _desc in presets:
        _s, _e, outer = split_preset(preset_bytes)
        inners.append((name, get_inner(outer)))
    bank_folder, uuids = export_global_preset_bank(
        BANK_NAME, inners, global_presets_dir=GLOBAL_PRESETS_DIR, author="Verify Script")
    print(f"Bank: {BANK_NAME} ({bank_folder}) in {GLOBAL_PRESETS_DIR}")
    for (name, _b, _e, _sp, desc), pu in zip(presets, uuids):
        print(f"  {name} -> {pu}")
        print(f"       {desc}")
    print(f"Done! {len(inners)} presets saved.")
    print(f"Open BIAS FX 2 desktop app -> Presets -> {BANK_NAME} to verify mappings.")

def print_verification_table(presets):
    """Print a clean table for visual verification."""
    print("\n" + "="*120)
    print("VERIFY_MAPPINGS - VISUAL VERIFICATION TABLE")
    print("="*120)
    print(f"{'#':>3}  {'Preset Name':<35}  {'Device(s)':<45}  {'Expected UI Values (0-10 scale)':<50}")
    print("-"*120)
    
    # Slot to UI label mapping
    amp_knob_labels = {0: "Gain", 1: "Bass", 2: "Mid", 3: "Treble", 4: "Presence", 5: "Master"}
    drive_labels = {0: "Gain", 1: "Tone", 2: "Level"}
    chorus_labels = {0: "Rate", 1: "Depth", 2: "Mix"}
    delay_labels = {0: "Time", 1: "Feedback", 2: "Mix"}
    reverb_labels = {0: "Decay", 1: "Tone", 2: "Mix"}
    eq_labels = {0: "Low", 1: "Low-Mid", 2: "High-Mid", 3: "High"}
    
    for i, (name, preset_bytes, expected, spec, description) in enumerate(presets):
        slots = spec['slots']
        rig = spec.get('rig_ids', {})
        
        # Build device list
        devices = []
        if 'amp' in rig:
            devices.append(rig['amp'].replace('_', ' ').title() + " Amp+Cab")
        if 'pedal' in rig:
            pedal_map = {
                'od_ts9': 'TS9', 'od_klon_bd': 'Klon BD', 'dist_ds1': 'DS-1',
                'dist_metal': 'Metal Dist', 'fuzz_muff': 'Big Muff'
            }
            devices.append(pedal_map.get(rig['pedal'], rig['pedal']))
        if 'block' in rig:
            block_map = {
                'gate_noise': 'Noise Gate', 'comp_studio': 'Studio Comp',
                'eq_param': 'Param EQ', 'mod_chorus': 'Chorus',
                'delay_digital': 'Digital Delay', 'delay_tape': 'Tape Echo',
                'reverb_plate': 'Plate Reverb', 'reverb_hall': 'Hall Reverb'
            }
            devices.append(block_map.get(rig['block'], rig['block']))
        if rig.get('gate'):
            devices.append("Noise Gate")
        if rig.get('comp'):
            devices.append("Studio Comp")
        if rig.get('drive'):
            pedal_map = {'od_ts9': 'TS9', 'od_klon_bd': 'Klon', 'dist_ds1': 'DS-1', 'dist_metal': 'Metal Dist', 'fuzz_muff': 'Big Muff'}
            devices.append(pedal_map.get(rig['drive'], rig['drive']))
        if rig.get('chorus'):
            devices.append("Chorus")
        if rig.get('delay'):
            delay_map = {'delay_digital': 'Digital Dly', 'delay_tape': 'Tape Echo'}
            devices.append(delay_map.get(rig['delay'], rig['delay']))
        if rig.get('reverb'):
            reverb_map = {'reverb_plate': 'Plate Rev', 'reverb_hall': 'Hall Rev'}
            devices.append(reverb_map.get(rig['reverb'], rig['reverb']))
        
        device_str = " + ".join(devices)
        
        # Build expected UI values string
        ui_vals = []
        
        if 'amp' in rig:
            # Amp panel knobs (6 for Blackface, more for others but only 6 visible)
            amp_name = rig['amp']
            if amp_name == 'clean_blackface':
                for pid in range(6):
                    val = slots[5 + pid]
                    knob_name = amp_knob_labels[pid]
                    ui_vals.append(f"{knob_name}={val:.2f}")
            else:
                for pid in range(6):
                    val = slots[5 + pid]
                    knob_name = amp_knob_labels[pid]
                    ui_vals.append(f"{knob_name}={val:.2f}")
            # Embedded: Resonance, Bright/Sag, Cab Mic
            ui_vals.append(f"Res={slots[11]:.2f}")
            ui_vals.append(f"Bright={'ON' if slots[12]>0.5 else 'OFF'}")
            ui_vals.append(f"Mic={slots[13]:.2f}")
        
        if 'pedal' in rig or rig.get('drive'):
            for pid in range(3):
                val = slots[2 + pid]
                knob_name = drive_labels[pid]
                ui_vals.append(f"{knob_name}={val:.2f}")
        
        if rig.get('block') == 'gate_noise' or rig.get('gate'):
            ui_vals.append(f"Thresh={slots[0]:.2f}")
        
        if rig.get('block') == 'comp_studio' or rig.get('comp'):
            ui_vals.append(f"Sustain={slots[1]:.2f}")
        
        if rig.get('block') == 'eq_param' or rig.get('post_eq'):
            for pid in range(4):
                val = spec.get('aux', {}).get('eq_params', [0.5]*4)[pid] if rig.get('post_eq') else slots[pid]
                knob_name = eq_labels[pid]
                ui_vals.append(f"{knob_name}={val:.2f}")
        
        if rig.get('block') == 'mod_chorus' or rig.get('chorus'):
            for pid in range(3):
                val = slots[14 + pid]
                knob_name = chorus_labels[pid]
                ui_vals.append(f"{knob_name}={val:.2f}")
        
        if rig.get('block') in ('delay_digital', 'delay_tape') or rig.get('delay'):
            for pid in range(3):
                val = slots[17 + pid]
                knob_name = delay_labels[pid]
                ui_vals.append(f"{knob_name}={val:.2f}")
        
        if rig.get('block') in ('reverb_plate', 'reverb_hall') or rig.get('reverb'):
            for pid in range(3):
                val = slots[20 + pid]
                knob_name = reverb_labels[pid]
                ui_vals.append(f"{knob_name}={val:.2f}")
        
        ui_str = " | ".join(ui_vals)
        
        print(f"{i+1:>3}  {name:<35}  {device_str:<45}  {ui_str:<50}")
    
    print("-"*120)
    print(f"Total: {len(presets)} presets in bank '{BANK_NAME}'")
    print("\nNOTE: '67 Blackface V2 (clean_blackface) only shows 6 front-panel knobs.")
    print("      Resonance, Bright/Sag, Cab Mic are embedded parameters (not visible on UI).")
    print("      Use BIAS FX 2 'Edit' view to see all parameters including embedded ones.")

if __name__ == "__main__":
    print("Building verification presets...")
    presets = build_verification_presets()
    print_verification_table(presets)
    print("\nSaving to BIAS FX 2 GlobalPresets...")
    save_preset_bank(presets)