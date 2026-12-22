"""Deterministic per-index sampling (same index always-regenerates same spec)."""
import random

from . import config


def rng_for(seed, pass_id, shard_key, index):
    return random.Random(f"biasfx52:{seed}:{pass_id}:{shard_key}:{index}")


def empty_slots():
    slots = [0.0] * 24
    slots[23] = config.SLOT23_VALUE
    return slots


def _u(rng, lo_hi):
    return rng.uniform(lo_hi[0], lo_hi[1])


def _amp_bounds(amp, slot):
    if slot == 5:
        return config.AMP_GAIN_BOUNDS[amp]
    if slot == 6 and amp == "metal_satan":
        return config.BASS_BOUNDS_METAL_SATAN
    return config.BOUNDS[slot]


def sample_amp_slots(rng, amp, slots):
    for slot in (5, 6, 7, 8, 9, 10, 11, 13):
        slots[slot] = _u(rng, _amp_bounds(amp, slot))
    slots[12] = float(rng.choice([0, 1]))
    return slots


def pick_di(rng, pools, categories):
    clips = []
    for cat in categories:
        clips.extend((cat, rel) for rel in pools[cat])
    cat, rel = rng.choice(clips)
    return cat, rel


def pass1_spec(rng, amp, pools):
    cat, rel = pick_di(rng, pools, config.DI_CATEGORIES)
    slots = sample_amp_slots(rng, amp, empty_slots())
    return {"di_category": cat, "di_rel": rel, "slots": slots, "rig_ids": {"amp": amp}, "aux": {}}


def pass2_spec(rng, pedal, pools):
    cat, rel = pick_di(rng, pools, config.DI_CATEGORIES)
    slots = empty_slots()
    for slot in (2, 3, 4):
        slots[slot] = rng.uniform(0.05, 0.95)
    return {"di_category": cat, "di_rel": rel, "slots": slots, "rig_ids": {"pedal": pedal}, "aux": {}}


def pass3_knobs(block, device_param_ids):
    if block in config.PASS3_KNOBS_OVERRIDE:
        return config.PASS3_KNOBS_OVERRIDE[block]
    return list(device_param_ids)


def pass3_spec(block, index, pools, device_param_ids):
    knobs = pass3_knobs(block, device_param_ids)
    knob_pid = knobs[index % len(knobs)]
    step = config.PASS3_GRID[(index // len(knobs)) % len(config.PASS3_GRID)]
    synth = pools["synth_sweeps"]
    rel = synth[index % len(synth)]
    return {
        "di_category": "synth_sweeps", "di_rel": rel, "slots": empty_slots(),
        "rig_ids": {"block": block},
        "aux": {"calibration": {"knob_pid": knob_pid, "step": step}},
    }


def _weighted_choice(rng, choices):
    r = rng.random()
    acc = 0.0
    for value, prob in choices:
        acc += prob
        if r < acc:
            return value
    return choices[-1][0]


def pass4_spec(rng, amp, pools):
    tpl = config.PASS4_TEMPLATES[amp]
    matched = tpl["matched"]
    if rng.random() < 0.80:
        cat, rel = pick_di(rng, pools, matched)
    else:
        cat, rel = pick_di(rng, pools, [c for c in config.DI_CATEGORIES if c not in matched])

    slots = empty_slots()
    rig = {"amp": amp, "gate": False, "comp": None, "drive": None,
           "post_eq": False, "chorus": None, "delay": None, "reverb": None}
    aux = {}

    if rng.random() < tpl["gate"]:
        rig["gate"] = True
        slots[0] = _u(rng, config.BOUNDS[0])
    if rng.random() < tpl["comp"]:
        rig["comp"] = "comp_studio"
        slots[1] = _u(rng, config.BOUNDS[1])

    drive = _weighted_choice(rng, tpl["drive"])
    if drive is not None:
        rig["drive"] = drive
        boost = drive == "od_ts9" and amp in config.HIGHGAIN_AMPS
        bounds = config.BOOST_DRIVE_BOUNDS if boost else {s: config.BOUNDS[s] for s in (2, 3, 4)}
        for slot in (2, 3, 4):
            slots[slot] = _u(rng, bounds[slot])

    sample_amp_slots(rng, amp, slots)

    if rng.random() < tpl["post_eq"]:
        rig["post_eq"] = True
        aux["eq_params"] = [rng.uniform(0.2, 0.8) for _ in range(4)]

    if rng.random() < tpl["chorus"]:
        rig["chorus"] = "mod_chorus"
        for slot in (14, 15, 16):
            slots[slot] = _u(rng, config.BOUNDS[slot])
    if rng.random() < tpl["delay"]:
        rig["delay"] = rng.choice(["delay_digital", "delay_tape"])
        for slot in (17, 18, 19):
            slots[slot] = _u(rng, config.BOUNDS[slot])
        if amp in config.HIGHGAIN_AMPS:
            slots[19] = min(slots[19], config.DELAY_MIX_CAP_HIGHGAIN)
    if rng.random() < tpl["reverb"]:
        rig["reverb"] = rng.choice(["reverb_plate", "reverb_hall"])
        for slot in (20, 21, 22):
            slots[slot] = _u(rng, config.BOUNDS[slot])
        if amp in config.HIGHGAIN_AMPS:
            slots[22] = min(slots[22], config.REVERB_MIX_CAP_HIGHGAIN)

    return {"di_category": cat, "di_rel": rel, "slots": slots, "rig_ids": rig, "aux": aux}
