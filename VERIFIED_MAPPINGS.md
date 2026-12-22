# Verified Parameter Mappings — BIAS FX 2

Generated 2026-12-10 from the `Verify_Mappings` bank
(`GlobalPresets/8A05373D-2032-4736-9114-12FADE76456F`, presets 01–20),
matched against ground-truth UI readings taken in BIAS FX 2. This is the
authoritative knob → `pN` (sigPath param id) table for the renderer.
Machine-readable mirrors live in `rendering/config.py`
(`VERIFIED_PARAM_MAP`, `DRIVE_PARAM_IDS_BY_PEDAL`, `EMBEDDED_AMP_PANEL`,
mode constants) and `PRESET_FORMAT.md` §8.

Confidence key: **V** = value fingerprint fits uniquely; **L** = listed
UI order = pN order (values monotonic); **I** = inferred from a discrete
factory sweep, single ground sample; **U** = unresolved/anomalous (see notes).

## Measurement rules (how ground truth was matched)

- Single number `n` (0–10 scale) ⇒ normalized ≈ n/10 (between n and n+1).
- Unnumbered knob lists follow 1, 2, 3, … and loop back to 1.
- Mode selectors: read the **stored** value; encodings are device-specific
  (step-0.1 and reversed-step encodings exist — see reverb/gate/comp below).

## 1. Amps + cab (presets 01–04, 18; 19/20 order-only)

All four amps share the same panel layout. sigPath AmpHead p0–p5 mirror the
embedded blocks the UI actually drives (loader overwrites embedded panel
params from sigPath — edit sigPath only).

| Knob | sigPath AmpHead pN | Embedded source | Conf |
|---|---|---|---|
| Gain | p0 | `bias.preamp` p13 | V |
| Bass | p1 | `bias.tonestack` p1 | V |
| Middle | p2 | `bias.tonestack` p2 | V |
| Treble | p3 | `bias.tonestack` p3 | V |
| Presence | p4 | `bias.poweramp` p13 | V |
| Master | p5 | `bias.poweramp` p2 | V |

- Gain tapers hard: UI "1" stores 0.0 (01/02/03), 0.0094 (04), 0.0 (18).
  Do not expect ≈0.10 on p0.
- Mid/treble values are also non-linear (e.g. 01: bass=2→0.212,
  mid=3→0.377, treble=4→0.448, presence=5→0.560, master=6→0.632;
  18: bass=10→1.0, mid=7→0.778, treble=5→0.553, presence=9→0.915,
  master=3→0.340). Indices are certain; UI scale is a taper.
- **Cab mic position = AmpCab sigPath p7** (slot 13). Presets 01/02/18
  store exactly 0.1 / 0.9 / 0.1 as read. **Anomaly:** presets 03/04 store
  p7=0.75/0.50 (the script-era defaults) despite a 0.1 ground reading —
  the p7 assignment is not in doubt (01/02/18 + prior mic pair), but the
  03/04 mic knobs were apparently not actually moved when saved.
  Embedded `bias.cab2` copies are ignored by the loader.
- Amp models: 01 Black Duo ("67 Blackface V2"), 02 Plexiglas (Lead800),
  03 Treadplate, 04 brand=5153 (Metal Satan / Insane 6503).

## 2. Drive pedals (presets 05–09)

Canonical slots 2,3,4 map per pedal (ground-truth order):

| Pedal key | dspId | Slot 2 | Slot 3 | Slot 4 | Other params |
|---|---|---|---|---|---|
| od_ts9 | FX2.TS9 | drive p0 | tone p1 | level p2 | — (preset 05: 0.185/0.231/0.311) |
| od_klon_bd | FX2.KlonCentaur | gain p0 | treble p1 | output p2 | — (06: 0.189/0.222/0.381) |
| dist_ds1 | FX2.DsOne | tone **p1** | output **p0** | gain **p2** | Boss DS-1 — **not** a RAT (07: p0=0.258 output, p1=0.142 tone, p2=0.335 gain) |
| dist_metal | FX2.Distortion | treble p0 | mid p1 | mid_freq p2 | bass p3, vol p4, gain p5, boost p6 (int, ON=1) — not slot-sampled |
| fuzz_muff | FX2.HarmonixBigMuff | volume p0 | tone p1 | sustain p2 | — (09: 0.184/0.223/0.368) |

DistortionX detail (preset 08): mid_freq=819.8 Hz → p2=0.552 (log-freq
scale); boost ON → p6=1; bass=1 → p3=0.164; mid=2 → p1=0.240;
treble=3 → p0=0.335; vol=10 → p4=1.0; gain=9 → p5=0.915.

**RAT note:** preset 07 contains `FX2.DsOne` (Boss DS-1). The ProCo RAT
("Mouse") is a `BiasDistortion` variant (6 params p0–p5 + per-variant
`distortionId` UUID) and was **not** captured. `dist_rat` was renamed to
`dist_ds1` in config/PRESET_FORMAT; the stale BiasDistortion
amp-template workaround was removed from `preset.py`. To capture RAT
indices, re-save a preset with Mouse loaded (it only loads in chains
without an embedded BiasAmp2) and repeat this fingerprint process.

## 3. Analytical devices (presets 10–17)

| Device | dspId | pN table | Scale / modes | Conf |
|---|---|---|---|---|
| Noise gate (10,18) | FX2.NoiseGate | p0 threshold, p1 sensitivity, p2 release, p3 mode | p3: **mute=1, reduction=0** (18: "mute"→p3=1) | V/I |
| Studio comp (11,18) | FX2.LA2A | p1 gain, p2 peak_reduction, p3 mode; **p0 unmapped** | gain 85/100→p1=0.845, PR 73/100→p2=0.725 (18: 46→0.458, 25→0.254). p3: 0="+10 mode", 0.5="gain reduction", 1.0="output +4" | V |
| 4-band EQ (12) | FX2.EQ4 | p0 low, p1 middle, p2 high, p3 band4 | **dB = (v−0.5)×30** (±15 dB): low −10.2→0.160, mid +3.68→0.623, high −1.13→0.462, band4 +4.53→0.651. Renderer drives globalSettings EQ instead — separate valuespace | V |
| Chorus (13) | FX2.ChorusStereo | p0 treble, p1 bass, p2 intensity, p3 width, p4 rate | 0.175/0.226/0.343/0.435/0.531 for UI 1–5. **No resonance param exists** (see anomalies) | L |
| Digital delay (14,18) | FX2.Delay | p0 time, p1 feedback, p2 level, p3 tone, p4 bpm_sync | **p0 = ms/1000 exactly** (430 ms→0.429; 1000 ms→1.0). p4: **ON=0** (14), OFF=1 | V/I |
| Tape echo (15,20) | FX2.Echoplex | p0 input_vol, p1 sustain, p2 vol, **p3 echo_time**, p4 treble, p5 bass, p6 pan, p7 bpm_sync | p7 OFF=1 (ON=0). p3 echo_time: 0.50→264 ms, 0.626→341 ms (not ×1000). Order UI-confirmed on 04_SpotCheck_Metal_Tape (2026-12-10): p3–p6 had been shifted by one in the first extraction | V |
| Digital reverb (16) | FX2.DigitalReverb | p0 reverb, p1 tone, p2 length, p3 mode | p3 discrete: **plate=0.65**, hall=0.55, chamber=0.45, room=0.35 (factory sweep {0.35,0.45,0.55,0.65}; only plate ground-sampled) | V/I |
| Ambient reverb (17,18) | FX2.AmbientReverb | p0 mix, p1 liveness, p2 decay, p3 mode | p3 step 0.1: plate=0.0, platemod=0.1, shimmer=0.2, shine=0.3, pherb=0.4; mix/liveness/decay ✓ on 17+18 | V |

## 4. Canonical slot map (24 slots)

| Slot | Device knob | pN | Status |
|---|---|---|---|
| 0 | NoiseGate threshold | p0 | verified |
| 1 | LA2A gain | **p1** (was p0 — corrected) | verified |
| 2–4 | drive knobs | per-pedal (table §2) | verified |
| 5–10 | amp gain/bass/mid/treble/presence/master | AmpHead p0–p5 | verified |
| 11 | resonance/depth | `bias.poweramp` p6+p7 | hypothesis (unchanged) |
| 12 | bright/sag | `bias.preamp` p22 | hypothesis (unchanged) |
| 13 | cab mic position | AmpCab p7 | verified |
| 14–16 | chorus treble/bass/intensity | p0/p1/p2 | verified (width=p3, rate=p4 unsampled) |
| 17–19 | delay time/feedback/level | p0/p1/p2 | verified (tone unsampled; tape: input_vol/sustain/vol) |
| 20–22 | reverb mix-or-reverb/tone/length | p0/p1/p2 | verified (modes unsampled) |
| 23 | output trim | bottomBar outputLevel | fixed 0.5 |

Sampler limitations (deliberate, unchanged): Pass 3 gate only samples p0
(`PASS3_KNOBS_OVERRIDE`); DistortionX bass/vol/gain/boost, chorus
width/rate, delay/reverb modes and secondary knobs stay at catalog
defaults in bulk renders. Pass-3 calibration sweeps every catalog param
id per block, which is what Gate1 now perturbs.

## 5. Full-chain ordering (presets 18–20, verified from sigPath)

- 18: NoiseGate → LA2A → KlonCentaur → Blackface AmpHead → AmpCab →
  FX2.Delay → AmbientReverb. (No post-EQ module; global EQ is separate.)
- 19: NoiseGate → TS9 → Treadplate AmpHead → AmpCab → FX2.Delay →
  DigitalReverb.
- 20: NoiseGate → TS9 → 5153 AmpHead → AmpCab → Echoplex → AmbientReverb.

Matches ground-truth order statements. Note 19/20 contain script-era
parameter values (TS9/amp/delay params from the generator script), not
fresh fingerprints — they verify ordering only.

## 6. Anomalies & unmapped parameters

1. **Cab mic 03/04** — stored p7 (0.75/0.50) contradicts 0.1 ground
   reading; p7 assignment confirmed by 01/02/18.
2. **Chorus "res=+4.53"** (preset 13) — ChorusStereo has exactly 5
   params (p0–p4); no resonance index exists in data.json. +4.53 dB is
   exactly EQ4 p3 under ±15 dB scaling, so the reading was likely taken
   from the EQ or misattributed. Treat chorus resonance as nonexistent.
3. **LA2A p0** — 0.25 in presets 11/18 is a generator-script artifact
   (factory values are 0 / 0.25 / 1). Function unknown; never map a slot
   to it. `COMP_PARAM_ID` is now p1 (gain). Gate1 (2026-12-10) perturbing
   p0 0.15↔0.85 produced bit-identical audio, and p3 (mode) likewise at
   catalog-default gain/peak-reduction — so both are excluded from
   Pass-3 comp sampling (`PASS3_KNOBS_OVERRIDE = [1, 2]`). Every other
   mapped knob across Passes 2–3 changed the rendered hash.
4. **Echoplex p3–p6 (resolved 2026-12-10)** — UI inspection of
   04_SpotCheck_Metal_Tape showed the first extraction was shifted by
   one: p3=echo_time (0.50→264 ms; preset 15's 0.626→341 ms — do not
   assume ×1000), p4=treble, p5=bass, p6=pan. This also explains the
   old "treble/bass inversion" (those values were echo_time/pan).
   Gate1 had already confirmed p0–p7 are audible.
5. **DigitalReverb mode encoding** — only plate=0.65 is ground-sampled;
   hall/chamber/room = 0.55/0.45/0.35 inferred from the discrete factory
   sweep {0.35, 0.45, 0.55, 0.65} (plus rare 0.41 outliers).
6. **Delay bpm_sync polarity** — ON=0 rests on preset 14 alone
   (presets 18/19/20 carry the script default p4=1 with no ground claim).
   Echoplex p7 OFF=1 is consistent with the same polarity.
   **Renderings always force bpm_sync OFF** (`config.BPM_SYNC_OFF_PARAM`,
   enforced in `preset.py` builders; Pass-3 sweeps exclude the bpm knobs).
7. **Preset 07 is DS-1, not RAT** — see §2. Config key renamed
   `dist_rat` → `dist_ds1`.

## 7. GlobalPresets bank schema (desktop app preset files)

```
GlobalPresets/
  bank.json                       {"Favorites": [], "LiveBanks": [
                                     {"bank_folder": "<BankUUID>", "bank_name": "...",
                                      "display_order": N, "is_cloud": false,
                                      "is_factory": false, "user_id": ""}, ...]}
  <BankUUID>/
    preset.json                   {"LivePresets": [
                                     {"display_order": i, "is_favorite": false,
                                      "preset_name": "<PresetUUID>",
                                      "preset_uuid": "<PresetUUID>"}, ...]}
    <PresetUUID>/
      data.json                   inner presetData JSON (sigPath, embedded, scenes, ...)
      meta.json                   {name, author, add_time, modified_time, is_new, licenseTierReq}
      thumbnail.png               1x1 PNG placeholder is accepted (app regenerates)
```

Exporter: `rendering.preset.export_global_preset_bank(bank_name, presets,
global_presets_dir=None)` — writes to
`C:\Users\andre\OneDrive\Documents\PositiveGrid\BIAS_FX2\GlobalPresets`
(or the `/mnt/c/...` WSL path), registers/reuses the bank in `bank.json`,
writes `<BankUUID>/preset.json`, and creates `data.json`/`meta.json`/
`thumbnail.png` per preset. `create_verify_presets.py` delegates to it.
