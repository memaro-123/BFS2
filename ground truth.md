# BIAS FX 2 Verification Ground-Truth Settings (Presets 01–20)

- **Temporary Bank Name:** `Verify_Mappings`
- **Bank UUID:** `8A05373D-2032-4736-9114-12FADE76456F`
- **Windows Path:** `C:/Users/andre/OneDrive/Documents/PositiveGrid/BIAS_FX2/GlobalPresets/8A05373D-2032-4736-9114-12FADE76456F`
- **WSL Path:** `/mnt/c/Users/andre/OneDrive/Documents/PositiveGrid/BIAS_FX2/GlobalPresets/8A05373D-2032-4736-9114-12FADE76456F`

## Measurement Conventions
- **Single-digit knob values (`1`–`10`):** A value like `3` means the knob was set between `3` and `4` (`~0.30–0.39` normalized).
- **Sequential test values:** Unnumbered control lists follow `1, 2, 3, 4, 5, 6...` (`~0.10, ~0.20, ~0.30, ~0.40, ~0.50, ~0.60...`) and loop back to `1`.
- **Mode selectors:** Listed in exact left-to-right / top-to-bottom UI order so `data.json` values map directly to the chosen mode position.

---

## Single-Device Presets (01–17)

### Amps + Matched Cabs (01–04)
- **`01_Clean_Blackface_Amp_Cab`** (`clean_blackface` — *67 Blackface V2*)
  - **Amp:** `gain = 1`, `bass = 2`, `middle = 3`, `treble = 4`, `presence = 5`, `master = 6`
  - **Cab:** `mic position = 0.1 / 1.0`
- **`02_Crunch_Lead800_Amp_Cab`** (`crunch_lead800` — *Lead 800*)
  - **Amp:** `gain = 1`, `bass = 2`, `middle = 3`, `treble = 4`, `presence = 5`, `master = 6`
  - **Cab:** `mic position = 0.9 / 1.0`
- **`03_HighGain_Treadplate_Amp_Cab`** (`highgain_treadplate` — *92 Treadplate V2*)
  - **Amp:** `gain = 1`, `bass = 2`, `middle = 3`, `treble = 4`, `presence = 5`, `master = 6`
  - **Cab:** `mic position = 0.1 / 1.0`
- **`04_Metal_Satan_Amp_Cab`** (`metal_satan` — *Randall Satan*)
  - **Amp:** `gain = 1`, `bass = 2`, `middle = 3`, `treble = 4`, `presence = 5`, `master = 6`
  - **Cab:** `mic position = 0.1 / 1.0`

### Drive / Distortion / Fuzz Pedals (05–09)
- **`05_OD_TS9_TubeScreamer`** (`od_ts9` — *808 OD*)
  - `drive = 1`, `tone = 2`, `level = 3`
- **`06_OD_Klon_BD_Centaur`** (`od_klon_bd` — *Clone Drive*)
  - `gain = 1`, `treble = 2`, `output = 3`
- **`07_Dist_RAT_ProCo`** (`dist_rat` — *ProCo RAT*)
  - `tone = 1`, `output = 2`, `gain = 3`
- **`08_Dist_Metal_DistortionX`** (`dist_metal`)
  - `mid_freq = 819.8 Hz`, `boost = ON`, `bass = 1`, `mid = 2`, `treble = 3`, `vol = 10`, `gain = 9`
- **`09_Fuzz_Muff_BigMuff`** (`fuzz_muff`)
  - `volume = 1`, `tone = 2`, `sustain = 3`

### Analytical / Algorithmic FX (10–17)
- **`10_Gate_NoiseGate`** (`gate_noise` — *Noise Gate*)
  - `threshold = 0`, `sens = 10`, `release = 5`
- **`11_Comp_Studio_LA2A`** (`comp_studio` — *Studio Comp*)
  - `gain = 85 / 100`, `peak_reduction = 73 / 100`
  - `mode = +10 mode` *(3 modes in order: `+10 mode`, `gain reduction`, `output +4`)*
- **`12_EQ_Parametric_Full_4Band`** (`eq_param` — *4-Band Parametric EQ*)
  - `low = -10.2 dB`, `middle = +3.68 dB`, `high = -1.13 dB`
- **`13_Mod_Chorus_Stereo`** (`mod_chorus` — *Stereo Chorus*)
  - `treble = 1`, `bass = 2`, `intensity = 3`, `width = 4`, `rate = 5`, `res = +4.53`
- **`14_Delay_Digital`** (`delay_digital` — *Digital Delay*)
  - `time = 430 ms`, `feedback = 1`, `level = 2`, `tone = 3`, `bpm_sync = ON` *(switched right)*
- **`15_Delay_Tape_Echoplex`** (`delay_tape` — *Echotape*)
  - `input_vol = 1`, `sustain = 2`, `vol = 3`, `treble = 4`, `bass = 5`, `pan = 6`, `echo_delay = 341 ms`, `bpm_sync = OFF`
- **`16_Reverb_Plate`** (`reverb_plate` — *Digital Reverb in Plate mode*)
  - `reverb = 1`, `tone = 2`, `length = 3`
  - `mode = plate` *(Mode 1 of 4: `plate`, `hall`, `chamber`, `room`)*
- **`17_Reverb_Hall`** (`reverb_hall` — *Ambient Reverb*)
  - `mix = 1`, `liveness = 2`, `decay = 3`
  - `mode = platemod` *(Mode 2 of 5: `plate`, `platemod`, `shimmer`, `shine`, `pherb`)*

---

## Full Signal-Chain Presets (18–20)

- **`18_FullChain_Clean_Blackface`** *(Full parameter + order verification)*
  1. **Noise Gate:** `threshold`, `sensitivity`, `release`; `mode = mute` *(2 modes: `mute` [switched up] vs `reduction`)*
  2. **Studio Comp:** `gain = 46 / 100`, `peak_reduction = 25 / 100`, `mode = output +4` *(3 modes: `+10 mode`, `gain reduction`, `output +4`)*
  3. **Clone Drive:** `gain = 1`, `treble = 2`, `output = 3`
  4. **67 Blackface V2:** `gain = 1`, `bass = 10`, `middle = 7`, `treble = 5`, `presence = 9`, `master = 3`
  5. **Cab:** `mic position = 0.1 / 1.0`
  6. **Digital Delay:** `time = 1000 ms`, `feedback = 1`, `level = 10`, `tone = 6`
  7. **Ambient Reverb:** `mix = 2`, `liveness = 6`, `decay = 3`, `mode = pherb` *(Mode 5 of 5: `plate`, `platemod`, `shimmer`, `shine`, `pherb`)*

- **`19_FullChain_HighGain_Treadplate`** *(Signal-chain order verification)*
  - **Order:** `Noise Gate` -> `808 OD` -> `92 Treadplate V2` -> `Treadplate Cab` -> `Delay` -> `Digital Reverb`

- **`20_FullChain_Metal_Satan`** *(Signal-chain order verification)*
  - **Order:** `Noise Gate` -> `808 OD` -> `Insane 6503` -> `Green 25s Cab` -> `Echotape` -> `Ambient Reverb`
  - *(Note: `Insane 6503` + `Green 25s` used here for chain-order test; production Pass 1 & Pass 4 lock Amp #4 to `metal_satan`.)*
