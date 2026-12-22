# BIAS FX 2 `.vstpreset` Format — Reverse-Engineering Notes

Verified empirically with `pedalboard` (Windows venv) + BIAS FX 2 VST3, Dec 2026.
Canonical template format for rendering is `preset_data` (`.vstpreset` bytes), **not**
the `.vststate`/`VC2!` raw_state files (see §6).

## 1. Binary container layout

| Offset | Field | Notes |
|---|---|---|
| 0 | `"VST3"` + u32le version = 1 | |
| 8 | 32-char hex GUID (ASCII) | plugin class id text |
| 40 | **u64le = file_len − 48** | size field A |
| 48 | `"VstW"` + u32be 8 + 8 B data | wrapper chunk |
| 64 | `"CcnK"` + **u32be = file_len − 120** | size field B, data starts at 72 |
| 72 | `"FBCh"` + u32be 2 | sub-chunk count |
| 80 | `"BiF2"` + 0x02 at byte 85, zeros to 215 | PG chunk header (136 B total from 80) |
| 216 | **u64be = json_len + 62** | size field C (BiF2 payload) |
| 224 | Outer JSON text (`{...}` pretty, indent 3) | starts at first `{` ≥ 200 |
| json_end | `\n` + tail chunks (110 B) | see below |

Tail after JSON: `JUCEPrivateData` chunk (`"Bypass"` param), then
`JUCEPrivateDataList` → `"Comp0"` chunk and `"Cont"` chunk, containing:

| Field | Location | Value |
|---|---|---|
| D | after JSON: find `b"Comp0"`, +12, u64le | **json_len + 238** |
| E | after JSON: find `b"Cont"`, +4, u64le | **file_len − 48** (= field A) |

### Size-field rule (critical)

When the JSON length changes by Δ, **all five fields A–E must increase by Δ**.
Missing the tail fields D/E makes `load_preset` silently keep the previous preset
(loader truncates the component JSON). This was the sole cause of all early
"module addition fails" results. No other fields change with JSON length
(`FBCh`=2, BiF2 byte 85, GUID constant).

Rebuild recipe: splice new JSON between template's JSON span, add Δ to A–E
(compute D/E offsets from template, they shift by Δ in output).

JSON dump style that loads identically: `json.dumps(obj, indent=3, separators=(',', ' : '))`
(python float repr shortening vs PG's float32-expanded repr is harmless).

## 2. Outer JSON

- `appModel.project.liveSigPath.presetData` — **string** containing the inner preset JSON (§3). This is the editable payload.
- `appModel.project.liveSigPath.globalSettings` — `Selected` (scenario index, 3 in captures),
  `output_setting[Selected].eq_enabled` + `eq_params[4]` (index/value) = post-EQ. **Editing these works** (verified audible, readback sticks).
- `appModel.project.guitarModeling.currentPresetData` — legacy 15-param list, not authoritative; leave untouched.
- `appModel.bottomBar.inputLevel/outputLevel.level` = 0.85 in captures.

## 3. Inner JSON (`presetData`)

Keys: `bpm, category, description, name, scenes, sigPath, version` (+ `embedded` for BiasAmp2 captures).

`sigPath` modules: `{ModulePresetName, active, dspId, id (instance UUID), param:[{id,value}], selected}`
(BiasAmp2 modules also carry `AmpType, ampId, link`).

### Amp panel knobs (verified — sigPath AmpHead params 0–5)

| sigPath param | Knob | Embedded source (panelData) |
|---|---|---|
| 0 | Gain | `bias.preamp` p13 |
| 1 | Bass | `bias.tonestack` p1 |
| 2 | Mid | `bias.tonestack` p2 |
| 3 | Treble | `bias.tonestack` p3 |
| 4 | Presence | `bias.poweramp` p13 |
| 5 | Master | `bias.poweramp` p2 |

`panelData.elements` in `embedded[0]` lists exactly these six knobs (indexID+paramID).

### Embedded BiasAmp2 blocks (`embedded[0].ampData.sigPath.blocks.items`)

`bias.preamp` (24p), `bias.eq1` (34p), `bias.tonestack` (4p), `bias.poweramp` (15p),
`bias.transformer` (11p), `bias.cab2` (16p), `bias.eq2` (34p), `bias.toneMatching` (101p, zeros — ignore).
Cab sigPath module (AmpCab, params 0–15) mirrors `bias.cab2`.

## 4. Scenes / uniqueid syncing

`scenes.slot[0..3].iTonesPreset.Fxs[0]` = `{Fxs:[{uniqueid, active, Parameters:[{index,value}]}], purpose:"single"}`.
`uniqueid` equals the sigPath module `id` for modules present in scenes.

**Scenes are not authoritative on load and must not be edited.** Verified:
module add/delete/replace and param edits in `sigPath` alone load and render
correctly (tail sizes fixed); plugin does not sync scenes on readback
(e.g. scenes keep gate `active:true` while sigPath gate is `false`).
For embedded-BiasAmp2 captures, scenes contain only non-amp modules (the gate);
amp/cab live in `embedded`. Leave scenes untouched.

## 5. What works vs. fails (all readback-verified unless noted)

Works:
- No-op parse/re-dump/rebuild (byte-different, audio-identical).
- sigPath param edits (amp panel, gate threshold p0, cab params).
- Embedded **non-panel** edits persist for at least some params
  (`bias.poweramp` p5/p6/p7: 0.1 vs 0.9 → large, distinct audio changes).
- Module **add** at any position, multiple modules, **delete**, **replace** — sigPath only.
- Post-EQ via `globalSettings.output_setting[Selected]` (enable + 4 band values).
- Wrapping a reference `.json` inner preset into a template outer (ref01 JTM45 chain and ref04 Booster/Comp/Splitter/Mixer both load after tail fix).

Fails **silently** (`load_preset` raises nothing, previous preset retained — always readback-verify):
- Any rebuild with stale A–E size fields, especially D/E when JSON grows.
- `sigPath = [single pedal]` while `embedded` BiasAmp2 present (probe: all 10 pedal-only trials rejected, amp audio retained). Amp+cab entries apparently required when embedded present; `[pedal, amp(off), cab(off)]` variant still to confirm.
- Embedded **panel** params edited alone (loader overwrites from sigPath panel values).
- Some embedded params are no-ops or boolean-quantized (`bias.poweramp` p8/p9: no effect; p3/p4: identical audio at 0.1 and 0.9; `bias.preamp` p4, `bias.transformer` p0, `bias.poweramp` p1 flips: no effect). Treat unverified params as unmapped.

Plugin VST3 parameters `0`–`39` are dummy discrete (range 0,0) — knobs cannot be
set via pedalboard params; only `Bypass` is real. `reported_latency_samples` is
always 0. `load_preset(path)` is the only load path (`.vstpreset` file).

## 6. `.vststate` (VC2!) raw_state — do not use as template

Header `VC2!` + u32le XML length, then `<VST3PluginState><IComponent>SIZE.<payload>…`.
Payload is a non-standard base64 variant ('.' substituted) of the component stream.
Not needed: convert once via plugin (`raw_state =` file, then read `preset_data`)
and edit `.vstpreset` bytes directly (recipe §1).

## 7. Latency

Impulse onset ≠ correlation lag (clean: onset 18 vs correlation 30 samples @512).
Existing `latency.json` (clean 30, crunch 30, treadplate 35, metal 36) used
cross-correlation. Measure every chain template the same way; do not trust
impulse onset or `reported_latency_samples`.

## 8. Slot-map status (blueprint 24 slots)

| Slots | Mapping | Status |
|---|---|---|
| 0 gate threshold | NoiseGate p0 | **verified** (preset 10: threshold=0→p0=0, sens=10→p1=1.0, release=5→p2=0.53; p3 mode mute=1/reduction=0 per preset 18) |
| 1 comp gain | `FX2.LA2A` **p1** | **verified** (preset 11: gain 85/100→p1=0.845, peak_reduction 73/100→p2=0.725; p3 mode +10=0 / gain-reduction=0.5 / output+4=1.0; p0 unmapped) |
| 2–4 drive | per-pedal pN (below) | **verified** presets 05–09; TS9 insertion into a real rig = sigPath-only at position 1, scenes unchanged (verdict CONFIRMED) |
| 5–10 amp panel | §3 table | **verified** (re-confirmed by user gain min/max pair: only AmpHead p0 + embedded preamp p13 change) |
| 11 resonance/depth | `bias.poweramp` p6+p7 (pair) | strong continuous effects; pair hypothesis |
| 12 bright/sag | candidates `bias.preamp` p9/p22, `bias.poweramp` p11/p12 | unresolved (effect ≠ identity); note: '67 Blackface amp exposes **no Bright switch** in its panel (user report), so this may be amp-model-dependent or advanced-panel-only |
| 13 cab mic position | cab sigPath param **7** | **verified** by user micleft/micrigh pair (only cab p7 0→1 changes). p7 is a *symmetric* axis: v ≡ 1−v bit-identical audio, center ≠ edges (sweep-verified). Former p9 guess is a different continuous cab param (mic distance-ish). Embedded `bias.cab2` copies are ignored by the loader — sigPath cab params govern audio, no sync either way |
| 14–16 chorus | ChorusStereo p0/p1/p2 = treble/bass/intensity | **verified** (preset 13); p3=width, p4=rate exist but are not sampled |
| 17–19 delay | Delay p0/p1/p2 = time(×1000 ms)/feedback/level | **verified** (presets 14, 18); p3=tone, p4=bpm_sync (ON=0 per preset 14). Tape: Echoplex p0=input_vol, p1=sustain, p2=vol, p3=echo_time (0.50→264 ms; NOT ×1000), p4=treble, p5=bass, p6=pan, p7=bpm_sync (OFF=1 default; renderings force OFF). Digital Delay bpm_sync p4 also defaults OFF=1 in renderings |
| 20–22 reverb | DigitalReverb p0/p1/p2 = reverb/tone/length; AmbientReverb p0/p1/p2 = mix/liveness/decay | **verified** (presets 16–18); modes: DigitalReverb p3 plate=0.65/hall=0.55/chamber=0.45/room=0.35 (inferred from factory discrete sweep), AmbientReverb p3 plate=0/playmod=0.1/shimmer=0.2/shine=0.3/pherb=0.4 |
| — EQ4 module | FX2.EQ4 p0/p1/p2/p3 = low/middle/high/band4, dB=(v−0.5)×30 | **verified** (preset 12). Not the globalSettings EQ the renderer drives — see §8 note |
| 23 output trim | bottomBar outputLevel | fixed 0.5 at inference per blueprint |

Device → dspId representatives (no exact BIAS equivalents exist for some blueprint names):
`od_ts9`→FX2.TS9, `od_klon_bd`→FX2.KlonCentaur, `dist_ds1`→FX2.DsOne (**Boss DS-1**, formerly mislabeled `dist_rat`; the ProCo RAT "Mouse" is a BiasDistortion variant and is not captured),
`dist_metal`→FX2.Distortion (DistortionX: p0 treble, p1 mid, p2 mid_freq, p3 bass, p4 vol, p5 gain, p6 boost-switch), `fuzz_muff`→FX2.HarmonixBigMuff,
`comp_studio`→FX2.LA2A, `eq_param`→globalSettings 4-band EQ in the renderer (verified FX2.EQ4 module mapping is separate, see row above),
`mod_chorus`→FX2.ChorusStereo, `delay_digital`→FX2.Delay, `delay_tape`→FX2.Echoplex,
`reverb_plate`→FX2.DigitalReverb, `reverb_hall`→FX2.AmbientReverb, `gate_noise`→FX2.NoiseGate.

Per-pedal drive slot order (slots 2,3,4 → pN), verified presets 05–09:
TS9 drive/tone/level→p0/p1/p2; Klon gain/treble/output→p0/p1/p2;
**DS-1 tone/output/gain→p1/p0/p2**; Muff volume/tone/sustain→p0/p1/p2;
DistortionX slots map to p0/p1/p2 (treble/mid/mid_freq), remaining params at defaults.

Full verified tables, mode encodings, scaling rules, anomalies (cab mic
03/04, chorus "res", Echoplex time scaling), and the GlobalPresets bank
schema: see `VERIFIED_MAPPINGS.md`.

## 9. Golden rules for the renderer

1. Edit only `presetData` inner sigPath (+ embedded non-panel targets, + globalSettings EQ).
2. PG-style dumps, splice, fix **all five** size fields A–E.
3. After every `load_preset`, read back `preset_data`, parse, and assert dspIds/active/params match intent. Mismatch = render failure (retry fresh plugin / fail fast). Never render unverified state.
4. Deterministic per-render-index sampling (seeded by index) so crash-resume regenerates identical configs.
5. Measure chain latency by cross-correlation; align dry/wet to 0 lag.

## 10. User rig captures requested (export .json from BIAS editor → `rigs_from_user/`)

Received (bank-2 presets located on disk in `BIAS_FX2/GlobalPresets`, copied to `rigs_from_user/`; diffs via `rendering/rigdiff.py`, report in `rigs_from_user/DIFF_REPORT.md`):
- `mingain`/`maxgain` — control case, slot 5 gain re-confirmed.
- `micleft`/`micrigh` — slot 13 resolved to cab param 7 (see §8).
- `drive`/`no drive` — TS9 sigPath insertion at position 1 confirmed; scenes untouched in real files too.

Still wanted: resonance min/max if a UI knob exists on any amp; bright/sag pairs from an amp model that exposes those switches (Blackface does not); per-knob min/max pairs for pedals/FX in §8 Tier-2 if param-order confirmation is desired.

Already made: bank-2 pair (drive ON vs OFF, otherwise identical) — export both; diff isolates exactly what a drive module adds (sigPath entry, params, scenes presence).
Also helpful, same amp otherwise unchanged:
1. Cab mic position at min vs max (resolves slot 13).
2. Resonance knob (advanced amp panel, if present) at min vs max (resolves slot 11).
3. Bright switch OFF vs ON; Sag OFF vs ON if separate toggles exist (resolves slot 12).
4. TS9 Gain at min vs max, Level at min vs max (confirms pedal param order).
