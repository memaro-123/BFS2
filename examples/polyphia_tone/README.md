# Example: Polyphia — "The Worst"

End-to-end Stage 1 + Stage 2 tone match output.

- **Winning Rig:** `{'amp': 'crunch_lead800', 'gate': False, 'comp': None, 'drive': 'od_klon_bd', 'post_eq': True, 'chorus': None, 'delay': None, 'reverb': 'reverb_plate'}`
- **Final Loss:** `1.6693`
- **Stage 1 top amp:** `crunch_lead800` (0.5648), `clean_blackface` (0.2541), `highgain_treadplate` (0.1116)
- **Stage 1 top drive:** `od_klon_bd` (0.3185), `__none__` (0.2839), `od_ts9` (0.2513)
- **Files:**
  - `polyphia_tone_result.json` — Stage 1 `p0` predictions, full optimization trace, and final 22-slot vector.
  - `preset_data.json` — Exported BIAS FX 2 `liveSigPath` preset JSON.
  - `preset_meta.json` — BIAS FX 2 preset metadata.
