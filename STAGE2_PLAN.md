# Stage 2 — Black-Box Optimization Plan

## Decision: Bayesian optimization (BO)

Use BO over coordinate descent / grid search because each BIAS FX render costs ~5s and the space is up to 21 active continuous slots (`NUM_SLOTS = 22`, slot 21 fixed at `0.5`). BO is sample-efficient: it models the loss landscape with a Gaussian Process surrogate and queries the knob setting with the best expected improvement (exploration vs exploitation).

## Objective function

For a candidate knob vector `x` (22 values, slot 21 fixed `0.5`):
1. Build `.vstpreset` via `rendering.preset.PresetBuilder.build_pass4` (no file copy beyond the worker temp preset).
2. Load preset into `rendering.audio.Host`, render matched calibration DI clip(s) (default 1 clip, configurable via `--di` / `--num-di`) through BIAS FX (`render_aligned`).
3. Score rendered wet audio vs target guitar stem (`BS-RoFormer-SW`):
   - Multi-part uncoupled spectral objective:
     - Time-averaged spectral statistics & frequency distribution loss (FDL / 1D spectral optimal transport): multi-resolution log-magnitude Mel/STFT statistics (mean and std across time frames) + 1D Wasserstein distance over frequency energy distributions so EQ tilt, cabinet resonance, and distortion harmonics match regardless of riff alignment (Ni et al., CVPR 2024, https://arxiv.org/abs/2402.18192).
     - Envelope modulation spectrum & low-frequency band weighting: multi-band RMS amplitude envelopes + modulation spectrum distance, extra weighting on low-frequency spectral/mod bands (<300 Hz) so time-based parameters (delay time/feedback/mix, reverb decay/mix, mod LFO rate/depth) and palm-muted low-end chugs converge without note-for-note alignment (Salimi et al., IEEE TASLP 2025, https://arxiv.org/abs/2506.22628).
     - Frozen Stage 1 MERT timbre embedding cosine loss: cosine distance (`1 - cos_sim`) in frozen Stage 1 MERT-v1-95M embedding space (768-dim `_encode` pooled embedding + 128-dim `contrastive_b` projection), leveraging riff-invariant InfoNCE training (Steinmetz et al., ISMIR 2024 ST-ITO, https://arxiv.org/abs/2410.21233; Chen et al., ISMIR 2024, https://arxiv.org/abs/2407.10646).
     - High-frequency bleed masking: band-limit spectral comparisons to 60 Hz – 8.5 kHz when scoring against separated stems (`BS-RoFormer-SW`) so cymbal bleed/phase smearing doesn't corrupt amp presence/treble knobs.
   - Combined loss = weighted sum of FDL, modulation-spectrum loss, MERT cosine distance, plus soft L2 prior around `p0`.
4. Return scalar loss to BO.

## Avoiding artifact duplication

**Do not copy WAVs, presets, or renders unnecessarily.** The pipeline reuses existing rendering infra:

- **Presets:** built in-memory from `Template(bytes)` + `build_preset`, written once to a single temp file per worker PID. No per-candidate preset files.
- **Audio:** render to a single reusable scratch WAV path per run; compute metrics in-memory. Write only the final best preset via `export_global_preset_bank` — no per-candidate WAV archive.
- **DI source:** reuse existing `dataset_ready/di_clips`; do not regenerate or reshape data.
- **Cache:** memoize rendered losses by `(rig_sig, rounded_knobs)` hash so repeated/identical candidates don't re-render. Persist cache to a single JSON file under `stage2/outputs/` (not in `dataset_ready/` or `renders_v52/`).
- **Output:** only the optimized `.vstpreset` bank + a small JSON log of (knobs, loss) history. Nothing written to `renders_v52/` or `dataset_ready/`.

## BO loop

```
target_stem = separate_guitar_bs_roformer_sw(target_song)
rig_candidates, p0 = stage1_predict(target_song, target_stem)  # 22 slots
best_rig = screen_top_k_rigs(rig_candidates, p0)  # Option 2: top-k screen
cache = load_loss_cache()
for iteration in range(max_iter):
    x_next = optimizer.ask(cache)  # GP-EI proposes next active-slot vector
    if hash(x_next) in cache: continue
    loss = render_and_score(best_rig, x_next)  # recyclable Windows worker (~5s)
    cache[hash(x_next)] = loss
    optimizer.tell(x_next, loss)
    if loss < best_loss: save_best(x_next, loss)
save_loss_cache(cache)
export_global_preset_bank(best_rig, best_knobs)
```

## BO constraints (~5s/render latency, ~30-60 evaluations)

-- **Active-slot masking:** freeze inactive slots determined by Stage 1 discrete routing predictions (e.g., lock slots 14-16 when `mod==none`, lock slots 02-04 when `drive==none`); BO only optimizes the active 8-14 continuous dimensions.
+- **Active-slot masking (22-slot layout):** freeze inactive slots determined by discrete routing (`drive` 2–4, `amp` 5–11, `chorus`/`mod` 12–14, `delay` 15–17, `reverb` 18–20; `gate` 0 and `comp` 1 from `PASS4_TEMPLATES[amp]`; `slot 21` fixed `0.5`); BO only optimizes the active ~8–15 continuous dimensions.
+- **Cab mic symmetry clamping:** clamp `slot 11` (`p7`) to `[0.20, 0.50]` since `v` and `1 - v` produce bit-identical audio.
- **Trust-region clamping & Gaussian prior regularization around p0:** restrict BO bounds to a local hypercube around Stage 1 warm-start p0 (`[max(0, p0-delta), min(1, p0+delta)]`, delta=0.25) + soft L2 prior penalty `lambda * ||p - p0||^2` to prevent drifting into unrealistic combinations (Han et al., 2025, https://www.alphaxiv.org/abs/2505.11315).
-- **Coupled gain-staging guardrails & style-matched calibration DI:** hard musical bounds during BO candidate sampling (e.g., overdrive gain <= 0.30 with output >= 0.70 when boosting high-gain amps, cap bass <= 0.55 on `metal_satan`); automatically select/weight user's calibration DI clip (clean / crunch / high-gain palm-mute) to match Stage 1 predicted amp class.
+- **Coupled gain-staging guardrails & style-matched calibration DI:** hard musical bounds from `rendering/config.py` (`AMP_GAIN_BOUNDS`, `BASS_BOUNDS_METAL_SATAN`, `BOOST_DRIVE_BOUNDS`, `DELAY_MIX_CAP_HIGHGAIN`, `REVERB_MIX_CAP_HIGHGAIN`); automatically select 1 style-matched calibration DI clip (or `--di` / `--num-di`) from `PASS4_TEMPLATES[amp]["matched"]`.
+- **Worker recycling:** recycle the Windows BIAS FX 2 `Host` subprocess every ~12 renders (preserving `lag_cache`) to avoid per-process BIAS FX 2 latency decay (`3.9s -> 11s+`).

## Files

- New: `stage2/__init__.py`, `stage2/__main__.py`, `stage2/separation.py`, `stage2/losses.py`, `stage2/render_worker.py`, `stage2/optimize.py`, `stage2/cli.py`
- New: `scripts/prepare_roformer_stems.py` (offline `BS-RoFormer-SW` separation for Passes 1 & 4)
- Reuse: `rendering.audio.Host`, `rendering.preset.PresetBuilder`, `rendering.preset.export_global_preset_bank`, `training.model.DualStreamMERT`

## Constraints from watchdog

- Do not modify/delete/regenerate any data under `dataset_ready/` or `renders_v52/`.
- Preserve `reset=True` and `BUFFER_SIZE = 512` in all BIAS FX 2 renders.
- All hard constraints from the Stage 1 watchdog apply to any shared rendering code.
