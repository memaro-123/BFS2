# Speed Optimization Patches

Apply the following speed optimizations across `rendering/`, `stage2/`, and `training/`. Keep all tensor shapes, file formats, hyperparameters, and function signatures compatible with existing callers.

## 1. `rendering/audio.py` — Replace Python dot-product loop with FFT cross-correlation

```diff
--- a/rendering/audio.py
+++ b/rendering/audio.py
@@ -2,6 +2,7 @@
 import os
 import tempfile
 import numpy as np
+from scipy.signal import correlate
 import soundfile as sf
 from . import config
 MAX_LAG = 2047
@@ -39,11 +40,8 @@
             raise RuntimeError(f'lag probe correlation too weak ({peak / denom:.3f})')
         return lag
 def _fft_correlation(dry, wet):
-    out = np.empty(MAX_LAG + 1, dtype=np.float64)
-    nd = len(dry)
-    for k in range(MAX_LAG + 1):
-        out[k] = float(np.dot(dry, wet[k:k + nd]))
-    return out
+    corr = correlate(wet, dry, mode='valid', method='fft')
+    return np.asarray(corr[:MAX_LAG + 1], dtype=np.float64)
 def render_aligned(host, dry_mono, sample_rate, lag):
     gain = float(10 ** (config.GAIN_DB / 20.0))
     x = np.asarray(dry_mono, dtype=np.float32).reshape(-1)
```

## 2. `rendering/runner.py` — Increase `BATCH_RENDER_LIMIT` from 10 to 50

```diff
--- a/rendering/runner.py
+++ b/rendering/runner.py
@@ -9,7 +9,7 @@
 from . import audio as audio_mod
 from . import config, manifest as manifest_mod, sampling
 from .preset import Catalog, PresetBuilder
-BATCH_RENDER_LIMIT = 10
+BATCH_RENDER_LIMIT = 50
 MAX_ATTEMPTS = 5
 BACKOFF = [1, 2, 4, 8]
 def load_pools(di_root=None):
```

## 3. `stage2/losses.py` — Add `score_batch`

```diff
--- a/stage2/losses.py
+++ b/stage2/losses.py
@@ -1,5 +1,5 @@
 from __future__ import annotations
-from typing import Dict, Optional, Tuple
+from typing import Dict, List, Optional, Tuple
 import numpy as np
 import torch
 import torch.nn as nn
@@ -34,11 +34,12 @@
         return stats
     def _extract_mod_stats(self, wav: torch.Tensor):
         n_fft = 1024
         hop = 256
         spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=self.windows[n_fft], return_complex=True)
-        pwr = spec.abs().squeeze(0) ** 2
+        pwr = spec.abs() ** 2
         freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate).to(wav.device)
         env_rate = self.sample_rate / float(hop)
         band_envs = []
         for lo, hi in self.band_edges:
             m = (freqs >= lo) & (freqs < hi)
-            band_rms = torch.sqrt(pwr[m].mean(dim=0) + 1e-12)
+            band_rms = torch.sqrt(pwr[:, m, :].mean(dim=1) + 1e-12)
             band_envs.append(band_rms)
-        envs = torch.stack(band_envs, dim=0)
+        envs = torch.stack(band_envs, dim=1)
         band_rel = envs.mean(dim=-1)
-        band_rel = band_rel / (band_rel.sum() + 1e-12)
+        band_rel = band_rel / (band_rel.sum(dim=-1, keepdim=True) + 1e-12)
         envs_centered = envs - envs.mean(dim=-1, keepdim=True)
         mod_fft = torch.fft.rfft(envs_centered, dim=-1).abs()
         mod_freqs = torch.fft.rfftfreq(envs.size(-1), d=1.0 / env_rate).to(wav.device)
         mod_mask = (mod_freqs >= 0.5) & (mod_freqs <= 30.0)
-        mod_spec = mod_fft[:, mod_mask]
+        mod_spec = mod_fft[:, :, mod_mask]
         mod_spec = mod_spec / (mod_spec.sum(dim=-1, keepdim=True) + 1e-12)
-        return (band_rel, mod_spec)
+        if wav.size(0) == 1:
+            return (band_rel.squeeze(0), mod_spec.squeeze(0))
+        return (band_rel, mod_spec)
     def _extract_mert_embs(self, wav_44k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
         wav_16k = self.resampler_16k(wav_44k)
         if wav_16k.size(-1) >= train_config.CLIP_SAMPLES:
             wav_16k = wav_16k[:, :train_config.CLIP_SAMPLES]
         else:
             wav_16k = F.pad(wav_16k, (0, train_config.CLIP_SAMPLES - wav_16k.size(-1)))
         with torch.amp.autocast('cuda', enabled=self.device.type == 'cuda' and train_config.MIXED_PRECISION == 'fp16'):
             pooled = self.mert._encode(wav_16k)
             proj = self.mert.contrastive_b(pooled)
         return (F.normalize(pooled.float(), dim=-1), F.normalize(proj.float(), dim=-1))
+    @torch.no_grad()
+    def score_batch(self, cands: List[np.ndarray], w_fdl: Optional[float]=None, w_mod: Optional[float]=None, w_mert: Optional[float]=None) -> Dict[str, float]:
+        if len(cands) == 1:
+            return self.score(cands[0], w_fdl=w_fdl, w_mod=w_mod, w_mert=w_mert)
+        max_len = max(len(c) for c in cands)
+        padded = np.zeros((len(cands), max_len), dtype=np.float32)
+        for i, c in enumerate(cands):
+            padded[i, :len(c)] = c
+        wav = rms_normalize(torch.from_numpy(padded).to(self.device))
+        loss_fdl = 0.0
+        freqs_cache = {}
+        for n_fft in self.fft_sizes:
+            hop = n_fft // 4
+            spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=self.windows[n_fft], return_complex=True)
+            mag = spec.abs()
+            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate).to(wav.device)
+            mask = (freqs >= self.f_min) & (freqs <= self.f_max)
+            mag_b = mag[:, mask, :]
+            log_m = torch.log1p(mag_b * 100.0)
+            mean_f = log_m.mean(dim=-1)
+            std_f = log_m.std(dim=-1)
+            pwr = (mag_b ** 2).mean(dim=-1)
+            dist = pwr / (pwr.sum(dim=-1, keepdim=True) + 1e-12)
+            cdf = torch.cumsum(dist, dim=-1)
+            tm, ts, tc = self.tgt_fdl[self.fft_sizes.index(n_fft)]
+            loss_fdl += (F.l1_loss(mean_f, tm.unsqueeze(0).expand_as(mean_f)) + F.l1_loss(std_f, ts.unsqueeze(0).expand_as(std_f)) + 5.0 * F.l1_loss(cdf, tc.unsqueeze(0).expand_as(cdf))).item()
+        loss_fdl /= len(self.fft_sizes)
+        c_rel, c_mod = self._extract_mod_stats(wav)
+        t_rel, t_mod = self.tgt_mod
+        if c_mod.size(-1) != t_mod.size(-1):
+            c_mod = F.interpolate(c_mod, size=t_mod.size(-1), mode='linear', align_corners=False)
+            c_mod = c_mod / (c_mod.sum(dim=-1, keepdim=True) + 1e-12)
+        bw = torch.tensor(self.band_weights, device=self.device)
+        loss_mod = float((bw.unsqueeze(0) * torch.abs(c_rel - t_rel.unsqueeze(0))).sum(dim=-1).mean().item() + (bw.view(1, -1, 1) * torch.abs(c_mod - t_mod.unsqueeze(0))).mean().item() * 10.0)
+        c_pool, c_proj = self._extract_mert_embs(wav)
+        t_pool, t_proj = self.tgt_mert
+        loss_mert = float(0.5 * ((1.0 - (c_pool * t_pool).sum(dim=-1)).mean().item() + (1.0 - (c_proj * t_proj).sum(dim=-1)).mean().item()))
+        wf = self.w_fdl if w_fdl is None else w_fdl
+        wm = self.w_mod if w_mod is None else w_mod
+        we = self.w_mert if w_mert is None else w_mert
+        total = wf * loss_fdl + wm * loss_mod + we * loss_mert
+        return {'total': total, 'fdl': loss_fdl, 'mod': loss_mod, 'mert': loss_mert}
     @torch.no_grad()
     def score(self, cand: np.ndarray, w_fdl: Optional[float]=None, w_mod: Optional[float]=None, w_mert: Optional[float]=None) -> Dict[str, float]:
         wav = rms_normalize(torch.from_numpy(cand).to(self.device).view(1, -1))
```

## 4. `stage2/optimize.py` — Cache resampler, raise recycle_every, use score_batch

```diff
--- a/stage2/optimize.py
+++ b/stage2/optimize.py
@@ -24,9 +24,13 @@
     model.load_state_dict(sd)
     model.eval()
     return model
+_STAGE1_RESAMPLER: Optional[torchaudio.transforms.Resample] = None
 @torch.no_grad()
 def predict_stage1(model: DualStreamMERT, mix_44k: np.ndarray, stem_44k: np.ndarray, device: torch.device) -> Tuple[Dict[str, List[Tuple[str, float]]], np.ndarray]:
-    resampler = torchaudio.transforms.Resample(render_config.SAMPLE_RATE, train_config.SAMPLE_RATE)
+    global _STAGE1_RESAMPLER
+    if _STAGE1_RESAMPLER is None:
+        _STAGE1_RESAMPLER = torchaudio.transforms.Resample(render_config.SAMPLE_RATE, train_config.SAMPLE_RATE)
+    resampler = _STAGE1_RESAMPLER
     a = rms_normalize(resampler(torch.from_numpy(mix_44k)).view(1, -1))
     b = rms_normalize(resampler(torch.from_numpy(stem_44k)).view(1, -1))
     a = F.pad(a, (0, train_config.CLIP_SAMPLES - a.size(-1))) if a.size(-1) < train_config.CLIP_SAMPLES else a[:, :train_config.CLIP_SAMPLES]
@@ -307,7 +311,7 @@
     polish_obj = objective if render_sr == render_config.SAMPLE_RATE else ToneMatchingObjective(model, torch.from_numpy(stem_44k), device=device, bleed_mask=bleed_mask, w_fdl=w_fdl, w_mod=w_mod, w_mert=w_mert, sample_rate=render_config.SAMPLE_RATE)
     history: List[dict] = []
     rng = np.random.default_rng(seed)
-    with ParallelRenderPool(out_dir / '.tmp', num_workers=workers, win_python=win_python, recycle_every=12) as pool:
+    with ParallelRenderPool(out_dir / '.tmp', num_workers=workers, win_python=win_python, recycle_every=64) as pool:
         def score_with_weights(raw_parts: Dict[str, float], slots: np.ndarray, p0_ref: np.ndarray, bounds: Dict[int, Tuple[float, float]], weights: Tuple[float, float, float]) -> Dict[str, float]:
             wf, wm, we = weights
             total = wf * raw_parts['fdl'] + wm * raw_parts['mod'] + we * raw_parts['mert']
@@ -342,8 +346,8 @@
             if to_render:
                 rendered = pool.render_batch_multi([(x[2], x[7]) for x in to_render], render_sr=sr)
Use code with caution.
for (idx, h, spec, s_clamped, dev_norm, eq_p, bounds, _dis), (wet, slices) in zip(to_render, rendered):
- parts = [obj.score(wet[st:st + ln], w_fdl=weights[0], w_mod=weights[1], w_mert=weights[2]) for st, ln in slices]
- raw_avg = {k: float(np.mean([p[k] for p in parts])) for k in ('fdl', 'mod', 'mert')}
+ segs = [wet[st:st + ln] for st, ln in slices]
+ raw_avg = obj.score_batch(segs, w_fdl=weights[0], w_mod=weights[1], w_mert=weights[2])
mets = score_with_weights(raw_avg, s_clamped, p0_ref, bounds, weights)
entry = {'hash': h, 'rig_ids': spec['rig_ids'], 'slots': [float(v) for v in s_clamped], 'device_params': dev_norm, 'eq_params': [float(v) for v in eq_p], 'metrics': mets, 'cached': False}
cache[h] = entry
```

## 5. `training/data.py` — soxr resampling + int16 cache + shared pitch-shift

```diff
--- a/training/data.py
+++ b/training/data.py
@@ -148,6 +148,8 @@
 _RESAMPLERS: Dict[Tuple[int, int], torchaudio.transforms.Resample] = {}
 _PITCH_SHIFT_WINDOWS: Dict[int, torch.Tensor] = {}
 _BACKING_CACHE: Dict[Tuple[str, Optional[int], int], Tuple[List[np.ndarray], List[float]]] = {}
+_WAV_INT16_CACHE: Dict[Tuple[str, int], np.ndarray] = {}
+_MAX_WAV_CACHE_ITEMS: int = 25000
 _NP_RNG: Optional[np.random.Generator] = None
 _NP_RNG_PID: int = -1
 def _get_resampler(orig_sr: int, target_sr: int) -> torchaudio.transforms.Resample:
@@ -191,8 +193,11 @@
 backing = backing.mean(axis=1)
 backing = np.ascontiguousarray(backing, dtype=np.float32)
 if sr != target_sr:
- resampler = _get_resampler(sr, target_sr)
- backing = resampler(torch.from_numpy(backing)).numpy()
+ if _soxr is not None:
+ backing = np.ascontiguousarray(_soxr.resample(backing, sr, target_sr, quality='HQ'), dtype=np.float32)
+ else:
+ resampler = _get_resampler(sr, target_sr)
+ backing = resampler(torch.from_numpy(backing)).numpy()
 if clip_samples is not None:
 if len(backing) < clip_samples:
 padded = np.zeros(clip_samples, dtype=np.float32)
@@ -206,13 +211,23 @@
 _BACKING_CACHE[key] = result
 return result
 def load_wav_mono(path: Path, target_sr: int=train_config.SAMPLE_RATE) -> np.ndarray:
+ cache_key = (str(path), int(target_sr))
+ cached = _WAV_INT16_CACHE.get(cache_key)
+ if cached is not None:
+ return cached.astype(np.float32) * (1.0 / 32768.0)
 waveform, sr = sf.read(str(path), dtype='float32', always_2d=False)
 if waveform.ndim > 1:
 waveform = waveform.mean(axis=1)
 waveform = np.ascontiguousarray(waveform, dtype=np.float32)
 if sr != target_sr:
- resampler = _get_resampler(sr, target_sr)
- waveform = resampler(torch.from_numpy(waveform)).numpy()
+ if _soxr is not None:
+ waveform = np.ascontiguousarray(_soxr.resample(waveform, sr, target_sr, quality='HQ'), dtype=np.float32)
+ else:
+ resampler = _get_resampler(sr, target_sr)
+ waveform = resampler(torch.from_numpy(waveform)).numpy()
+ if len(_WAV_INT16_CACHE) < _MAX_WAV_CACHE_ITEMS:
+ clipped = np.clip(waveform * 32768.0, -32768.0, 32767.0).astype(np.int16)
+ _WAV_INT16_CACHE[cache_key] = clipped
 return waveform
 def _is_readable_wav(path: Path) -> bool:
 try:
@@ -323,11 +338,14 @@
 if self.augment and self._backing_clips:
 snr = self.rng.uniform(*train_config.MIX_SNR_DB)
 audio_a = _mix_with_backing_bank(guitar, self._backing_clips, self._backing_powers, snr, self.rng)
- audio_a = self._augment_audio(audio_a)
 if self.augment and self.rng.random() < train_config.STEM_DEGRADATION_P:
+ audio_a = self._augment_audio(audio_a)
 audio_b = audio_a.copy()
- elif not self.augment:
- audio_b = audio_a.copy()
 else:
- audio_b = guitar if self.augment else guitar.copy()
- audio_b = self._augment_audio(audio_b)
+ audio_b = guitar if self.augment else guitar.copy()
+ audio_b = self._augment_audio(audio_b)
+ audio_a = self._augment_audio(audio_a)
 label_row = self._rig_labels_arr[idx]
 rig_labels = {comp: torch.tensor(int(label_row[j]), dtype=torch.long) for j, comp in enumerate(self._components)}
 slots = self.slots_arr[idx]
```

After applying these diffs, verify imports and run a quick sanity check (`python -c "import rendering.audio, stage2.losses, stage2.optimize, training.data; print('OK')"`).
