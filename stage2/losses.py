"""Stage 2 perceptual + timbre + MERT embedding objective.

Implements the uncoupled objective from STAGE2_PLAN.md:
  1. Multi-resolution FDL (time-averaged log-STFT mean/std + 1D frequency Wasserstein)
  2. Multi-band modulation spectrum + <300 Hz low-end weighting
  3. Frozen Stage 1 MERT cosine distance (768-dim _encode + 128-dim contrastive_b)
  4. 60 Hz - 8.5 kHz bleed masking when scoring against BS-RoFormer-SW stems
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from rendering import config as render_config
from training import config as train_config
from training.model import DualStreamMERT


def rms_normalize(x: torch.Tensor, target_rms: float = 0.1) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-12)
    out = x * (target_rms / rms)
    peak = torch.amax(torch.abs(out), dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.where(peak > 0.98, out * (0.98 / peak), out)


class ToneMatchingObjective(nn.Module):
    """Scores candidate renders against a target guitar stem.

    Candidate audio must already be at ``self.sample_rate`` (the render sample
    rate, e.g. 22050 or 44100 Hz); the objective does not resample the input.
    """

    def __init__(
        self,
        mert_model: DualStreamMERT,
        target_stem_44k: torch.Tensor,
        device: torch.device,
        bleed_mask: bool = True,
        w_fdl: float = 1.0,
        w_mod: float = 1.0,
        w_mert: float = 2.0,
        sample_rate: int = 44100,
    ):
        super().__init__()
        self.device = device
        self.bleed_mask = bleed_mask
        self.w_fdl = w_fdl
        self.w_mod = w_mod
        self.w_mert = w_mert
        self.sample_rate = int(sample_rate)
        self.f_min = 60.0 if bleed_mask else 30.0
        self.f_max = 8500.0 if bleed_mask else 18000.0

        self.mert = mert_model.eval().to(device)
        for p in self.mert.parameters():
            p.requires_grad = False

        self.resampler_16k = torchaudio.transforms.Resample(
            self.sample_rate, train_config.SAMPLE_RATE
        ).to(device)

        self.fft_sizes = (512, 1024, 2048)
        self.windows: Dict[int, torch.Tensor] = {
            n: torch.hann_window(n, device=device) for n in self.fft_sizes
        }
        self.band_edges = ((60.0, 150.0), (150.0, 300.0), (300.0, 800.0),
                           (800.0, 2000.0), (2000.0, 4500.0), (4500.0, 8500.0))
        self.band_weights = (2.0, 2.0, 1.0, 1.0, 1.0, 0.75 if bleed_mask else 1.0)

        with torch.no_grad():
            tgt = rms_normalize(target_stem_44k.to(device).view(1, -1))
            if self.sample_rate != render_config.SAMPLE_RATE:
                tgt = torchaudio.transforms.Resample(render_config.SAMPLE_RATE, self.sample_rate).to(device)(tgt)
            self.tgt_fdl = self._extract_fdl_stats(tgt)
            self.tgt_mod = self._extract_mod_stats(tgt)
            self.tgt_mert = self._extract_mert_embs(tgt)

    def _extract_fdl_stats(self, wav: torch.Tensor):
        stats = []
        for n_fft in self.fft_sizes:
            hop = n_fft // 4
            spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=self.windows[n_fft], return_complex=True)
            mag = spec.abs().squeeze(0)  # (F, T)
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate).to(wav.device)
            mask = (freqs >= self.f_min) & (freqs <= self.f_max)
            mag_b = mag[mask]
            log_m = torch.log1p(mag_b * 100.0)
            mean_f = log_m.mean(dim=-1)
            std_f = log_m.std(dim=-1)
            pwr = (mag_b ** 2).mean(dim=-1)
            dist = pwr / (pwr.sum() + 1e-12)
            cdf = torch.cumsum(dist, dim=-1)
            stats.append((mean_f, std_f, cdf))
        return stats

    def _extract_mod_stats(self, wav: torch.Tensor):
        n_fft = 1024
        hop = 256
        spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=self.windows[n_fft], return_complex=True)
        pwr = spec.abs() ** 2
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate).to(wav.device)
        env_rate = self.sample_rate / float(hop)  # ~172.27 Hz
        band_envs = []
        for lo, hi in self.band_edges:
            m = (freqs >= lo) & (freqs < hi)
            band_rms = torch.sqrt(pwr[:, m, :].mean(dim=1) + 1e-12)
            band_envs.append(band_rms)
        envs = torch.stack(band_envs, dim=1)
        band_rel = envs.mean(dim=-1)
        band_rel = band_rel / (band_rel.sum(dim=-1, keepdim=True) + 1e-12)
        envs_centered = envs - envs.mean(dim=-1, keepdim=True)
        mod_fft = torch.fft.rfft(envs_centered, dim=-1).abs()
        mod_freqs = torch.fft.rfftfreq(envs.size(-1), d=1.0 / env_rate).to(wav.device)
        mod_mask = (mod_freqs >= 0.5) & (mod_freqs <= 30.0)
        mod_spec = mod_fft[:, :, mod_mask]
        mod_spec = mod_spec / (mod_spec.sum(dim=-1, keepdim=True) + 1e-12)
        if wav.size(0) == 1:
            return (band_rel.squeeze(0), mod_spec.squeeze(0))
        return (band_rel, mod_spec)

    def _extract_mert_embs(self, wav_44k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        wav_16k = self.resampler_16k(wav_44k)
        if wav_16k.size(-1) >= train_config.CLIP_SAMPLES:
            wav_16k = wav_16k[:, : train_config.CLIP_SAMPLES]
        else:
            wav_16k = F.pad(wav_16k, (0, train_config.CLIP_SAMPLES - wav_16k.size(-1)))
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda" and train_config.MIXED_PRECISION == "fp16")):
            pooled = self.mert._encode(wav_16k)
            proj = self.mert.contrastive_b(pooled)
        return F.normalize(pooled.float(), dim=-1), F.normalize(proj.float(), dim=-1)

    @torch.no_grad()
    def score_batch(self, cands: List[np.ndarray], w_fdl: Optional[float]=None, w_mod: Optional[float]=None, w_mert: Optional[float]=None) -> Dict[str, float]:
        if len(cands) == 1:
            return self.score(cands[0], w_fdl=w_fdl, w_mod=w_mod, w_mert=w_mert)
        max_len = max(len(c) for c in cands)
        padded = np.zeros((len(cands), max_len), dtype=np.float32)
        for i, c in enumerate(cands):
            padded[i, :len(c)] = c
        wav = rms_normalize(torch.from_numpy(padded).to(self.device))
        loss_fdl = 0.0
        freqs_cache = {}
        for n_fft in self.fft_sizes:
            hop = n_fft // 4
            spec = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=self.windows[n_fft], return_complex=True)
            mag = spec.abs()
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate).to(wav.device)
            mask = (freqs >= self.f_min) & (freqs <= self.f_max)
            mag_b = mag[:, mask, :]
            log_m = torch.log1p(mag_b * 100.0)
            mean_f = log_m.mean(dim=-1)
            std_f = log_m.std(dim=-1)
            pwr = (mag_b ** 2).mean(dim=-1)
            dist = pwr / (pwr.sum(dim=-1, keepdim=True) + 1e-12)
            cdf = torch.cumsum(dist, dim=-1)
            tm, ts, tc = self.tgt_fdl[self.fft_sizes.index(n_fft)]
            loss_fdl += (F.l1_loss(mean_f, tm.unsqueeze(0).expand_as(mean_f)) + F.l1_loss(std_f, ts.unsqueeze(0).expand_as(std_f)) + 5.0 * F.l1_loss(cdf, tc.unsqueeze(0).expand_as(cdf))).item()
        loss_fdl /= len(self.fft_sizes)
        c_rel, c_mod = self._extract_mod_stats(wav)
        t_rel, t_mod = self.tgt_mod
        if c_mod.size(-1) != t_mod.size(-1):
            c_mod = F.interpolate(c_mod, size=t_mod.size(-1), mode='linear', align_corners=False)
            c_mod = c_mod / (c_mod.sum(dim=-1, keepdim=True) + 1e-12)
        bw = torch.tensor(self.band_weights, device=self.device)
        loss_mod = float((bw.unsqueeze(0) * torch.abs(c_rel - t_rel.unsqueeze(0))).sum(dim=-1).mean().item() + (bw.view(1, -1, 1) * torch.abs(c_mod - t_mod.unsqueeze(0))).mean().item() * 10.0)
        c_pool, c_proj = self._extract_mert_embs(wav)
        t_pool, t_proj = self.tgt_mert
        loss_mert = float(0.5 * ((1.0 - (c_pool * t_pool).sum(dim=-1)).mean().item() + (1.0 - (c_proj * t_proj).sum(dim=-1)).mean().item()))
        wf = self.w_fdl if w_fdl is None else w_fdl
        wm = self.w_mod if w_mod is None else w_mod
        we = self.w_mert if w_mert is None else w_mert
        total = wf * loss_fdl + wm * loss_mod + we * loss_mert
        return {'total': total, 'fdl': loss_fdl, 'mod': loss_mod, 'mert': loss_mert}

    @torch.no_grad()
    def score(
        self,
        cand: np.ndarray,
        w_fdl: Optional[float] = None,
        w_mod: Optional[float] = None,
        w_mert: Optional[float] = None,
    ) -> Dict[str, float]:
        wav = rms_normalize(torch.from_numpy(cand).to(self.device).view(1, -1))

        cand_fdl = self._extract_fdl_stats(wav)
        loss_fdl = 0.0
        for (cm, cs, cc), (tm, ts, tc) in zip(cand_fdl, self.tgt_fdl):
            loss_fdl += (F.l1_loss(cm, tm) + F.l1_loss(cs, ts) + 5.0 * F.l1_loss(cc, tc)).item()
        loss_fdl /= len(self.fft_sizes)

        c_rel, c_mod = self._extract_mod_stats(wav)
        t_rel, t_mod = self.tgt_mod
        if c_mod.size(-1) != t_mod.size(-1):
            c_mod = F.interpolate(c_mod.unsqueeze(0), size=t_mod.size(-1), mode='linear', align_corners=False).squeeze(0)
            c_mod = c_mod / (c_mod.sum(dim=-1, keepdim=True) + 1e-12)
        bw = torch.tensor(self.band_weights, device=self.device)
        loss_mod = float(
            (bw * torch.abs(c_rel - t_rel)).sum().item()
            + (bw.unsqueeze(-1) * torch.abs(c_mod - t_mod)).mean().item() * 10.0
        )

        c_pool, c_proj = self._extract_mert_embs(wav)
        t_pool, t_proj = self.tgt_mert
        loss_mert = float(0.5 * ((1.0 - (c_pool * t_pool).sum()).item() + (1.0 - (c_proj * t_proj).sum()).item()))

        wf = self.w_fdl if w_fdl is None else w_fdl
        wm = self.w_mod if w_mod is None else w_mod
        we = self.w_mert if w_mert is None else w_mert
        total = wf * loss_fdl + wm * loss_mod + we * loss_mert
        return {"total": total, "fdl": loss_fdl, "mod": loss_mod, "mert": loss_mert}