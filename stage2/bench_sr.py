"""Benchmark render speed and spectral/MERT fidelity at 44100 vs 22050 Hz.

Renders 5 Pass-4 test specs at both sample rates using ``WindowsRenderPool``
in ``stage2/.tmp``. Never writes to GlobalPresets, ``renders_v52/``, or
``dataset_ready/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from rendering import config as render_config
from rendering.preset import Catalog, PresetBuilder
from stage2.render_worker import WindowsRenderPool
from stage2.losses import rms_normalize
from training.model import DualStreamMERT
from training import config as train_config


def _build_test_specs(rng: np.random.Generator) -> list:
    amps = ["clean_blackface", "crunch_lead800", "highgain_treadplate", "metal_satan", "clean_blackface"]
    specs = []
    for i, amp in enumerate(amps):
        slots = rng.uniform(0.1, 0.9, size=22).astype(np.float64)
        slots[21] = 0.5
        rig = {
            "amp": amp,
            "gate": bool(i % 2 == 0),
            "comp": "comp_studio" if i % 3 == 0 else None,
            "drive": "od_ts9" if i % 2 == 0 else None,
            "post_eq": False,
            "chorus": None,
            "delay": "delay_digital",
            "reverb": "reverb_plate",
        }
        specs.append({"rig_ids": rig, "slots": [float(v) for v in slots], "aux": {}})
    return specs


def _find_di() -> Path:
    di_dir = render_config.DI_ROOT
    for cat in ("chugs", "chords", "lead"):
        clips = sorted((di_dir / cat).glob("*.wav"))
        if clips:
            return clips[0]
    clips = sorted(di_dir.rglob("*.wav"))
    if not clips:
        raise FileNotFoundError(f"No DI clips found under {di_dir}")
    return clips[0]


def _spectral_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of multi-resolution log-magnitude STFT spectra."""
    sims = []
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        window = torch.hann_window(n_fft)
        sa = torch.stft(torch.from_numpy(a).view(1, -1), n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs().squeeze(0)
        sb = torch.stft(torch.from_numpy(b).view(1, -1), n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs().squeeze(0)
        la = torch.log1p(sa * 100.0).flatten()
        lb = torch.log1p(sb * 100.0).flatten()
        sim = float(F.cosine_similarity(la.unsqueeze(0), lb.unsqueeze(0)).squeeze(0))
        sims.append(sim)
    return float(np.mean(sims))


def _load_checkpoint_model(device: torch.device):
    ckpt_paths = [
        train_config.ROOT / "training" / "checkpoints_ft" / "best.pt",
        train_config.CHECKPOINT_DIR / "best.pt",
    ]
    for p in ckpt_paths:
        if p.exists():
            model = DualStreamMERT(gradient_checkpointing=False).to(device)
            ckpt = torch.load(str(p), map_location=device, weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
            model.load_state_dict(sd)
            model.eval()
            return model, p
    return None, None


def main() -> int:
    scratch = Path("stage2") / ".tmp"
    scratch.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(52)
    specs = _build_test_specs(rng)
    di_path = _find_di()
    device = torch.device("cpu")

    print(f"[bench_sr] using DI: {di_path}", flush=True)
    print(f"[bench_sr] scratch dir: {scratch.resolve()}", flush=True)

    mert_model, ckpt_path = _load_checkpoint_model(device)
    if mert_model is None:
        print("[bench_sr] no Stage 1 checkpoint found; MERT fidelity skipped", flush=True)
    else:
        print(f"[bench_sr] MERT model loaded from {ckpt_path}", flush=True)

    results = {}
    for render_sr in (44100, 22050):
        t0 = time.perf_counter()
        wets = []
        with WindowsRenderPool(scratch, recycle_every=12) as pool:
            # Warmup render (1 render) to absorb BIAS FX 2 startup overhead.
            pool.render_multi(specs[0], [di_path], render_sr=render_sr)
            for i, spec in enumerate(specs):
                wet, slices = pool.render_multi(spec, [di_path], render_sr=render_sr)
                seg = wet[slices[0][0]:slices[0][0] + slices[0][1]]
                wets.append(seg)
        elapsed = time.perf_counter() - t0
        results[render_sr] = {"elapsed": elapsed, "wets": wets}
        print(f"[bench_sr] sr={render_sr}: 5 renders in {elapsed:.2f}s ({elapsed/5:.3f}s each)", flush=True)

    t44 = results[44100]["elapsed"]
    t22 = results[22050]["elapsed"]
    speedup = t44 / max(t22, 1e-9)
    print(f"[bench_sr] speedup 44100->22050: {speedup:.2f}x", flush=True)

    resampler = torchaudio.transforms.Resample(22050, 44100)
    print(f"[bench_sr] spectral similarity (44100 vs 22050 upsampled):", flush=True)
    for i in range(5):
        w44 = results[44100]["wets"][i]
        w22 = results[22050]["wets"][i]
        w22_up = resampler(torch.from_numpy(w22).view(1, -1)).numpy().ravel()
        n = min(len(w44), len(w22_up))
        sim = _spectral_similarity(w44[:n], w22_up[:n])
        print(f"  spec {i}: spectral_sim={sim:.4f}", flush=True)

    if mert_model is not None:
        resampler_16k = torchaudio.transforms.Resample(44100, train_config.SAMPLE_RATE)
        print(f"[bench_sr] MERT embedding similarity (44100 vs 22050 upsampled):", flush=True)
        for i in range(5):
            w44 = results[44100]["wets"][i]
            w22 = results[22050]["wets"][i]
            w22_up = resampler(torch.from_numpy(w22).view(1, -1)).numpy().ravel()
            n = min(len(w44), len(w22_up))
            a = rms_normalize(resampler_16k(torch.from_numpy(w44[:n]).view(1, -1)))
            b = rms_normalize(resampler_16k(torch.from_numpy(w22_up[:n]).view(1, -1)))
            with torch.no_grad():
                ea = F.cosine_similarity(mert_model._encode(a).flatten().unsqueeze(0),
                                         mert_model._encode(b).flatten().unsqueeze(0)).squeeze(0)
            print(f"  spec {i}: mert_sim={float(ea):.4f}", flush=True)

    report = {
        "speedup_44100_to_22050": speedup,
        "elapsed_44100": t44,
        "elapsed_22050": t22,
    }
    (scratch / "bench_sr_report.json").write_text(json.dumps(report, indent=2))
    print(f"[bench_sr] report written to {scratch / 'bench_sr_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
