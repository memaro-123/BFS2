"""Stage 1 warm-start + confidence-aware screening + Block-Coordinate ARD GP-EI BO."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats.qmc import Sobol

from rendering import config as render_config
from rendering.preset import Catalog, PresetBuilder, export_global_preset_bank, get_inner, split_preset
from training import config as train_config
from training.data import rig_ids_to_active_mask
from training.model import DualStreamMERT
from .losses import ToneMatchingObjective, rms_normalize
from .preset_ext import build_stage2_preset, template_has_param
from .render_worker import ParallelRenderPool


def load_stage1_model(checkpoint_path: Path, device: torch.device) -> DualStreamMERT:
    model = DualStreamMERT(gradient_checkpointing=False).to(device)
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    model.load_state_dict(sd)
    model.eval()
    return model

_STAGE1_RESAMPLER: Optional[torchaudio.transforms.Resample] = None
@torch.no_grad()
def predict_stage1(
    model: DualStreamMERT,
    mix_44k: np.ndarray,
    stem_44k: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, List[Tuple[str, float]]], np.ndarray]:
    global _STAGE1_RESAMPLER
    if _STAGE1_RESAMPLER is None:
        _STAGE1_RESAMPLER = torchaudio.transforms.Resample(render_config.SAMPLE_RATE, train_config.SAMPLE_RATE)
    resampler = _STAGE1_RESAMPLER
    a = rms_normalize(resampler(torch.from_numpy(mix_44k)).view(1, -1))
    b = rms_normalize(resampler(torch.from_numpy(stem_44k)).view(1, -1))
    a = F.pad(a, (0, train_config.CLIP_SAMPLES - a.size(-1))) if a.size(-1) < train_config.CLIP_SAMPLES else a[:, : train_config.CLIP_SAMPLES]
    b = F.pad(b, (0, train_config.CLIP_SAMPLES - b.size(-1))) if b.size(-1) < train_config.CLIP_SAMPLES else b[:, : train_config.CLIP_SAMPLES]

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and train_config.MIXED_PRECISION == "fp16")):
        out = model(a.to(device), b.to(device), return_embeddings=False)

    idx_to_label = {
        head: {idx: lbl for lbl, idx in lmap.items()}
        for head, lmap in train_config.rig_label_maps().items()
    }
    ranked: Dict[str, List[Tuple[str, float]]] = {}
    for head, logits in out["logits"].items():
        probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
        order = np.argsort(-probs)
        ranked[head] = [(idx_to_label[head][int(i)], float(probs[i])) for i in order]
    p0 = out["slots"][0].float().cpu().numpy().astype(np.float64)
    p0[train_config.OUTPUT_TRIM_SLOT] = render_config.SLOT23_VALUE
    return ranked, np.clip(p0, 0.0, 1.0)


def _norm_opt(lbl: str) -> Optional[str]:
    return None if lbl == train_config.NONE_LABEL else lbl


def _norm_dev_params(dev: Optional[dict]) -> Dict[str, Dict[int, float]]:
    if not dev:
        return {}
    return {str(k): {int(pid): float(v) for pid, v in d.items()} for k, d in dev.items()}


def build_rig_candidates(
    ranked: Dict[str, List[Tuple[str, float]]],
    top_k_rigs: int = 4,
    enable_post_eq: bool = False,
) -> List[Dict[str, object]]:
    """Build top-k candidate Pass 4 rig_ids from Stage 1 top-3 amp x drive."""
    mod_lbl = _norm_opt(ranked["mod"][0][0])
    delay_lbl = _norm_opt(ranked["delay"][0][0])
    reverb_lbl = _norm_opt(ranked["reverb"][0][0])

    combos: List[Tuple[float, str, Optional[str]]] = []
    for amp_lbl, amp_p in ranked["amp"][:3]:
        for drv_lbl, drv_p in ranked["drive"][:3]:
            combos.append((amp_p * drv_p, amp_lbl, _norm_opt(drv_lbl)))
    combos.sort(key=lambda x: -x[0])

    out: List[Dict[str, object]] = []
    seen: set = set()
    for _score, amp, drv in combos:
        tpl = render_config.PASS4_TEMPLATES[amp]
        rig = {
            "amp": amp,
            "gate": bool(tpl["gate"] >= 0.5),
            "comp": "comp_studio" if tpl["comp"] >= 0.5 else None,
            "drive": drv,
            "post_eq": bool(enable_post_eq),
            "chorus": mod_lbl,
            "delay": delay_lbl,
            "reverb": reverb_lbl,
        }
        key = (amp, rig["gate"], rig["comp"], rig["drive"], rig["post_eq"], rig["chorus"], rig["delay"], rig["reverb"])
        if key in seen:
            continue
        seen.add(key)
        out.append(rig)
        if len(out) >= top_k_rigs:
            break
    return out


def select_calibration_dis(
    amp: str,
    di_dir: Path,
    user_dis: Optional[List[Path]] = None,
    num_di: int = 1,
) -> List[Path]:
    if user_dis:
        return [Path(p) for p in user_dis]
    cats = render_config.PASS4_TEMPLATES[amp]["matched"] or ["chugs", "chords", "lead"]
    cat_pools = {c: sorted((di_dir / c).glob("*.wav")) for c in cats}
    pool: List[Path] = []
    max_len = max((len(p) for p in cat_pools.values()), default=0)
    for i in range(max_len):
        for c in cats:
            if i < len(cat_pools[c]):
                pool.append(cat_pools[c][i])
    if not pool:
        raise FileNotFoundError(f"No DI clips found under {di_dir} for categories {cats}")
    k = max(1, min(num_di, len(pool)))
    if k == 1:
        return [pool[len(pool) // 2]]
    return [pool[int(i)] for i in np.linspace(0, len(pool) - 1, k, dtype=int)]


def slot_musical_bounds(rig_ids: Dict[str, object]) -> Dict[int, Tuple[float, float]]:
    amp = str(rig_ids["amp"])
    drive = rig_ids.get("drive")
    boost = drive == "od_ts9" and amp in render_config.HIGHGAIN_AMPS
    bounds: Dict[int, Tuple[float, float]] = {}
    mask = rig_ids_to_active_mask(rig_ids)
    for s in range(train_config.NUM_SLOTS):
        if s == train_config.OUTPUT_TRIM_SLOT or mask[s] <= 0.0:
            continue
        if s == 5:
            lo, hi = render_config.AMP_GAIN_BOUNDS[amp]
        elif s == 6 and amp == "metal_satan":
            lo, hi = render_config.BASS_BOUNDS_METAL_SATAN
        elif s in (2, 3, 4) and boost:
            lo, hi = render_config.BOOST_DRIVE_BOUNDS[s]
        elif s == 11:
            lo, hi = (0.20, 0.50)
        else:
            lo, hi = render_config.BOUNDS[s]
        if s == 17 and amp in render_config.HIGHGAIN_AMPS:
            hi = min(hi, render_config.DELAY_MIX_CAP_HIGHGAIN)
        if s == 20 and amp in render_config.HIGHGAIN_AMPS:
            hi = min(hi, render_config.REVERB_MIX_CAP_HIGHGAIN)
        bounds[s] = (float(lo), float(max(lo + 1e-4, hi)))
    return bounds


def clamp_slots(slots: np.ndarray, bounds: Dict[int, Tuple[float, float]]) -> np.ndarray:
    out = np.asarray(slots, dtype=np.float64).copy()
    out[train_config.OUTPUT_TRIM_SLOT] = render_config.SLOT23_VALUE
    for s in range(train_config.NUM_SLOTS):
        if s == train_config.OUTPUT_TRIM_SLOT:
            continue
        out[s] = float(np.clip(out[s], bounds[s][0], bounds[s][1])) if s in bounds else 0.0
    return out


def default_device_params(rig_ids: Dict[str, object], catalog: Catalog, builder: PresetBuilder) -> Dict[str, Dict[int, float]]:
    """Initialize Stage-2-only extra device params from catalog/template defaults."""
    amp = str(rig_ids["amp"])
    out: Dict[str, Dict[int, float]] = {}

    if template_has_param(builder, amp, "BiasAmp2", 1, 9):
        sig = get_inner(builder.template(amp).outer)["sigPath"]
        cab_mods = [m for m in sig if m["dspId"] == "BiasAmp2"]
        if len(cab_mods) > 1:
            val = next((q["value"] for q in cab_mods[1]["param"] if q.get("id") == 9), 0.5)
            out["AmpCab"] = {9: float(val)}

    if rig_ids.get("gate"):
        d = catalog.defaults("FX2.NoiseGate")
        out["FX2.NoiseGate"] = {1: float(d.get(1, 0.5)), 2: float(d.get(2, 0.5)), 3: float(d.get(3, 1.0))}

    if rig_ids.get("comp"):
        d = catalog.defaults("FX2.LA2A")
        out["FX2.LA2A"] = {2: float(d.get(2, 0.5)), 3: float(d.get(3, 0.5))}

    if rig_ids.get("drive") == "dist_metal":
        d = catalog.defaults("FX2.Distortion")
        out["FX2.Distortion"] = {
            3: float(d.get(3, 0.5)),
            4: float(d.get(4, 0.7)),
            5: float(d.get(5, 0.6)),
            6: float(d.get(6, 0.0)),
        }

    if rig_ids.get("chorus"):
        d = catalog.defaults("FX2.ChorusStereo")
        out["FX2.ChorusStereo"] = {3: float(d.get(3, 0.5)), 4: float(d.get(4, 0.35))}

    if rig_ids.get("delay") == "delay_digital":
        d = catalog.defaults("FX2.Delay")
        out["FX2.Delay"] = {3: float(d.get(3, 0.5))}
    elif rig_ids.get("delay") == "delay_tape":
        d = catalog.defaults("FX2.Echoplex")
        out["FX2.Echoplex"] = {
            3: float(d.get(3, 0.45)),
            4: float(d.get(4, 0.5)),
            5: float(d.get(5, 0.5)),
        }

    if rig_ids.get("reverb") == "reverb_plate":
        d = catalog.defaults("FX2.DigitalReverb")
        out["FX2.DigitalReverb"] = {3: float(d.get(3, render_config.DIGITAL_REVERB_MODE_VALUES["plate"]))}
    elif rig_ids.get("reverb") == "reverb_hall":
        d = catalog.defaults("FX2.AmbientReverb")
        out["FX2.AmbientReverb"] = {3: float(d.get(3, 0.1))}

    return out


@dataclass
class ParamSpec:
    kind: str         # "slot" | "device" | "eq"
    key: object       # slot int | (dsp_key, pid) | eq band int
    lo: float
    hi: float
    init: float
    has_prior: bool


def build_block_params(
    block: str,
    rig_ids: Dict[str, object],
    slots: np.ndarray,
    device_params: Dict[str, Dict[int, float]],
    eq_params: List[float],
    p0_ref: np.ndarray,
    trust_delta: float,
    bounds: Dict[int, Tuple[float, float]],
) -> List[ParamSpec]:
    """Collect active parameters for 'core' (gate/comp/drive/amp/cab) or 'fx' (mod/delay/reverb/post_eq)."""
    specs: List[ParamSpec] = []
    if block == "core":
        slot_ids = [s for s in range(0, 12) if s in bounds]
        for s in slot_ids:
            lo = max(bounds[s][0], p0_ref[s] - trust_delta)
            hi = max(lo + 1e-4, min(bounds[s][1], p0_ref[s] + trust_delta))
            specs.append(ParamSpec("slot", s, lo, hi, float(np.clip(slots[s], lo, hi)), True))
        if "AmpCab" in device_params and 9 in device_params["AmpCab"]:
            specs.append(ParamSpec("device", ("AmpCab", 9), 0.10, 0.90, float(np.clip(device_params["AmpCab"][9], 0.10, 0.90)), False))
        if rig_ids.get("gate") and "FX2.NoiseGate" in device_params:
            for pid, (lo, hi) in ((1, (0.15, 0.85)), (2, (0.10, 0.85))):
                if pid in device_params["FX2.NoiseGate"]:
                    specs.append(ParamSpec("device", ("FX2.NoiseGate", pid), lo, hi, float(np.clip(device_params["FX2.NoiseGate"][pid], lo, hi)), False))
        if rig_ids.get("comp") and "FX2.LA2A" in device_params and 2 in device_params["FX2.LA2A"]:
            specs.append(ParamSpec("device", ("FX2.LA2A", 2), 0.15, 0.85, float(np.clip(device_params["FX2.LA2A"][2], 0.15, 0.85)), False))
        if rig_ids.get("drive") == "dist_metal" and "FX2.Distortion" in device_params:
            for pid, (lo, hi) in ((3, (0.20, 0.80)), (4, (0.30, 0.90)), (5, (0.15, 0.90))):
                if pid in device_params["FX2.Distortion"]:
                    specs.append(ParamSpec("device", ("FX2.Distortion", pid), lo, hi, float(np.clip(device_params["FX2.Distortion"][pid], lo, hi)), False))
    elif block == "fx":
        slot_ids = [s for s in range(12, 21) if s in bounds]
        for s in slot_ids:
            lo = max(bounds[s][0], p0_ref[s] - trust_delta)
            hi = max(lo + 1e-4, min(bounds[s][1], p0_ref[s] + trust_delta))
            specs.append(ParamSpec("slot", s, lo, hi, float(np.clip(slots[s], lo, hi)), True))
        if rig_ids.get("chorus") and "FX2.ChorusStereo" in device_params:
            for pid, (lo, hi) in ((3, (0.10, 0.90)), (4, (0.05, 0.85))):
                if pid in device_params["FX2.ChorusStereo"]:
                    specs.append(ParamSpec("device", ("FX2.ChorusStereo", pid), lo, hi, float(np.clip(device_params["FX2.ChorusStereo"][pid], lo, hi)), False))
        if rig_ids.get("delay") == "delay_digital" and "FX2.Delay" in device_params and 3 in device_params["FX2.Delay"]:
            specs.append(ParamSpec("device", ("FX2.Delay", 3), 0.15, 0.85, float(np.clip(device_params["FX2.Delay"][3], 0.15, 0.85)), False))
        if rig_ids.get("delay") == "delay_tape" and "FX2.Echoplex" in device_params:
            for pid, (lo, hi) in ((3, (0.10, 0.85)), (4, (0.15, 0.85)), (5, (0.15, 0.85))):
                if pid in device_params["FX2.Echoplex"]:
                    specs.append(ParamSpec("device", ("FX2.Echoplex", pid), lo, hi, float(np.clip(device_params["FX2.Echoplex"][pid], lo, hi)), False))
        if rig_ids.get("post_eq"):
            for b in range(4):
                specs.append(ParamSpec("eq", b, 0.20, 0.80, float(np.clip(eq_params[b], 0.20, 0.80)), False))
    return specs


def _apply_param_vec(
    u: np.ndarray,
    pspecs: List[ParamSpec],
    base_slots: np.ndarray,
    base_dev: Dict[str, Dict[int, float]],
    base_eq: List[float],
) -> Tuple[np.ndarray, Dict[str, Dict[int, float]], List[float]]:
    slots = base_slots.copy()
    dev = copy.deepcopy(base_dev)
    eq = list(base_eq)
    u = np.clip(u, 0.0, 1.0)
    for j, ps in enumerate(pspecs):
        val = float(ps.lo + u[j] * (ps.hi - ps.lo))
        if ps.kind == "slot":
            slots[int(ps.key)] = val
        elif ps.kind == "device":
            dsp_key, pid = ps.key  # type: ignore[misc]
            dev.setdefault(str(dsp_key), {})[int(pid)] = val
        elif ps.kind == "eq":
            eq[int(ps.key)] = val
    return slots, dev, eq


def _to_unit_vec(
    pspecs: List[ParamSpec],
    slots: np.ndarray,
    dev: Dict[str, Dict[int, float]],
    eq: List[float],
) -> np.ndarray:
    u = np.zeros(len(pspecs), dtype=np.float64)
    for j, ps in enumerate(pspecs):
        if ps.kind == "slot":
            val = float(slots[int(ps.key)])
        elif ps.kind == "device":
            dsp_key, pid = ps.key  # type: ignore[misc]
            val = float(dev[str(dsp_key)][int(pid)])
        else:
            val = float(eq[int(ps.key)])
        u[j] = np.clip((val - ps.lo) / max(ps.hi - ps.lo, 1e-6), 0.0, 1.0)
    return u


def _candidate_hash(
    rig_ids: dict,
    slots: np.ndarray,
    bounds: Dict[int, Tuple[float, float]],
    device_params: Dict[str, Dict[int, float]],
    eq_params: List[float],
    context_hash: str,
) -> str:
    active_slots = {s: round(float(slots[s]), 4) for s in sorted(bounds)}
    dev_clean = {k: {str(pid): round(float(v), 4) for pid, v in sorted(d.items())} for k, d in sorted(device_params.items())}
    eq_clean = [round(float(x), 4) for x in eq_params] if rig_ids.get("post_eq") else []
    payload = json.dumps(
        {"rig": rig_ids, "slots": active_slots, "dev": dev_clean, "eq": eq_clean, "ctx": context_hash},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


class _ARDMaternGP:
    """NumPy/SciPy ARD Matern-5/2 GP with MAP hyperparameter fitting and Kriging Believer support."""

    def __init__(self, base_noise: float = 1e-4):
        self.base_noise = base_noise
        self.X: Optional[np.ndarray] = None
        self.yn: Optional[np.ndarray] = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.ls: Optional[np.ndarray] = None
        self.sf2 = 1.0
        self.sn2 = base_noise
        self.alpha: Optional[np.ndarray] = None
        self.L = None
        self.best_y_norm = 0.0

    def _kernel(self, A: np.ndarray, B: np.ndarray, ls: np.ndarray, sf2: float) -> np.ndarray:
        diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
        s5 = np.sqrt(5.0) * r
        return sf2 * (1.0 + s5 + (5.0 / 3.0) * (r ** 2)) * np.exp(-s5)

    def _build_chol(self, X: np.ndarray, ls: np.ndarray, sf2: float, sn2: float):
        K = self._kernel(X, X, ls, sf2) + (sn2 + 1e-6) * np.eye(len(X))
        return cho_factor(K, lower=True)

    def fit(self, X: np.ndarray, y: np.ndarray, fit_hyperparams: bool = True) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n, d = self.X.shape
        self.y_mean = float(np.mean(y_arr))
        self.y_std = float(max(np.std(y_arr), 1e-6))
        self.yn = (y_arr - self.y_mean) / self.y_std
        self.best_y_norm = float(np.min(self.yn))

        init_ls = np.full(d, 0.35 * np.sqrt(max(d, 1)), dtype=np.float64)
        if fit_hyperparams and n >= max(5, d // 2 + 2):
            log_ls0 = np.log(init_ls)
            theta0 = np.concatenate([log_ls0, [0.0, np.log(1e-3)]])
            bnds = [(np.log(0.05), np.log(4.0))] * d + [(np.log(0.1), np.log(3.0)), (np.log(1e-5), np.log(0.2))]

            def neg_mll(theta: np.ndarray) -> float:
                ls = np.exp(theta[:d])
                sf2 = float(np.exp(theta[d]))
                sn2 = float(np.exp(theta[d + 1]))
                try:
                    L = self._build_chol(self.X, ls, sf2, sn2)
                    alpha = cho_solve(L, self.yn)
                except np.linalg.LinAlgError:
                    return 1e9
                log_det = 2.0 * float(np.sum(np.log(np.diag(L[0]))))
                nll = 0.5 * float(self.yn @ alpha) + 0.5 * log_det
                prior = 0.5 * float(np.sum((theta[:d] - log_ls0) ** 2))
                return nll + prior

            opt = minimize(neg_mll, theta0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 25})
            theta_best = opt.x if np.isfinite(opt.fun) else theta0
            self.ls = np.exp(theta_best[:d])
            self.sf2 = float(np.exp(theta_best[d]))
            self.sn2 = float(np.exp(theta_best[d + 1]))
        else:
            self.ls = init_ls
            self.sf2 = 1.0
            self.sn2 = self.base_noise

        self.L = self._build_chol(self.X, self.ls, self.sf2, self.sn2)
        self.alpha = cho_solve(self.L, self.yn)

    def predict_and_ei(self, Xq: np.ndarray, xi: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        assert self.X is not None and self.ls is not None and self.alpha is not None and self.L is not None
        K_s = self._kernel(Xq, self.X, self.ls, self.sf2)
        mu = K_s @ self.alpha
        V = cho_solve(self.L, K_s.T)
        var = np.maximum(self.sf2 - np.sum(K_s.T * V, axis=0), 1e-9)
        std = np.sqrt(var)
        imp = self.best_y_norm - mu - xi
        z = imp / std
        ei = imp * norm.cdf(z) + std * norm.pdf(z)
        return mu * self.y_std + self.y_mean, ei

    def propose_batch(self, X_obs: np.ndarray, y_obs: np.ndarray, q: int, rng: np.random.Generator) -> List[np.ndarray]:
        """Kriging Believer batch proposal of ``q`` distinct points in [0, 1]^d."""
        d = X_obs.shape[1]
        X_cur = X_obs.copy()
        y_cur = y_obs.copy()
        proposals: List[np.ndarray] = []
        for k in range(max(1, q)):
            self.fit(X_cur, y_cur, fit_hyperparams=(k == 0))
            pool_u = rng.uniform(0.0, 1.0, size=(2048, d))
            _mu, ei_vals = self.predict_and_ei(pool_u)
            best_u = pool_u[int(np.argmax(ei_vals))]
            opt_res = minimize(
                lambda u: -float(self.predict_and_ei(u[None, :])[1][0]),
                x0=best_u,
                bounds=[(0.0, 1.0)] * d,
                method="L-BFGS-B",
                options={"maxiter": 25},
            )
            next_u = np.clip(opt_res.x, 0.0, 1.0)
            fantasy_y = float(self.predict_and_ei(next_u[None, :])[0][0])
            proposals.append(next_u)
            X_cur = np.vstack([X_cur, next_u[None, :]])
            y_cur = np.append(y_cur, fantasy_y)
        return proposals


_SimpleGP = _ARDMaternGP


def run_stage2_optimization(
    mix_44k: np.ndarray,
    stem_44k: np.ndarray,
    checkpoint_path: Path,
    output_name: str,
    di_dir: Path,
    out_dir: Path,
    device: torch.device,
    max_iter: int = 48,
    top_k_rigs: int = 4,
    trust_delta: float = 0.25,
    prior_weight: float = 0.05,
    bleed_mask: bool = True,
    w_fdl: float = 1.0,
    w_mod: float = 1.0,
    w_mert: float = 2.0,
    user_dis: Optional[List[Path]] = None,
    num_di: int = 1,
    win_python: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    seed: int = 52,
    render_sr: int = 44100,
    workers: int = 3,
    core_iter: Optional[int] = None,
    fx_iter: Optional[int] = None,
    polish_iter: int = 6,
    enable_post_eq: bool = True,
    screen_threshold: float = 0.80,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ctx = hashlib.sha256(
        stem_44k.tobytes() + f"|sr={render_sr}|bleed={bleed_mask}".encode()
    ).hexdigest()[:16]
    cache_file = cache_path or (out_dir / f"stage2_loss_cache_{run_ctx}.json")
    cache: Dict[str, dict] = {}
    if cache_file.exists():
        try:
            raw_cache = json.loads(cache_file.read_text(encoding="utf-8"))
            for k, v in raw_cache.items():
                v["device_params"] = _norm_dev_params(v.get("device_params"))
                cache[k] = v
        except Exception:
            cache = {}

    catalog = Catalog()
    builder = PresetBuilder(catalog)
    model = load_stage1_model(checkpoint_path, device)
    ranked, p0_raw = predict_stage1(model, mix_44k, stem_44k, device)
    objective = ToneMatchingObjective(
        model, torch.from_numpy(stem_44k), device=device, bleed_mask=bleed_mask,
        w_fdl=w_fdl, w_mod=w_mod, w_mert=w_mert, sample_rate=render_sr,
    )
    polish_obj = objective if render_sr == render_config.SAMPLE_RATE else ToneMatchingObjective(
        model, torch.from_numpy(stem_44k), device=device, bleed_mask=bleed_mask,
        w_fdl=w_fdl, w_mod=w_mod, w_mert=w_mert, sample_rate=render_config.SAMPLE_RATE,
    )

    history: List[dict] = []
    rng = np.random.default_rng(seed)

    with ParallelRenderPool(out_dir / ".tmp", num_workers=workers, win_python=win_python, recycle_every=64) as pool:
        def score_with_weights(raw_parts: Dict[str, float], slots: np.ndarray, p0_ref: np.ndarray,
                               bounds: Dict[int, Tuple[float, float]], weights: Tuple[float, float, float]) -> Dict[str, float]:
            wf, wm, we = weights
            total = wf * raw_parts["fdl"] + wm * raw_parts["mod"] + we * raw_parts["mert"]
            act = sorted(bounds.keys())
            prior = float(prior_weight * np.mean([((slots[i] - p0_ref[i]) / max(trust_delta, 1e-3)) ** 2 for i in act])) if act else 0.0
            return {
                "fdl": raw_parts["fdl"],
                "mod": raw_parts["mod"],
                "mert": raw_parts["mert"],
                "total": total,
                "prior": prior,
                "loss": total + prior,
            }

        def eval_batch(candidates: List[Tuple[dict, np.ndarray, Dict[str, Dict[int, float]], List[float]]],
                       p0_ref: np.ndarray, weights: Tuple[float, float, float], sr: int, obj: ToneMatchingObjective) -> List[dict]:
            results: List[Optional[dict]] = [None] * len(candidates)
            to_render: List[Tuple[int, str, dict, np.ndarray, Dict[str, Dict[int, float]], List[float], Dict[int, Tuple[float, float]], List[Path]]] = []
            for idx, (rig_ids, slots, dev_p, eq_p) in enumerate(candidates):
                dev_norm = _norm_dev_params(dev_p)
                bounds = slot_musical_bounds(rig_ids)
                s_clamped = clamp_slots(slots, bounds)
                dis = select_calibration_dis(str(rig_ids["amp"]), di_dir, user_dis=user_dis, num_di=num_di)
                ctx_h = hashlib.sha256(
                    stem_44k.tobytes() + ("|".join(str(p.resolve()) for p in dis)).encode() + f"|sr={sr}|bleed={bleed_mask}".encode()
                ).hexdigest()[:20]
                h = _candidate_hash(rig_ids, s_clamped, bounds, dev_norm, eq_p, ctx_h)
                if h in cache:
                    c_entry = copy.deepcopy(cache[h])
                    c_entry["device_params"] = _norm_dev_params(c_entry.get("device_params"))
                    c_entry["metrics"] = score_with_weights(c_entry["metrics"], s_clamped, p0_ref, bounds, weights)
                    c_entry["cached"] = True
                    results[idx] = c_entry
                else:
                    aux: dict = {"device_params": dev_norm}
                    if rig_ids.get("post_eq"):
                        aux["eq_params"] = [float(v) for v in eq_p]
                    spec = {"rig_ids": rig_ids, "slots": [float(v) for v in s_clamped], "aux": aux}
                    to_render.append((idx, h, spec, s_clamped, dev_norm, list(eq_p), bounds, dis))

            if to_render:
                rendered = pool.render_batch_multi([(x[2], x[7]) for x in to_render], render_sr=sr)
                for (idx, h, spec, s_clamped, dev_norm, eq_p, bounds, _dis), (wet, slices) in zip(to_render, rendered):
                    segs = [wet[st:st + ln] for st, ln in slices]
                    raw_avg = obj.score_batch(segs, w_fdl=weights[0], w_mod=weights[1], w_mert=weights[2])
                    mets = score_with_weights(raw_avg, s_clamped, p0_ref, bounds, weights)
                    entry = {
                        "hash": h,
                        "rig_ids": spec["rig_ids"],
                        "slots": [float(v) for v in s_clamped],
                        "device_params": dev_norm,
                        "eq_params": [float(v) for v in eq_p],
                        "metrics": mets,
                        "cached": False,
                    }
                    cache[h] = entry
                    results[idx] = copy.deepcopy(entry)
                cache_tmp = cache_file.with_suffix(cache_file.suffix + '.tmp')
                cache_tmp.write_text(json.dumps(cache, indent=2), encoding='utf-8')
                cache_tmp.replace(cache_file)
            return [r for r in results if r is not None]

        # ---- Phase A: Confidence-aware Rig Screening ----
        w_core = (w_fdl, w_mod, w_mert)
        screen_rigs = build_rig_candidates(ranked, top_k_rigs=top_k_rigs, enable_post_eq=False)
        screen_cands = []
        for rig in screen_rigs:
            b = slot_musical_bounds(rig)
            p0_c = clamp_slots(p0_raw, b)
            screen_cands.append((rig, p0_c, default_device_params(rig, catalog, builder), [0.5, 0.5, 0.5, 0.5]))

        screen_res = eval_batch(screen_cands, p0_raw, w_core, render_sr, objective)
        for r in screen_res:
            r["phase"] = "screen"
            history.append(r)
            print(f"[stage2] screen amp={r['rig_ids']['amp']} drive={r['rig_ids']['drive']} loss={r['metrics']['loss']:.4f}", flush=True)
        best_entry = min(screen_res, key=lambda r: r["metrics"]["loss"])

        # Screen uncertain discrete FX/switches within remaining budget
        extra_budget = max(0, max_iter - len(history) - 4)
        if extra_budget > 0:
            extra_rigs: List[Tuple[dict, Optional[Dict[str, Dict[int, float]]]]] = []
            win_base = copy.deepcopy(best_entry["rig_ids"])
            for head, rig_key in (("mod", "chorus"), ("delay", "delay"), ("reverb", "reverb")):
                if len(ranked[head]) > 1 and ranked[head][0][1] < screen_threshold:
                    alt = copy.deepcopy(win_base)
                    alt[rig_key] = _norm_opt(ranked[head][1][0])
                    extra_rigs.append((alt, None))
            if win_base.get("drive") == "dist_metal":
                alt_dev = copy.deepcopy(best_entry["device_params"])
                alt_dev.setdefault("FX2.Distortion", {})[6] = 1.0
                extra_rigs.append((copy.deepcopy(win_base), alt_dev))
            if win_base.get("reverb") == "reverb_plate":
                for mode_v in (0.35, 0.55):
                    alt_dev = copy.deepcopy(best_entry["device_params"])
                    alt_dev.setdefault("FX2.DigitalReverb", {})[3] = mode_v
                    extra_rigs.append((copy.deepcopy(win_base), alt_dev))
            elif win_base.get("reverb") == "reverb_hall":
                for mode_v in (0.0, 0.2):
                    alt_dev = copy.deepcopy(best_entry["device_params"])
                    alt_dev.setdefault("FX2.AmbientReverb", {})[3] = mode_v
                    extra_rigs.append((copy.deepcopy(win_base), alt_dev))

            if extra_rigs:
                extra_cands = []
                for rig, custom_dev in extra_rigs[:extra_budget]:
                    b = slot_musical_bounds(rig)
                    p0_c = clamp_slots(p0_raw, b)
                    dev_p = custom_dev if custom_dev is not None else default_device_params(rig, catalog, builder)
                    extra_cands.append((rig, p0_c, dev_p, [0.5, 0.5, 0.5, 0.5]))
                extra_res = eval_batch(extra_cands, p0_raw, w_core, render_sr, objective)
                for r in extra_res:
                    r["phase"] = "screen_fx"
                    history.append(r)
                    if r["metrics"]["loss"] < best_entry["metrics"]["loss"]:
                        best_entry = r

        win_rig = copy.deepcopy(best_entry["rig_ids"])
        bounds = slot_musical_bounds(win_rig)
        p0_win = clamp_slots(p0_raw, bounds)
        best_entry['metrics'] = score_with_weights(best_entry['metrics'], np.array(best_entry['slots'], dtype=np.float64), p0_win, bounds, w_core)

        rem_budget = max(0, max_iter - len(history))
        b_budget = min(rem_budget, core_iter if core_iter is not None else max(0, int(round(0.55 * rem_budget))))
        c_budget = min(max(0, rem_budget - b_budget), fx_iter if fx_iter is not None else max(0, rem_budget - b_budget - polish_iter))
        d_budget = min(max(0, rem_budget - b_budget - c_budget), polish_iter)

        def run_block_bo(phase_name: str, rig: dict, pspecs: List[ParamSpec], budget: int, weights: Tuple[float, float, float],
                         sr: int, obj: ToneMatchingObjective, cur_best: dict) -> dict:
            if budget <= 0 or not pspecs:
                return cur_best
            d = len(pspecs)
            b_slots = np.array(cur_best["slots"], dtype=np.float64)
            b_dev = copy.deepcopy(cur_best["device_params"])
            b_eq = list(cur_best["eq_params"])
            X_obs = [_to_unit_vec(pspecs, b_slots, b_dev, b_eq)]
            y_obs = [cur_best["metrics"]["loss"]]

            n_lhs = min(max(3, workers), budget)
            m = max(0, int(np.ceil(np.log2(max(n_lhs, 1)))))
            sobol_pts = Sobol(d=d, scramble=True, seed=seed).random_base2(m=m)[:n_lhs]
            lhs_cands = [
                (copy.deepcopy(rig), *_apply_param_vec(u, pspecs, b_slots, b_dev, b_eq))
                for u in sobol_pts
            ]
            for r in eval_batch(lhs_cands, p0_win, weights, sr, obj):
                r["phase"] = f"{phase_name}_lhs"
                history.append(r)
                rs = np.array(r["slots"], dtype=np.float64)
                X_obs.append(_to_unit_vec(pspecs, rs, r["device_params"], r["eq_params"]))
                y_obs.append(r["metrics"]["loss"])
                if r["metrics"]["loss"] < cur_best["metrics"]["loss"]:
                    cur_best = r

            gp = _ARDMaternGP()
            done_bo = 0
            bo_total = max(0, budget - n_lhs)
            while done_bo < bo_total:
                q = min(workers, bo_total - done_bo)
                proposals = gp.propose_batch(np.vstack(X_obs), np.array(y_obs), q=q, rng=rng)
                bo_cands = [
                    (copy.deepcopy(rig), *_apply_param_vec(u, pspecs, b_slots, b_dev, b_eq))
                    for u in proposals
                ]
                for r in eval_batch(bo_cands, p0_win, weights, sr, obj):
                    done_bo += 1
                    r["phase"] = phase_name
                    history.append(r)
                    rs = np.array(r["slots"], dtype=np.float64)
                    X_obs.append(_to_unit_vec(pspecs, rs, r["device_params"], r["eq_params"]))
                    y_obs.append(r["metrics"]["loss"])
                    if r["metrics"]["loss"] < cur_best["metrics"]["loss"]:
                        cur_best = r
                    print(f"[stage2] {phase_name} {done_bo}/{bo_total} loss={r['metrics']['loss']:.4f} best={cur_best['metrics']['loss']:.4f}", flush=True)
            return cur_best

        # ---- Phase B: Core Tone (Gate + Comp + Drive + Amp + Cab) ----
        core_specs = build_block_params(
            "core", win_rig, np.array(best_entry["slots"], dtype=np.float64),
            best_entry["device_params"], best_entry["eq_params"], p0_win, trust_delta, bounds,
        )
        best_entry = run_block_bo("core", win_rig, core_specs, b_budget, w_core, render_sr, objective, best_entry)

        # ---- Phase C: Post-Amp FX + Global 4-band Post-EQ ----
        pre_fx_best = copy.deepcopy(best_entry)
        w_fx = (w_fdl, max(w_mod, 1.5), w_mert)
        if c_budget > 0:
            fx_rig = copy.deepcopy(win_rig)
            fx_start = copy.deepcopy(best_entry)
            if enable_post_eq:
                fx_rig["post_eq"] = True
                fx_start = eval_batch(
                    [(fx_rig, np.array(best_entry["slots"]), best_entry["device_params"], best_entry["eq_params"])],
                    p0_win, w_fx, render_sr, objective,
                )[0]
                fx_start["phase"] = "fx_init"
                history.append(fx_start)
                c_budget = max(0, c_budget - 1)
            else:
                fx_start["metrics"] = score_with_weights(
                    fx_start["metrics"], np.array(fx_start["slots"], dtype=np.float64), p0_win, bounds, w_fx
                )

            fx_specs = build_block_params(
                "fx", fx_rig, np.array(fx_start["slots"], dtype=np.float64),
                fx_start["device_params"], fx_start["eq_params"], p0_win, trust_delta, bounds,
            )
            if fx_specs and c_budget > 0:
                fx_best = run_block_bo("fx", fx_rig, fx_specs, c_budget, w_fx, render_sr, objective, fx_start)
                # Compare under consistent w_core weights before accepting Phase C changes
                fx_core_score = score_with_weights(
                    fx_best["metrics"], np.array(fx_best["slots"], dtype=np.float64), p0_win, bounds, w_core
                )
                if fx_core_score["loss"] < pre_fx_best["metrics"]["loss"]:
                    fx_best["metrics"] = fx_core_score
                    best_entry = fx_best
                    win_rig = copy.deepcopy(best_entry["rig_ids"])
                else:
                    best_entry = pre_fx_best

        # ---- Phase D: Joint Local Polish at 44100 Hz ----
        if d_budget > 0:
            if render_sr != render_config.SAMPLE_RATE:
                best_entry = eval_batch(
                    [(win_rig, np.array(best_entry["slots"]), best_entry["device_params"], best_entry["eq_params"])],
                    p0_win, w_core, render_config.SAMPLE_RATE, polish_obj,
                )[0]
                best_entry["phase"] = "polish_44k_init"
                history.append(best_entry)
                d_budget = max(0, d_budget - 1)
            if d_budget > 0:
                all_specs = (
                    build_block_params("core", win_rig, np.array(best_entry["slots"]), best_entry["device_params"], best_entry["eq_params"], p0_win, trust_delta, bounds)
                    + build_block_params("fx", win_rig, np.array(best_entry["slots"]), best_entry["device_params"], best_entry["eq_params"], p0_win, trust_delta, bounds)
                )
                polish_specs: List[ParamSpec] = []
                for ps in all_specs:
                    cur_u = _to_unit_vec([ps], np.array(best_entry["slots"]), best_entry["device_params"], best_entry["eq_params"])[0]
                    cur_real = float(ps.lo + cur_u * (ps.hi - ps.lo))
                    lo = max(ps.lo, cur_real - 0.10)
                    hi = max(lo + 1e-4, min(ps.hi, cur_real + 0.10))
                    polish_specs.append(ParamSpec(ps.kind, ps.key, lo, hi, cur_real, ps.has_prior))
                best_entry = run_block_bo("polish", win_rig, polish_specs, d_budget, w_core, render_config.SAMPLE_RATE, polish_obj, best_entry)

    cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    aux_out: dict = {"device_params": _norm_dev_params(best_entry["device_params"])}
    if best_entry["rig_ids"].get("post_eq"):
        aux_out["eq_params"] = best_entry["eq_params"]
    final_spec = {"rig_ids": best_entry["rig_ids"], "slots": best_entry["slots"], "aux": aux_out}
    preset_bytes, _exp, _sig = build_stage2_preset(builder, final_spec)
    _s, _e, outer = split_preset(preset_bytes)
    bank_folder, uuids = export_global_preset_bank(
        output_name, [(output_name, get_inner(outer))], author="Stage2 BO"
    )

    result = {
        "output_name": output_name,
        "bank_folder": bank_folder,
        "preset_uuid": uuids[0],
        "best_rig_ids": best_entry["rig_ids"],
        "best_slots": best_entry["slots"],
        "best_device_params": best_entry["device_params"],
        "best_eq_params": best_entry["eq_params"],
        "best_metrics": best_entry["metrics"],
        "stage1_top_amp": ranked["amp"][:3],
        "stage1_top_drive": ranked["drive"][:3],
        "stage1_p0": [float(v) for v in p0_raw],
        "history": [{"phase": h["phase"], "rig_ids": h["rig_ids"], "metrics": h["metrics"], "cached": h["cached"]} for h in history],
    }
    (out_dir / f"{output_name}_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result