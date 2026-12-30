# AGENTS.md — BIAS FX 2 Tone Matcher Environment & Command Guide

This repository implements a 3-part pipeline:
1. **`rendering/`** — Windows VST3 dataset generation (`BIAS FX 2_x64.vst3` via `pedalboard`)
2. **`training/`** — Linux/CUDA Stage 1 Dual-Stream MERT model (`m-a-p/MERT-v1-95M`)
3. **`stage2/`** — Cross-OS Bayesian Optimization (ARD Matérn-5/2 GP) + `BS-RoFormer-SW` stem separation + preset export

---

## 1. Dual-OS & Python Environments

**This project spans WSL2 (Linux) and Windows.** Never assume one Python binary runs everything.

| Environment | Binary Path | Use For | Cannot Do |
| :--- | :--- | :--- | :--- |
| **Windows Venv** | `.venv_win/Scripts/python.exe` | `rendering.*`, `stage2.render_worker --worker`, `stage2.bench_sr`, anything importing `pedalboard` to load `C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3` | Fast Linux GPU training |
| **WSL2 / Linux Venv** | `.venv_gpu/bin/python` (or `~/.venv_wsl_aislop/bin/python`) | `training.*`, `stage2` orchestration, PyTorch CUDA, `BS-RoFormer-SW` (`audio-separator`), `soxr` resampling, git/file operations | Load Windows `.vst3` plugins directly |

### Cross-OS Bridge (`stage2/render_worker.py`)
* When `stage2` runs in WSL2, `ParallelRenderPool` spawns `.venv_win/Scripts/python.exe -m stage2.render_worker --worker` subprocesses over JSON IPC (`__STAGE2_JSON__:`).
* Paths are automatically converted from `/mnt/<drive>/...` to `<DRIVE>:\...` via `_to_worker_path()`.
* Override the Windows interpreter if needed with `--win-python /path/to/python.exe`.

---

## 2. Exact CLI Commands

### A. Stage 2 — Tone Matching Inference (Run in WSL2)
End-to-end stem separation -> MERT `p0` prediction -> 4-phase BO (`screen` -> `core` -> `fx` -> `polish`) -> export to `OneDrive/Documents/PositiveGrid/BIAS_FX2/GlobalPresets`:
```bash
.venv_gpu/bin/python -m stage2   --input path/to/song.wav   --output "PresetBankName"   --workers 3   --max-iter 48   --render-sr 44100
```
* **Useful `stage2` flags:**
  * `--stem path/to/guitar_stem.wav`: Skip `BS-RoFormer-SW` separation.
  * `--di path/to/my_guitar_di.wav`: Use your own calibration DI (repeatable).
  * `--render-sr 22050`: Faster BO search (auto-switches back to `44100` for Phase D `--polish-iter 6`). **Never use 16000** (cuts off the 8.5 kHz FDL upper bound).
  * `--no-bleed-mask`: Disable the 60 Hz–8.5 kHz bleed mask when matching clean studio stems.
  * `--checkpoint training/checkpoints_ft/best.pt`: Override default checkpoint (auto-checks `training/checkpoints_ft/best.pt` then `training/checkpoints/best.pt`).

### B. Stage 1 — Dual-Stream MERT Training & Eval (Run in WSL2)
```bash
# Train from scratch
.venv_gpu/bin/python -m training.train   --renders-dir /path/to/renders_v52   --backing-dir /path/to/backing_tracks   --epochs 20   --batch-size 1   --accum-steps 8

# Fine-tune with BS-RoFormer-SW pairs
.venv_gpu/bin/python -m training.train   --init-weights training/checkpoints/best.pt   --checkpoint-dir training/checkpoints_ft   --roformer-dir /path/to/roformer_pairs   --roformer-prob 0.5

# Resume interrupted run
.venv_gpu/bin/python -m training.train --resume training/checkpoints/latest.pt

# Evaluate acceptance gates (top3_recall >= 0.85, slot_mae <= 0.10)
.venv_gpu/bin/python -m training.eval --checkpoint training/checkpoints_ft/best.pt
```

### C. Dataset Rendering (`rendering/cli.py` — Run in Windows `.venv_win`)
```powershell
# 1. Convert .vststate templates -> dataset_ready/templates_v52/*.vstpreset
.venv_win\Scripts\python.exe -m rendering.cli prepare

# 2. Run 25-render + perturbation sanity check (writes GATE1_PASS.json)
.venv_win\Scripts\python.exe -m rendering.cli gate1

# 3. Supervise all shards across Passes 3, 1, 2, 4
.venv_win\Scripts\python.exe -m rendering.cli run-all --jobs 4

# 4. Monitor progress / verify WAVs / clean stop
.venv_win\Scripts\python.exe -m rendering.cli status
.venv_win\Scripts\python.exe -m rendering.cli verify --sample 10
.venv_win\Scripts\python.exe -m rendering.cli stop
```

---

## 3. Data Paths & Mismatch Gotchas

* **Default `RENDERS_DIR` differs between packages:**
  * `rendering/config.py` -> `<repo_root>/renders_v52` and `<repo_root>/dataset_ready`
  * `training/config.py` -> `~/datasets/bfs2/renders_v52` and `~/datasets/bfs2/dataset_ready`
  * Always pass `--renders-dir` / `--backing-dir` explicitly to `training.train` and `training.eval` if data lives in the repo or on `/mnt/d/`.
* **WSL2 Mount Performance:** Scanning `/mnt/c/` or `/mnt/d/` is slow. Always prune `.venv*`, `__pycache__`, `.git`, `renders_v52`, and `checkpoints*` when searching files.

---

## 4. Hard Engineering Invariants (Do Not Break)

1. **22-Slot Vector Format (`NUM_SLOTS = 22`):**
   * `0`: Gate threshold | `1`: Comp gain | `2..4`: Drive | `5..10`: Amp panel | `11`: Cab mic | `12..14`: Chorus | `15..17`: Delay | `18..20`: Reverb | `21`: Output trim.
   * **Slot `21` (`OUTPUT_TRIM_SLOT`) is fixed at `0.5` (`SLOT23_VALUE`).** Never optimize or zero it out.
2. **Binary `.vstpreset` Container Splicing (`rendering/preset.py`):**
   * `build_preset()` splices JSON into the template and updates **all 5 byte-length fields** (offsets `40`, `68`, `216`, plus `Comp0 + 12` and `Cont + 4`), followed by `verify_readback()`. Never write raw JSON to `.vstpreset`.
3. **BPM Sync Forced Off:**
   * `FX2.Delay` (param `4`) and `FX2.Echoplex` (param `7`) are locked to `1.0` (`BPM_SYNC_OFF_VALUE`) so delay times are deterministic.
4. **Worker Recycling & Clean Shutdowns:**
   * `rendering/runner.py` exits workers every `BATCH_RENDER_LIMIT = 50` renders (and `ParallelRenderPool` every `64`) so the supervisor respawns clean processes against VST3 memory leaks.
   * Use `rendering.cli stop` (writes `renders_v52/STOP`) instead of `kill -9` so `manifest.jsonl` and `done_cache.json` remain consistent.
