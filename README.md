# AI Guitar Tone Matcher for BIAS FX 2

Two-stage tone-matching pipeline:

1. **Stage 1** — Dual-stream MERT audio transformer (top-k rig retrieval + 22-knob regression) trained on BIAS FX 2 renders.
2. **Stage 2** — Direct BIAS FX 2 VST3 black-box optimization + `.vstpreset` export, driven by the render pipeline.

This repository contains the **Stage 1 training pipeline** and the **Windows BIAS FX 2 render/data-generation pipeline**. It does **not** track large audio/datasets (see below).

Layout:
- `rendering/` — preset builder + Pass 1–4 render pipeline, manifests, verification (`rendering.cli`).
- `training/` — Stage 1 MERT training/eval (`training.train`, `training.eval`).
- `scripts/` — dataset fetch/process/reamp/audit utilities.
- `dataset_ready/` — committed: templates, amp states, latency, preset JSONs, reference presets, catalogs; **audio not committed**.
- `renders_v52/` — rendered training clips + `manifest.jsonl` per shard; **not committed**.

## Requirements
- Windows 10/11 x64 for rendering (BIAS FX 2 VST3 + `pedalboard` are Windows-only). Training also works on Linux/WSL if dependencies are installed.
- Python 3.12/3.13. Git.
- BIAS FX 2 installed at `C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3` (or update `VST` in `scripts/_pipeline_common.py`).
- NVIDIA GPU + CUDA 12.4 recommended for training; CPU works but is slow.
- Disk space for the datasets you clone yourself (see sizes below).

## Setup
```
git clone https://github.com/memaro-123/BFS2 ai-slop
cd ai-slop
py -3.13 -m venv .venv_win
.venv_win\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
Without CUDA:
```
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```
The existing `.venv_win` / `.venv_wsl` are local and intentionally not committed. Recreate or reuse your own environment.

## Dataset placement (copy manually; not pushed)

The repo intentionally leaves out large audio. Copy these from your existing project folder (e.g. `C:\Users\andre\ai slop`) into the clone, preserving relative paths. Do not commit them afterward — they are gitignored.

| Copy from | Paste into | Size | Needed for |
|---|---|---|---|
| `dataset_ready/di_clips` (`chugs/`, `chords/`, `lead/`, `synth_sweeps/`) | `dataset_ready/di_clips` | ~2.9 GB | Rendering / re-amp pipeline |
| `dataset_ready/backing_tracks` | `dataset_ready/backing_tracks` | ~165 MB | Stage 1 mixed training streams (optional — training falls back to guitar-only if missing) |
| `renders_v52` (`pass1`…`pass4` with shard `manifest.jsonl` + audio) | `renders_v52` | large | Stage 1 training/eval |
| `dataset_ready/reamped` | `dataset_ready/reamped` | ~13 MB | Re-amped reference outputs (optional; regenerable) |
| `dataset_ready/sanity_check` | `dataset_ready/sanity_check` | ~6.8 MB | Sanity renders (optional; regenerable) |
| `raw_downloads` | `raw_downloads` | ~6.1 GB | Rebuilding dataset from source (optional) |
| `manifests_backup_24wide` | `manifests_backup_24wide` | ~25 MB | Manifest backup (optional) |

If you copy the whole `dataset_ready` or `renders_v52` folder, merge it into the clone; the large subfolders above are the ones to move.

Already committed — do not copy:
- `dataset_ready/templates_v52/` (amp `.vstpreset` templates)
- `dataset_ready/reamp_presets/` (amp states, `latency.json`, preset JSONs)
- `dataset_ready/reference_presets/`
- `dataset_ready/bias_schema_catalog.json`
- `dataset_ready/rig_config_template.json`
- `dataset_ready/manifest.json`
- `dataset_ready/test_*.wav`

`renders_v52` must contain `pass1`…`pass4`, each with shard folders holding `manifest.jsonl` and the wet audio referenced by those manifests (relative to the shard dir).

## Train Stage 1
```
python -m training.train --renders-dir renders_v52 --backing-dir dataset_ready/backing_tracks --epochs 20 --batch-size 1 --accum-steps 8 --device cuda --checkpoint-dir training/checkpoints
```
Outputs: `training/checkpoints/latest.pt` and `best.pt`, logs under `training/logs/`.

Evaluate:
```
python -m training.eval --checkpoint training/checkpoints/best.pt --device cuda
```

## Render / presets (Windows)
Use the Windows venv:
```
.venv_win\Scripts\python.exe -m rendering.cli prepare
.venv_win\Scripts\python.exe -m rendering.cli gate1
.venv_win\Scripts\python.exe -m rendering.cli shard --pass 1 --shard clean_blackface
.venv_win\Scripts\python.exe -m rendering.cli run-all --jobs 4
.venv_win\Scripts\python.exe -m rendering.cli status
.venv_win\Scripts\python.exe -m rendering.cli verify
```
Writes to `renders_v52/` (ignored). `prepare` builds `dataset_ready/templates_v52/` from the committed `reamp_presets/states`.

Batch re-amp:
```
python scripts\08_windows_batch_reamp.py --sanity
python scripts\08_windows_batch_reamp.py --full --workers 4
```
Writes `dataset_ready/reamped/{category}/{amp}/{clip}.wav` (ignored).

## Rebuilding the dataset (optional)
1. `scripts/01_fetch_datasets.py` — download source datasets to `raw_downloads`.
2. `scripts/02_process_di.py` — process DI clips into `dataset_ready/di_clips`.
3. `scripts/03_process_backing.py` — process backing tracks into `dataset_ready/backing_tracks`.
4. `scripts/04_generate_synth_di.py` — synthetic DI sweeps into `dataset_ready/di_clips/synth_sweeps`.
5. `scripts/07_generate_reamp_presets.py` — reamp preset metadata/JSONs.
6. `scripts/08_windows_batch_reamp.py` — re-amp DI clips through the four amps.
7. `rendering.cli run-all` — Pass 1–4 training renders into `renders_v52`.

## What is tracked / not tracked
Tracked: code, docs, `.gitignore`, `.gitattributes`, `requirements.txt`, small dataset metadata/templates/presets, test WAVs.
Not tracked: `.venv*`, `__pycache__`, logs, `training/checkpoints`, `training/logs`, `dataset_ready/di_clips`, `backing_tracks`, `reamped`, `sanity_check`, `renders_v52`, `raw_downloads`, `manifests_backup_24wide`.

## Path note
The main pipeline scripts (`scripts/_pipeline_common.py` and the `08_*`/`scripts` utilities) now resolve `BASE` relative to the repo root. Experimental `_probe*.py` files and `create_verify_presets.py`/`rendering/preset.py` still reference the original Windows path or BIAS FX GlobalPresets location — adjust if you move or rebuild them.

## Push
```
git init -b main
git add .
git status
git commit -m "Initial commit"
git remote add origin <repo-url>
git push -u origin main
```
