"""Centralized cross-OS path configuration for BIAS FX 2 Tone Matcher.

Resolves paths using layered config: env vars -> paths.local.toml -> paths.toml.
Uses only the Python standard library.
"""
from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME = Path.home()


def get_win_home() -> Path:
    """Resolve the active Windows user profile directory without hardcoding usernames."""
    if os.name == "nt":
        return Path.home()
    # Try WSLENV / cmd.exe
    try:
        out = subprocess.run(
            ["cmd.exe", "/c", "echo", "%USERPROFILE%"],
            capture_output=True, text=True, timeout=5,
        )
        up = out.stdout.strip()
        if up and "\\" in up:
            # Convert C:\Users\<user> -> /mnt/c/Users/<user>
            return to_wsl_path(up)
    except Exception:
        pass
    # Fallback: scan /mnt/c/Users/*
    users_dir = Path("/mnt/c/Users")
    if users_dir.exists():
        excluded = {"Public", "Default", "Default User", "All Users", "desktop.ini"}
        for entry in sorted(users_dir.iterdir()):
            if entry.is_dir() and entry.name not in excluded:
                return entry
    return HOME


def to_wsl_path(path_str: str) -> Path:
    """Convert a Windows path like C:\\Users\\x to /mnt/c/Users/x."""
    m = re.match(r"^([A-Za-z]):\\(.*)$", path_str)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    # already /mnt style?
    return Path(path_str)


def to_windows_path(path: Path) -> str:
    """Convert /mnt/<drive>/... to <DRIVE>:\\...; pass through Windows paths."""
    s = str(path)
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", s)
    if m:
        drive = m.group(1).upper()
        rest = m.group(2).replace("/", "\\")
        return f"{drive}:\\{rest}"
    return s


def _load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except Exception:
        return {}


def _flatten(cfg: dict) -> dict:
    """Flatten nested sections into dotted keys."""
    out = {}
    for section, vals in cfg.items():
        if isinstance(vals, dict):
            for k, v in vals.items():
                out[f"{section}.{k}"] = v
        else:
            out[section] = vals
    return out


def _render_template(val, root, home, win_home):
    if isinstance(val, str):
        return val.format(ROOT=str(root), HOME=str(home), WIN_HOME=str(win_home))
    if isinstance(val, list):
        return [_render_template(v, root, home, win_home) for v in val]
    return val


WIN_HOME = get_win_home()

# Load layered config
_local = _flatten(_load_toml(ROOT / "paths.local.toml"))
_base = _flatten(_load_toml(ROOT / "paths.toml"))


def _get(key, env_var, default=None):
    # env var highest
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    # local
    if key in _local:
        return _render_template(_local[key], ROOT, HOME, WIN_HOME)
    # base
    if key in _base:
        return _render_template(_base[key], ROOT, HOME, WIN_HOME)
    return default


def resolve_existing_dir(primary: Path, alternatives: list) -> Path:
    primary = Path(primary)
    if primary.exists() and any(primary.iterdir()):
        return primary
    for alt in alternatives or []:
        p = Path(alt)
        if p.exists() and any(p.iterdir()):
            return p
    return primary


# Typed getters/constants
VST3_PATH = Path(_get("windows.vst3_path", "BFS2_VST3_PATH",
                      "C:\\Program Files\\Common Files\\VST3\\BIAS FX 2_x64.vst3"))
WIN_PYTHON = Path(_get("windows.win_python", "BFS2_WIN_PYTHON",
                       str(ROOT / ".venv_win" / "Scripts" / "python.exe")))
_gp = _get("windows.global_presets_dirs", "BFS2_GLOBAL_PRESETS_DIR", None)
if _gp is None:
    _gp = [str(WIN_HOME / "OneDrive" / "Documents" / "PositiveGrid" / "BIAS_FX2" / "GlobalPresets")]
GLOBAL_PRESETS_DIR = None
# pick first existing
_candidates = _gp if isinstance(_gp, list) else [_gp]
for c in _candidates:
    p = Path(c)
    if p.exists():
        GLOBAL_PRESETS_DIR = p
        break
if GLOBAL_PRESETS_DIR is None:
    GLOBAL_PRESETS_DIR = Path(_candidates[0])

DATASET_DIR = Path(_get("data.dataset_dir", "BFS2_DATASET_DIR", str(ROOT / "dataset_ready")))
_alt_ds = _get("data.alt_dataset_dirs", None, [])
if isinstance(_alt_ds, str):
    _alt_ds = [_alt_ds]
RENDERS_DIR = Path(_get("data.renders_dir", "BFS2_RENDERS_DIR", str(ROOT / "renders_v52")))
_alt_r = _get("data.alt_renders_dirs", None, [])
if isinstance(_alt_r, str):
    _alt_r = [_alt_r]
ROFORMER_MODEL_DIR = Path(_get("data.roformer_model_dir", "BFS2_ROFORMER_MODEL_DIR",
                               str(ROOT / "dataset_ready" / "roformer_models")))

# Resolve existing dirs using alternatives
DATASET_DIR = resolve_existing_dir(DATASET_DIR, [Path(x) for x in _alt_ds])
RENDERS_DIR = resolve_existing_dir(RENDERS_DIR, [Path(x) for x in _alt_r])

DI_ROOT = DATASET_DIR / "di_clips"
TEMPLATES_DIR = DATASET_DIR / "templates_v52"
STATES_DIR = DATASET_DIR / "reamp_presets" / "states"
CATALOG_PATH = DATASET_DIR / "bias_schema_catalog.json"

BACKING_DIR = DATASET_DIR / "backing_tracks"

CHECKPOINT_DIR = Path(_get("training.checkpoint_dir", "BFS2_CHECKPOINT_DIR",
                           str(ROOT / "training" / "checkpoints")))
CHECKPOINT_FT_DIR = Path(_get("training.checkpoint_ft_dir", "BFS2_CHECKPOINT_FT_DIR",
                              str(ROOT / "training" / "checkpoints_ft")))
LOG_DIR = Path(_get("training.log_dir", "BFS2_LOG_DIR", str(ROOT / "training" / "logs")))

STAGE2_OUT_DIR = Path(_get("stage2.out_dir", "BFS2_STAGE2_OUT_DIR", str(ROOT / "stage2" / "outputs")))
STAGE2_SCRATCH_DIR = Path(_get("stage2.scratch_dir", None, str(ROOT / "stage2" / ".tmp")))
