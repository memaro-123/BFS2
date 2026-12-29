"""Recyclable Windows BIAS FX 2 render worker for Stage 2.

Works both natively on Windows and from WSL (via ``.venv_win\\Scripts\\python.exe``).
Recycles the worker subprocess every ``recycle_every`` renders (default 12)
while preserving ``lag_cache`` so BIAS FX 2 stays at fresh-process speed (~4-5s/render).
Native C++ stdout/stderr spam is muted by duplicating fd 1 to an isolated IPC
stream before loading pedalboard.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

from rendering import config as render_config

ROOT = Path(__file__).resolve().parent.parent
JSON_PREFIX = "__STAGE2_JSON__:"


def default_win_python() -> Path:
    if os.name == "nt":
        return Path(sys.executable)
    cand = ROOT / ".venv_win" / "Scripts" / "python.exe"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Windows venv python not found at {cand}; pass --win-python")


def _to_worker_path(path: Path) -> str:
    """Translate WSL /mnt/<drive>/... path to <DRIVE>:\\... when running under WSL."""
    s = str(path.resolve())
    if os.name != "nt" and s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
        drive = s[5].upper()
        rest = s[7:].replace("/", "\\")
        return f"{drive}:\\{rest}"
    return s


def _worker_main(renders_dir: Optional[Path]) -> int:
    ipc_fd = os.dup(1)
    ipc_out = os.fdopen(ipc_fd, "w", encoding="utf-8", buffering=1)
    null_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null_fd, 1)
    os.dup2(null_fd, 2)
    os.close(null_fd)

    from rendering import audio as audio_mod
    from rendering import config as render_config
    from rendering.preset import Catalog, PresetBuilder
    from rendering.runner import signature_key
    from stage2.preset_ext import build_stage2_preset

    render_root = renders_dir or (ROOT / "stage2" / ".tmp")
    render_root.mkdir(parents=True, exist_ok=True)
    tmp_preset = render_root / f".tmp_stage2_{os.getpid()}.vstpreset"

    catalog = Catalog()
    builder = PresetBuilder(catalog)
    host = audio_mod.Host()
    lag_cache: Dict[str, int] = {}
    di_cache = {}
    resample_cache: Dict[Tuple[int, int], torchaudio.transforms.Resample] = {}

    def send(obj: dict) -> None:
        ipc_out.write(JSON_PREFIX + json.dumps(obj) + "\n")
        ipc_out.flush()

    def resample_di(dry: np.ndarray, sr: int, render_sr: int) -> np.ndarray:
        if sr == render_sr:
            return dry
        key = (int(sr), int(render_sr))
        resampler = resample_cache.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(sr, render_sr)
            resample_cache[key] = resampler
        return resampler(torch.from_numpy(dry)).numpy()

    send({"ok": True, "ready": True})
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                send({"ok": True})
                break
            if cmd == "init_lag":
                lag_cache.update({str(k): int(v) for k, v in req.get("lag_cache", {}).items()})
                send({"ok": True})
                continue
            if cmd == "render":
                try:
                    spec = req["spec"]
                    di_path = Path(req["di_path"])
                    out_wav = Path(req["out_wav"])
                    render_sr = int(req.get("render_sr", render_config.SAMPLE_RATE))
                    preset_bytes, expected, signature = build_stage2_preset(builder, spec)
                    sig_key = signature_key(signature)
                    lag_cache_key = f"{sig_key}|sr={render_sr}"
                    tmp_preset.write_bytes(preset_bytes)
                    host.load_preset_file(tmp_preset)
                    builder.verify_readback(host.plugin, expected, check_amp=True)
                    lag = lag_cache.get(lag_cache_key)
                    if lag is None:
                        try:
                            lag = host.measure_lag(sample_rate=render_sr)
                        except RuntimeError:
                            lag = 0
                        lag_cache[lag_cache_key] = int(lag)
                        host.load_preset_file(tmp_preset)
                        builder.verify_readback(host.plugin, expected, check_amp=True)
                    di_key = str(di_path)
                    if di_key not in di_cache:
                        if len(di_cache) >= 16:
                            di_cache.clear()
                        di_cache[di_key] = audio_mod.read_di(di_path)
                    dry, sr = di_cache[di_key]
                    if sr != render_sr:
                        dry = resample_di(dry, sr, render_sr)
                        dry = np.ascontiguousarray(dry, dtype=np.float32)
                    wet = audio_mod.render_aligned(host, dry, render_sr, int(lag))
                    audio_mod.write_wav_atomic(out_wav, wet, sample_rate=render_sr)
                    send({"ok": True, "lag": int(lag), "lag_cache": lag_cache})
                except Exception as exc:
                    send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                continue
            if cmd == "render_multi":
                try:
                    spec = req["spec"]
                    di_paths = [Path(p) for p in req["di_paths"]]
                    out_wav = Path(req["out_wav"])
                    render_sr = int(req["render_sr"])
                    preset_bytes, expected, signature = build_stage2_preset(builder, spec)
                    sig_key = signature_key(signature)
                    lag_cache_key = f"{sig_key}|sr={render_sr}"
                    tmp_preset.write_bytes(preset_bytes)
                    host.load_preset_file(tmp_preset)
                    builder.verify_readback(host.plugin, expected, check_amp=True)
                    lag = lag_cache.get(lag_cache_key)
                    if lag is None:
                        try:
                            lag = host.measure_lag(sample_rate=render_sr)
                        except RuntimeError:
                            lag = 0
                        lag_cache[lag_cache_key] = int(lag)
                        host.load_preset_file(tmp_preset)
                        builder.verify_readback(host.plugin, expected, check_amp=True)
                    pad_samples = int(2.0 * render_sr)
                    parts: List[np.ndarray] = []
                    clip_lengths: List[int] = []
                    for idx, di_path in enumerate(di_paths):
                        di_key = str(di_path)
                        if di_key not in di_cache:
                            if len(di_cache) >= 16:
                                di_cache.clear()
                            di_cache[di_key] = audio_mod.read_di(di_path)
                        dry, sr = di_cache[di_key]
                        if sr != render_sr:
                            dry = resample_di(dry, sr, render_sr)
                        dry = np.ascontiguousarray(dry, dtype=np.float32)
                        clip_lengths.append(len(dry))
                        parts.append(dry)
                        if idx < len(di_paths) - 1:
                            parts.append(np.zeros(pad_samples, dtype=np.float32))
                    concat_dry = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
                    wet = audio_mod.render_aligned(host, concat_dry, render_sr, int(lag))
                    audio_mod.write_wav_atomic(out_wav, wet, sample_rate=render_sr)
                    slices: List[List[int]] = []
                    offset = 0
                    for clip_len in clip_lengths:
                        slices.append([offset, clip_len])
                        offset += clip_len + pad_samples
                    send({"ok": True, "lag": int(lag), "lag_cache": lag_cache, "slices": slices})
                except Exception as exc:
                    send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if tmp_preset.exists():
            try:
                tmp_preset.unlink()
            except OSError:
                pass
    return 0


class WindowsRenderPool:
    """Manages a recyclable BIAS FX 2 worker subprocess."""

    def __init__(self, scratch_dir: Path, win_python: Optional[Path] = None, recycle_every: int = 12):
        self.scratch_dir = scratch_dir
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.win_python = win_python or default_win_python()
        self.recycle_every = recycle_every
        self.lag_cache: Dict[str, int] = {}
        self.renders_in_proc = 0
        self.proc: Optional[subprocess.Popen] = None
        self.worker_id = uuid.uuid4().hex[:8]
        self.scratch_wav = self.scratch_dir / f".stage2_render_{os.getpid()}_{self.worker_id}.wav"

    def _start(self) -> None:
        self.close()
        cmd = [str(self.win_python), "-m", "stage2.render_worker", "--worker",
               "--renders-dir", _to_worker_path(self.scratch_dir)]
        self.proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
        )
        ready = self._recv()
        if not ready.get("ok"):
            raise RuntimeError(f"Render worker failed to start: {ready}")
        self.renders_in_proc = 0
        if self.lag_cache:
            self._send({"cmd": "init_lag", "lag_cache": self.lag_cache})
            self._recv()

    def _send(self, payload: dict) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def _recv(self) -> dict:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            if line.startswith(JSON_PREFIX):
                return json.loads(line[len(JSON_PREFIX) :])
        rc = self.proc.poll()
        raise RuntimeError(f"Render worker exited unexpectedly (rc={rc})")

    def render(self, spec: dict, di_path: Path, render_sr: int = render_config.SAMPLE_RATE) -> np.ndarray:
        if self.proc is None or self.renders_in_proc >= self.recycle_every:
            self._start()
        self._send({"cmd": "render", "spec": spec,
                    "di_path": _to_worker_path(di_path),
                    "out_wav": _to_worker_path(self.scratch_wav),
                    "render_sr": render_sr})
        resp = self._recv()
        self.renders_in_proc += 1
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "unknown render worker error"))
        self.lag_cache.update({str(k): int(v) for k, v in resp.get("lag_cache", {}).items()})
        wet, _sr = sf.read(str(self.scratch_wav), dtype="float32", always_2d=False)
        return np.asarray(wet, dtype=np.float32)

    def render_multi(self, spec: dict, di_paths: List[Path], render_sr: int = render_config.SAMPLE_RATE) -> tuple:
        if self.proc is None or self.renders_in_proc >= self.recycle_every:
            self._start()
        self._send({"cmd": "render_multi", "spec": spec,
                    "di_paths": [_to_worker_path(p) for p in di_paths],
                    "out_wav": _to_worker_path(self.scratch_wav),
                    "render_sr": render_sr})
        resp = self._recv()
        self.renders_in_proc += 1
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "unknown render worker error"))
        self.lag_cache.update({str(k): int(v) for k, v in resp.get("lag_cache", {}).items()})
        wet, _sr = sf.read(str(self.scratch_wav), dtype="float32", always_2d=False)
        wet = np.asarray(wet, dtype=np.float32)
        slices = resp.get("slices", [])
        return wet, slices

    def close(self) -> None:
        if self.proc is not None:
            try:
                self._send({"cmd": "quit"})
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.scratch_wav.exists():
            try:
                self.scratch_wav.unlink()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ParallelRenderPool:
    """Thread-safe pool of ``num_workers`` independent BIAS FX 2 subprocesses."""

    def __init__(
        self,
        scratch_dir: Path,
        num_workers: int = 1,
        win_python: Optional[Path] = None,
        recycle_every: int = 12,
    ):
        self.num_workers = max(1, int(num_workers))
        self.pools: List[WindowsRenderPool] = []
        try:
            for _ in range(self.num_workers):
                self.pools.append(
                    WindowsRenderPool(scratch_dir, win_python=win_python, recycle_every=recycle_every)
                )
        except BaseException:
            self.close()
            raise
        self._idle: queue.Queue[WindowsRenderPool] = queue.Queue()
        for p in self.pools:
            self._idle.put(p)
        self._lag_lock = threading.Lock()
        self._shared_lag_cache: Dict[str, int] = {}

    def render_multi(self, spec: dict, di_paths: List[Path], render_sr: int = render_config.SAMPLE_RATE) -> tuple:
        pool = self._idle.get()
        try:
            with self._lag_lock:
                if self._shared_lag_cache:
                    pool.lag_cache.update(self._shared_lag_cache)
            wet, slices = pool.render_multi(spec, di_paths, render_sr=render_sr)
            with self._lag_lock:
                self._shared_lag_cache.update(pool.lag_cache)
            return wet, slices
        finally:
            self._idle.put(pool)

    def render_batch_multi(
        self,
        items: List[Tuple[dict, List[Path]]],
        render_sr: int = render_config.SAMPLE_RATE,
    ) -> List[tuple]:
        if self.num_workers == 1 or len(items) <= 1:
            return [self.render_multi(spec, dis, render_sr=render_sr) for spec, dis in items]
        with ThreadPoolExecutor(max_workers=min(self.num_workers, len(items))) as ex:
            futs = [ex.submit(self.render_multi, spec, dis, render_sr) for spec, dis in items]
            return [f.result() for f in futs]

    def close(self) -> None:
        for p in self.pools:
            p.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--renders-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.worker:
        sys.exit(_worker_main(args.renders_dir))