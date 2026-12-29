#!/usr/bin/env python3
"""Process raw non-guitar backing tracks into 10.0-second 44.1 kHz mono WAV chunks."""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from audio_utils import (
    MIN_RMS_DBFS,
    TARGET_PEAK_DBFS,
    TARGET_SR,
    compute_rms_dbfs,
    load_audio_mono_44k,
    save_standard_wav,
    setup_failure_logger,
    silence_fraction,
    trim_silence_edges,
)

CHUNK_SEC = 10.0
MIN_PREVIEW_SEC = 5.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SEC)
MIN_PREVIEW_SAMPLES = int(TARGET_SR * MIN_PREVIEW_SEC)
AUDIO_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}


def process_single_backing_file(task: tuple[str, str]) -> tuple[str, int, str]:
    """Load a backing track, trim silence, slice into 10s chunks (or keep >=5s previews), normalize, and save."""
    src_str, out_dir_str = task
    src = Path(src_str)
    out_dir = Path(out_dir_str)
    saved = 0

    try:
        audio = load_audio_mono_44k(src)
        trimmed = trim_silence_edges(audio, top_db=45.0)
        if trimmed.size < MIN_PREVIEW_SAMPLES:
            return src_str, 0, ""

        file_hash = hashlib.md5(src_str.encode("utf-8")).hexdigest()[:8]
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in src.stem)[:40]

        n_chunks = trimmed.size // CHUNK_SAMPLES
        if n_chunks > 0:
            windows = [
                trimmed[idx * CHUNK_SAMPLES : (idx + 1) * CHUNK_SAMPLES]
                for idx in range(n_chunks)
            ]
        else:
            windows = [trimmed]

        for idx, win in enumerate(windows):
            if silence_fraction(win, TARGET_SR) > 0.30:
                continue
            if compute_rms_dbfs(win) < MIN_RMS_DBFS:
                continue

            out_path = out_dir / f"{stem}_{file_hash}_c{idx:03d}.wav"
            save_standard_wav(out_path, win, TARGET_SR, normalize_dbfs=TARGET_PEAK_DBFS)
            saved += 1

        return src_str, saved, ""
    except Exception as exc:
        return src_str, 0, f"{type(exc).__name__}: {exc}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Slice backing tracks into 10s standardized WAV chunks.")
    parser.add_argument("--backing-raw-dir", type=Path, default=root / "raw_downloads" / "backing")
    parser.add_argument("--out-dir", type=Path, default=root / "dataset_ready" / "backing_tracks")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2))))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_failure_logger(root / "failed_files.log")

    files = sorted(
        p for p in args.backing_raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ) if args.backing_raw_dir.exists() else []
    print(f"Found {len(files)} raw backing tracks to slice into 10s chunks.")

    total_saved = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_single_backing_file, (str(p), str(args.out_dir))) for p in files]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing Backing"):
            src_str, saved, err = fut.result()
            if err:
                failed += 1
                logger.info("Backing file failed %s | %s", src_str, err)
            else:
                total_saved += saved

    print(f"Backing track processing complete: {total_saved} chunks saved (failed={failed})")


if __name__ == "__main__":
    main()
