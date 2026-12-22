#!/usr/bin/env python3
"""Task 5: Audit dataset_ready/ audio files and generate dataset_ready/manifest.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from audio_utils import TARGET_SR, compute_rms_dbfs, linear_to_dbfs, setup_failure_logger

CATEGORIES = {
    "chugs": Path("di_clips") / "chugs",
    "chords": Path("di_clips") / "chords",
    "lead": Path("di_clips") / "lead",
    "synth_sweeps": Path("di_clips") / "synth_sweeps",
    "backing_tracks": Path("backing_tracks"),
}


def audit_dataset(dataset_dir: Path, logger) -> dict[str, Any]:
    """Scan all dataset_ready WAVs, check audio compliance, and return manifest dict."""
    summary: dict[str, Any] = {}
    files_manifest: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []

    for label, rel_path in CATEGORIES.items():
        folder = dataset_dir / rel_path
        wavs = sorted(folder.glob("*.wav")) if folder.exists() else []
        clip_count = 0
        total_sec = 0.0
        bad_sr = 0
        bad_ch = 0
        clipped = 0

        for wav in wavs:
            try:
                info = sf.info(str(wav))
                audio, sr = sf.read(str(wav), always_2d=False, dtype="float32")
                dur = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
                peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                peak_db = linear_to_dbfs(peak)
                rms_db = compute_rms_dbfs(audio)

                is_valid_sr = info.samplerate == TARGET_SR
                is_mono = info.channels == 1
                is_clipped = peak > 1.0

                if not is_valid_sr:
                    bad_sr += 1
                    issues.append({"file": str(wav), "issue": f"sample_rate={info.samplerate}"})
                if not is_mono:
                    bad_ch += 1
                    issues.append({"file": str(wav), "issue": f"channels={info.channels}"})
                if is_clipped:
                    clipped += 1
                    issues.append({"file": str(wav), "issue": f"clipped_peak={peak:.4f}"})

                clip_count += 1
                total_sec += dur
                files_manifest.append(
                    {
                        "category": label,
                        "path": str(wav.relative_to(dataset_dir)),
                        "sample_rate": info.samplerate,
                        "channels": info.channels,
                        "subtype": info.subtype,
                        "duration_sec": round(dur, 4),
                        "peak_dbfs": round(peak_db, 2),
                        "rms_dbfs": round(rms_db, 2),
                    }
                )
            except Exception as exc:
                logger.info("Audit failed %s | %s", wav, exc)
                issues.append({"file": str(wav), "issue": f"read_error: {exc}"})

        summary[label] = {
            "clip_count": clip_count,
            "total_duration_sec": round(total_sec, 2),
            "total_duration_min": round(total_sec / 60.0, 2),
            "bad_sample_rate": bad_sr,
            "non_mono": bad_ch,
            "clipped": clipped,
        }

    total_clips = sum(v["clip_count"] for v in summary.values())
    total_sec = round(sum(v["total_duration_sec"] for v in summary.values()), 2)

    return {
        "target_sample_rate": TARGET_SR,
        "target_channels": 1,
        "summary": summary,
        "total_clips": total_clips,
        "total_duration_sec": total_sec,
        "total_duration_min": round(total_sec / 60.0, 2),
        "issue_count": len(issues),
        "issues": issues,
        "files": files_manifest,
    }


def print_summary_table(manifest: dict[str, Any]) -> None:
    """Print an ASCII summary table of clip counts and durations per category."""
    header = f"{'Category':<16} | {'Clips':>7} | {'Duration (s)':>12} | {'Duration (m)':>12} | {'Issues':>6}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for cat, stats in manifest["summary"].items():
        cat_issues = stats["bad_sample_rate"] + stats["non_mono"] + stats["clipped"]
        print(
            f"{cat:<16} | {stats['clip_count']:>7d} | "
            f"{stats['total_duration_sec']:>12.2f} | {stats['total_duration_min']:>12.2f} | {cat_issues:>6d}"
        )
    print(sep)
    print(
        f"{'TOTAL':<16} | {manifest['total_clips']:>7d} | "
        f"{manifest['total_duration_sec']:>12.2f} | {manifest['total_duration_min']:>12.2f} | {manifest['issue_count']:>6d}"
    )
    print(sep + "\n")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Audit dataset_ready/ and write manifest.json.")
    parser.add_argument("--dataset-dir", type=Path, default=root / "dataset_ready")
    args = parser.parse_args()

    logger = setup_failure_logger(root / "failed_files.log")
    manifest = audit_dataset(args.dataset_dir, logger)
    manifest_path = args.dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print_summary_table(manifest)
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
