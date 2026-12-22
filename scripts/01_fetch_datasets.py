#!/usr/bin/env python3
"""Task 2: Automated dataset downloader with resume/retry support for DI and backing tracks."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import requests
import soundfile as sf
from tqdm import tqdm

from audio_utils import TARGET_SR, resample_to_target, setup_failure_logger, to_mono

ZENODO_API = "https://zenodo.org/api/records"
AUDIO_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "BiasFX2-DataPipeline/1.0 (+https://zenodo.org)",
            "Accept": "application/json",
        }
    )
    return session


def request_with_retry(
    session: requests.Session,
    url: str,
    params: Optional[dict] = None,
    stream: bool = False,
    headers: Optional[dict] = None,
    retries: int = 5,
    timeout: int = 30,
) -> requests.Response:
    """Perform GET request with exponential backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = session.get(
                url,
                params=params,
                stream=stream,
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(30, 2**attempt)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"Failed GET {url} after {retries} attempts: {last_exc}")


def _download_segment(
    url: str,
    seg_path: Path,
    start: int,
    end: int,
    pbar: tqdm,
    pbar_lock: threading.Lock,
) -> Path:
    """Download a single byte-range segment with resume/retry."""
    expected_len = end - start + 1
    if seg_path.exists() and seg_path.stat().st_size == expected_len:
        with pbar_lock:
            pbar.update(expected_len)
        return seg_path

    session = make_session()
    existing = seg_path.stat().st_size if seg_path.exists() else 0
    if existing > expected_len:
        existing = 0
        seg_path.unlink(missing_ok=True)
    if existing > 0:
        with pbar_lock:
            pbar.update(existing)

    cur_start = start + existing
    while cur_start <= end:
        headers = {"Range": f"bytes={cur_start}-{end}"}
        resp = request_with_retry(session, url, stream=True, headers=headers, timeout=60)
        if resp.status_code != 206:
            raise RuntimeError(f"Expected 206 Partial Content, got {resp.status_code}")
        mode = "ab" if cur_start > start else "wb"
        with open(seg_path, mode) as f:
            for chunk in resp.iter_content(chunk_size=512 * 1024):
                if chunk:
                    f.write(chunk)
                    cur_start += len(chunk)
                    with pbar_lock:
                        pbar.update(len(chunk))
                    if cur_start > end:
                        break
    return seg_path


def download_file_resumable(
    session: requests.Session,
    url: str,
    dest: Path,
    expected_size: Optional[int] = None,
    num_streams: int = 6,
) -> Path:
    """Download a file with multi-stream HTTP Range resume and single-stream fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        print(f"[SKIP] Already downloaded: {dest.name} ({expected_size / 1e6:.1f} MB)")
        return dest

    # Probe Range support if file is large (> 20 MB)
    total_size = expected_size
    supports_range = False
    if total_size is None or total_size > 20 * 1024 * 1024:
        try:
            probe = request_with_retry(
                session, url, headers={"Range": "bytes=0-1023"}, stream=True, timeout=30
            )
            supports_range = probe.status_code == 206
            cr = probe.headers.get("Content-Range", "")
            if "/" in cr and total_size is None:
                total_str = cr.split("/")[-1]
                if total_str.isdigit():
                    total_size = int(total_str)
            probe.close()
        except Exception:
            supports_range = False

    if supports_range and total_size and total_size > 20 * 1024 * 1024 and num_streams > 1:
        seg_dir = dest.parent / f".{dest.name}.segs"
        seg_dir.mkdir(parents=True, exist_ok=True)
        seg_size = max(8 * 1024 * 1024, (total_size + num_streams - 1) // num_streams)
        ranges: list[tuple[int, int, int]] = []
        pos = 0
        idx = 0
        while pos < total_size:
            end = min(total_size - 1, pos + seg_size - 1)
            ranges.append((idx, pos, end))
            pos = end + 1
            idx += 1

        pbar_lock = threading.Lock()
        with tqdm(total=total_size, unit="B", unit_scale=True, desc=f"{dest.name} ({len(ranges)}x)") as pbar:
            with ThreadPoolExecutor(max_workers=num_streams) as pool:
                futs = [
                    pool.submit(
                        _download_segment,
                        url,
                        seg_dir / f"seg_{i:03d}.part",
                        s,
                        e,
                        pbar,
                        pbar_lock,
                    )
                    for i, s, e in ranges
                ]
                for fut in as_completed(futs):
                    fut.result()

        part = dest.with_suffix(dest.suffix + ".part")
        with open(part, "wb") as out_f:
            for i, _, _ in ranges:
                seg_file = seg_dir / f"seg_{i:03d}.part"
                with open(seg_file, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
        part.replace(dest)
        shutil.rmtree(seg_dir, ignore_errors=True)
        return dest

    # Single-stream fallback
    part = dest.with_suffix(dest.suffix + ".part")
    resume_pos = part.stat().st_size if part.exists() else 0

    headers = {}
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    resp = request_with_retry(session, url, stream=True, headers=headers, timeout=60)
    if resp.status_code == 200 and resume_pos > 0:
        resume_pos = 0
        part.unlink(missing_ok=True)

    total_header = resp.headers.get("Content-Length")
    total_bytes = (
        resume_pos + int(total_header)
        if total_header is not None
        else expected_size
    )

    mode = "ab" if resume_pos > 0 and resp.status_code == 206 else "wb"
    with open(part, mode) as f, tqdm(
        total=total_bytes,
        initial=resume_pos,
        unit="B",
        unit_scale=True,
        desc=dest.name,
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    part.replace(dest)
    return dest


def extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract .zip or .tar.gz safely if marker file is not yet present."""
    marker = dest_dir / f".extracted_{archive_path.name}.done"
    if marker.exists():
        print(f"[SKIP] Already extracted: {archive_path.name}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {archive_path.name} -> {dest_dir}")
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif archive_path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")
    marker.write_text("ok\n", encoding="utf-8")


def fetch_guitarset(session: requests.Session, raw_dir: Path) -> None:
    """Fetch GuitarSet clean pickup DI audio from Zenodo record 3371780."""
    print("\n=== Fetching GuitarSet (Zenodo 3371780) ===")
    record = request_with_retry(session, f"{ZENODO_API}/3371780").json()
    files = {f["key"]: f for f in record.get("files", [])}
    target_key = (
        "audio_mono-pickup_mix.zip"
        if "audio_mono-pickup_mix.zip" in files
        else "audio_hex-pickup_debleeded.zip"
    )
    info = files[target_key]
    url = info["links"]["self"]
    archive = download_file_resumable(
        session,
        url,
        raw_dir / "archives" / target_key,
        expected_size=info.get("size"),
    )
    extract_archive(archive, raw_dir / "guitarset")


def fetch_idmt_smt_guitar(session: requests.Session, raw_dir: Path) -> None:
    """Search Zenodo for IDMT-SMT-Guitar and download electric guitar DI audio."""
    print("\n=== Searching & Fetching IDMT-SMT-Guitar (Zenodo) ===")
    search = request_with_retry(
        session,
        ZENODO_API,
        params={"q": "IDMT-SMT-Guitar", "size": 5},
    ).json()
    hits = search.get("hits", {}).get("hits", [])
    chosen = None
    for hit in hits:
        title = hit.get("metadata", {}).get("title", "")
        if "guitar" in title.lower() and hit.get("files"):
            chosen = hit
            break
    if not chosen:
        raise RuntimeError("Could not locate IDMT-SMT-Guitar record with files on Zenodo.")

    file_info = next(
        (f for f in chosen["files"] if f["key"].lower().endswith(".zip")),
        chosen["files"][0],
    )
    print(f"Found record {chosen['id']}: {chosen['metadata'].get('title')} -> {file_info['key']}")
    archive = download_file_resumable(
        session,
        file_info["links"]["self"],
        raw_dir / "archives" / file_info["key"],
        expected_size=file_info.get("size"),
    )
    extract_archive(archive, raw_dir / "idmt_smt_guitar")


def _classify_stem_role(name: str) -> str:
    low = name.lower()
    if any(tok in low for tok in ("guitar", "gtr", "ukulele", "banjo", "mandolin")):
        return "guitar"
    if any(tok in low for tok in ("drum", "kick", "snare", "hihat", "perc", "cymbal", "tom")):
        return "drums"
    if "bass" in low and "bassoon" not in low:
        return "bass"
    if any(tok in low for tok in ("vocal", "vox", "singer", "voice", "choir", "rap")):
        return "vocals"
    return "other"


def _iter_multitrack_dirs(root: Path) -> Iterable[Path]:
    """Yield song directories containing stem audio files."""
    for dirpath, _, filenames in os.walk(root):
        p = Path(dirpath)
        audio_files = [f for f in filenames if Path(f).suffix.lower() in AUDIO_EXTS]
        if len(audio_files) >= 2:
            # Prefer stem directories over raw/mix singletons
            if "stems" in p.name.lower() or "raw" not in p.name.lower():
                yield p


def build_backing_tracks_from_multitracks(
    multitrack_root: Path,
    backing_dir: Path,
    logger,
) -> int:
    """Sum drums+bass+vocals stems without guitar into clean backing tracks."""
    backing_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    seen_songs: set[str] = set()

    for song_dir in sorted(_iter_multitrack_dirs(multitrack_root)):
        song_name = song_dir.parent.name if song_dir.name.lower() in {"stems", "raw"} else song_dir.name
        if song_name in seen_songs:
            continue

        stem_files = sorted(
            p for p in song_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        # Check metadata YAML if present (MedleyDB format)
        yaml_candidates = list(song_dir.parent.glob("*METADATA.yaml")) + list(song_dir.glob("*METADATA.yaml"))
        yaml_roles: dict[str, str] = {}
        if yaml_candidates:
            try:
                text = yaml_candidates[0].read_text(encoding="utf-8", errors="ignore")
                cur_file = None
                for line in text.splitlines():
                    s = line.strip()
                    if s.startswith("filename:"):
                        cur_file = s.split(":", 1)[1].strip().strip("'\"")
                    elif s.startswith("instrument:") and cur_file:
                        inst = s.split(":", 1)[1].strip().strip("'\"")
                        yaml_roles[cur_file] = _classify_stem_role(inst)
            except Exception:
                pass

        roles_present: set[str] = set()
        kept_stems: list[Path] = []
        has_guitar = False
        for sf_path in stem_files:
            if "mix" in sf_path.stem.lower():
                continue
            role = yaml_roles.get(sf_path.name) or _classify_stem_role(sf_path.stem)
            roles_present.add(role)
            if role == "guitar":
                has_guitar = True
            elif role in {"drums", "bass", "vocals", "other"}:
                kept_stems.append(sf_path)

        # Require drums + bass (+ vocals if present) and strictly NO guitar stem
        if has_guitar or not ({"drums", "bass"} <= roles_present):
            continue
        # Prefer tracks with vocals too, or keep clean drums+bass+vocals when available
        non_guitar_core = [
            p for p in kept_stems
            if (yaml_roles.get(p.name) or _classify_stem_role(p.stem)) in {"drums", "bass", "vocals"}
        ]
        if not non_guitar_core:
            continue

        out_path = backing_dir / f"{song_name}_backing.wav"
        if out_path.exists():
            seen_songs.add(song_name)
            created += 1
            continue

        try:
            mix_sum: Optional[np.ndarray] = None
            for sp in non_guitar_core:
                audio, sr = sf.read(str(sp), always_2d=False, dtype="float32")
                mono = resample_to_target(to_mono(audio), sr, TARGET_SR)
                if mix_sum is None:
                    mix_sum = mono.astype(np.float64)
                else:
                    n = min(len(mix_sum), len(mono))
                    mix_sum = mix_sum[:n] + mono[:n].astype(np.float64)
            if mix_sum is not None and mix_sum.size > 0:
                peak = float(np.max(np.abs(mix_sum)))
                if peak > 1e-6:
                    mix_sum = (mix_sum / peak) * 0.8912509
                sf.write(str(out_path), mix_sum.astype(np.float32), TARGET_SR, subtype="FLOAT")
                seen_songs.add(song_name)
                created += 1
                print(f"[BACKING] Saved {out_path.name} from {len(non_guitar_core)} stems ({sorted(roles_present)})")
        except Exception as exc:
            logger.info("Failed summing backing %s: %s", song_dir, exc)

    return created


MUSDB18_PREVIEW_URL = (
    "https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip"
)


def extract_musdb18_backing_tracks(musdb_root: Path, backing_dir: Path, logger) -> int:
    """Extract drums (1) + bass (2) + vocals (4) stems from MUSDB18 .stem.mp4 without other/guitar (3)."""
    backing_dir.mkdir(parents=True, exist_ok=True)
    stem_files = sorted(musdb_root.rglob("*.stem.mp4"))
    created = 0
    for stem_mp4 in tqdm(stem_files, desc="Summing MUSDB18 stems"):
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem_mp4.stem.replace(".stem", ""))
        out_path = backing_dir / f"musdb_{safe_name}_backing.wav"
        if out_path.exists():
            created += 1
            continue
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(stem_mp4),
            "-filter_complex",
            "[0:1][0:2][0:4]amix=inputs=3:duration=shortest:normalize=0,aformat=channel_layouts=mono,aresample=44100",
            "-c:a",
            "pcm_f32le",
            str(out_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            created += 1
        except Exception as exc:
            logger.info("Failed extracting MUSDB18 stems from %s | %s", stem_mp4, exc)
    return created


def fetch_open_multitracks(session: requests.Session, raw_dir: Path, logger) -> None:
    """Fetch open multitrack stems (MUSDB18 open previews + MedleyDB Sample) and sum non-guitar backing tracks."""
    print("\n=== Fetching Open Multitrack Backing Stems (MUSDB18 previews & MedleyDB) ===")
    mt_dir = raw_dir / "multitracks"
    backing_dir = raw_dir / "backing"

    # 1) MUSDB18 7-second open previews (drums + bass + vocals without 'other'/guitar)
    musdb_zip = raw_dir / "archives" / "MUSDB18-7-STEMS.zip"
    try:
        download_file_resumable(session, MUSDB18_PREVIEW_URL, musdb_zip, expected_size=147209385)
        musdb_dir = mt_dir / "musdb18_previews"
        extract_archive(musdb_zip, musdb_dir)
        m_count = extract_musdb18_backing_tracks(musdb_dir, backing_dir, logger)
        print(f"Extracted {m_count} non-guitar backing tracks from MUSDB18 open previews.")
    except Exception as exc:
        logger.info("MUSDB18 open previews fetch failed | %s", exc)

    # 2) MedleyDB open sample stems (if any track has drums+bass without guitar)
    queries = ["MedleyDB Sample"]
    for q in queries:
        search = request_with_retry(
            session,
            ZENODO_API,
            params={"q": q, "size": 3},
        ).json()
        for hit in search.get("hits", {}).get("hits", []):
            for f in hit.get("files", []):
                key = f["key"]
                size = f.get("size", 0)
                if key.lower().endswith((".tar.gz", ".tgz", ".zip")) and 10_000_000 < size < 2_000_000_000:
                    archive = download_file_resumable(
                        session,
                        f["links"]["self"],
                        raw_dir / "archives" / key,
                        expected_size=size,
                    )
                    extract_archive(archive, mt_dir / f"rec_{hit['id']}")
                    break
            break

    mdb_count = build_backing_tracks_from_multitracks(mt_dir, backing_dir, logger)
    total_backing = len(list(backing_dir.glob("*.wav"))) if backing_dir.exists() else 0
    print(f"Total non-guitar backing tracks in {backing_dir}: {total_backing} (MedleyDB added {mdb_count})")


def ingest_local_folder(local_folder: Path, custom_di_dir: Path, logger) -> int:
    """Copy any personal DI audio files from local_folder into raw_downloads/custom_di/."""
    custom_di_dir.mkdir(parents=True, exist_ok=True)
    if not local_folder.exists():
        print(f"[INFO] Local folder does not exist, skipping: {local_folder}")
        return 0
    copied = 0
    for src in local_folder.rglob("*"):
        if src.is_file() and src.suffix.lower() in AUDIO_EXTS:
            dst = custom_di_dir / src.name
            try:
                if src.resolve() != dst.resolve() and not dst.exists():
                    shutil.copy2(src, dst)
                copied += 1
            except Exception as exc:
                logger.info("Failed copying local DI %s: %s", src, exc)
    print(f"[LOCAL] Found/ingested {copied} custom DI files in {custom_di_dir}")
    return copied


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Download open-license guitar DI & backing datasets.")
    parser.add_argument("--raw-dir", type=Path, default=root / "raw_downloads")
    parser.add_argument(
        "--local-folder",
        type=Path,
        default=root / "raw_downloads" / "custom_di",
        help="Personal DI folder to ingest into raw_downloads/custom_di/.",
    )
    parser.add_argument("--skip-guitarset", action="store_true")
    parser.add_argument("--skip-idmt", action="store_true")
    parser.add_argument("--skip-backing", action="store_true")
    args = parser.parse_args()

    logger = setup_failure_logger(root / "failed_files.log")
    session = make_session()

    if not args.skip_guitarset:
        fetch_guitarset(session, args.raw_dir)
    if not args.skip_idmt:
        fetch_idmt_smt_guitar(session, args.raw_dir)
    if not args.skip_backing:
        fetch_open_multitracks(session, args.raw_dir, logger)
    ingest_local_folder(args.local_folder, args.raw_dir / "custom_di", logger)


if __name__ == "__main__":
    main()
