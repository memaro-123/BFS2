#!/usr/bin/env python3
"""
Worker-count sweep for the BIAS FX 2 re-amp pipeline.

Runs a small fixed workload through `08_windows_batch_reamp.py --full` at several
worker counts and reports wall-clock throughput so you can pick the best setting
before committing to the 14,016-render batch.

Each sample is (clips_per_cat * 4 categories * 4 amps) renders. Plugin startup is
included, so very small samples make the higher worker counts look slightly worse
than they will be on the full batch.

Usage:
    python scripts/08d_sweep_workers.py
    python scripts/08d_sweep_workers.py --workers 2,4,6 --clips-per-cat 6

WARNING: results are only meaningful on an otherwise idle machine. The script
refuses to run if it sees other python.exe processes unless --force is given.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BATCH = os.path.join(BASE, 'scripts', '08_windows_batch_reamp.py')
TMP_OUT = os.path.join(BASE, 'dataset_ready', '_sweep_tmp')
CATEGORIES = ['chugs', 'chords', 'lead', 'synth_sweeps']
AMPS_PER_CLIP = 4


def other_python_processes():
    """Count python.exe processes other than this interpreter (Windows)."""
    try:
        out = subprocess.check_output(
            ['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV', '/NH'],
            text=True, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if not line or 'python.exe' not in line.lower():
            continue
        cols = [c.strip('"') for c in line.split('","')]
        pid = cols[1].strip('"') if len(cols) > 1 else '?'
        if pid != str(os.getpid()):
            pids.append(pid)
    return pids


def main():
    ap = argparse.ArgumentParser(description='Sweep worker counts for BIAS FX 2 re-amp')
    ap.add_argument('--workers', default='2,4,6,8',
                    help='comma-separated worker counts to test (default: 2,4,6,8)')
    ap.add_argument('--clips-per-cat', type=int, default=4,
                    help='clips sampled per category (default: 4)')
    ap.add_argument('--gain', type=float, default=-12.0)
    ap.add_argument('--buffer-size', type=int, default=512)
    ap.add_argument('--subtype', default='PCM_16', choices=['FLOAT', 'PCM_16'])
    ap.add_argument('--force', action='store_true',
                    help='run even if other python processes are active')
    ap.add_argument('--keep', action='store_true', help='keep the temp output folder')
    args = ap.parse_args()

    workers = [int(w) for w in args.workers.split(',') if w.strip()]
    if not workers:
        ap.error('no worker counts given')

    others = other_python_processes()
    if others and not args.force:
        print(f'Refusing to run: {len(others)} other python.exe process(es) active '
              f'(pids: {", ".join(others)}).')
        print('Wait for them to finish, or pass --force to benchmark anyway '
              '(results will be unreliable).')
        return 1

    renders_per_run = args.clips_per_cat * len(CATEGORIES) * AMPS_PER_CLIP
    print('=== WORKER-COUNT SWEEP ===')
    print(f'workers to test: {workers}')
    print(f'per run: {args.clips_per_cat} clips/category x {len(CATEGORIES)} '
          f'categories x {AMPS_PER_CLIP} amps = {renders_per_run} renders')
    print(f'subtype={args.subtype} buffer={args.buffer_size} gain={args.gain}dB')
    print(f'Estimated total time: {len(workers) * (renders_per_run * 3 + 30) / 60:.0f}'
          f'-{len(workers) * (renders_per_run * 12 + 30) / 60:.0f} min\n')

    results = []
    for w in workers:
        if os.path.exists(TMP_OUT):
            shutil.rmtree(TMP_OUT, ignore_errors=True)

        cmd = [
            sys.executable, BATCH, '--full',
            '--workers', str(w),
            '--limit', str(args.clips_per_cat),
            '--out', TMP_OUT,
            '--overwrite',
            '--gain', str(args.gain),
            '--buffer-size', str(args.buffer_size),
            '--subtype', args.subtype,
        ]
        print('=' * 72)
        print(f'RUN workers={w}')
        print('=' * 72)
        t0 = time.time()
        code = subprocess.call(cmd)
        dt = time.time() - t0
        if code != 0:
            print(f'  run failed (exit {code}); skipping')
            continue

        rate = renders_per_run / dt if dt > 0 else 0.0
        projected_h = 14016 / rate / 3600 if rate > 0 else float('inf')
        results.append((w, dt, rate, projected_h))
        print(f'--> workers={w}: {dt:.1f}s, {rate:.3f} renders/s, '
              f'projected full batch {projected_h:.1f} h\n')

        if not args.keep:
            shutil.rmtree(TMP_OUT, ignore_errors=True)

    print('=' * 72)
    print('SUMMARY')
    print('=' * 72)
    print(f'{"workers":>8} | {"wall (s)":>9} | {"renders/s":>10} | {"full batch (h)":>15}')
    print('-' * 55)
    for w, dt, rate, proj in sorted(results, key=lambda r: r[2], reverse=True):
        print(f'{w:>8} | {dt:>9.1f} | {rate:>10.3f} | {proj:>15.1f}')

    if results:
        best = max(results, key=lambda r: r[2])
        print(f'\nBest throughput: --workers {best[0]} '
              f'({best[2]:.3f} renders/s, ~{best[3]:.1f} h full batch)')

    if args.keep and os.path.exists(TMP_OUT):
        print(f'\nKept temp output at {TMP_OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
