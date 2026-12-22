#!/usr/bin/env python3
"""
Optimized Windows batch re-amp for BIAS FX 2.

Design (v2):
- One task = one DI clip -> ALL four amps. The DI file is read once and the
  four wet files are written inside the worker, so no audio arrays cross the
  process boundary and the parent never becomes a serial disk-write bottleneck.
- Plugins are loaded once per worker (4 instances) and reused for the whole run.
- Bounded in-flight tasks (no 14k-future memory spike / IPC backpressure).
- Resume support: clips whose outputs already exist are skipped; partially
  rendered clips only render the missing amps.
- Optional worker recycling (`--tasks-per-child`) in case long-lived plugin
  instances degrade.
- Progress/ETA, failure log, disk-space pre-check.

Typical use:
    python scripts/08_windows_batch_reamp.py --sanity
    python scripts/08_windows_batch_reamp.py --full --workers 4
    python scripts/08d_sweep_workers.py

Output layout:
    dataset_ready/reamped/{category}/{amp}/{clip}.wav
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pedalboard as pb
import soundfile as sf

from _pipeline_common import (
    BASE, VST, STATES_DIR, LATENCY_PATH,
    AMPS, CATEGORIES, SR, CLIP_SECONDS, BUFFER_SIZE,
    load_amp_states, load_latency, default_workers,
    mute_native_output, reopen_log,
    PluginPool, load_di_mono, to_stereo, render_with_latency,
    write_wav_atomic, collect_di_clips,
)

# ---------------------------------------------------------------------------
# Paths (kept at module level for importability by benchmark scripts)
# ---------------------------------------------------------------------------
FAILED_LOG = os.path.join(BASE, 'failed_files.log')
SANITY_OUT = os.path.join(BASE, 'dataset_ready', 'sanity_check')
FULL_OUT = os.path.join(BASE, 'dataset_ready', 'reamped')


def load_latency_for_amps(align: bool, amps=None):
    """Per-amp alignment lag in samples, restricted to the given amps."""
    all_lags = load_latency(align)
    amps = amps or AMPS
    return {a: all_lags[a] for a in amps}


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

def init_worker(vst_path, amp_states, latency, buffer_size):
    """Load one BIAS FX 2 instance per amp, once per worker process."""
    global _pool
    mute_native_output()
    _pool = PluginPool(vst_path, amp_states, latency, buffer_size)


def _verify_written(path, expected_frames, sr):
    """Integrity check on a just-written wav: exists, non-zero size, exact
    frame count and sample rate from the header, non-silent peak.
    Returns (ok, detail)."""
    try:
        if not os.path.exists(path):
            return False, 'missing after write'
        if os.path.getsize(path) <= 0:
            return False, 'empty file'
        info = sf.info(path)
        if int(info.frames) != int(expected_frames):
            return False, f'frames {info.frames} != {expected_frames}'
        if int(info.samplerate) != int(sr):
            return False, f'sr {info.samplerate} != {sr}'
        data, _ = sf.read(path, dtype='float32', always_2d=False)
        if len(data) == 0 or float(abs(data).max()) < 0.01:
            return False, 'silent output'
        return True, 'ok'
    except Exception as exc:
        return False, f'{type(exc).__name__}: {exc}'


def _output_ok(path):
    """Cheap resume check: an existing output only counts as done when it
    is non-empty and has a readable header with frames."""
    try:
        if not os.path.exists(path) or os.path.getsize(path) <= 0:
            return False
        return int(sf.info(path).frames) > 0
    except Exception:
        return False


def render_clip(clip_path, out_paths, amps, sr, input_gain_db, subtype, align=True,
                retries=3):
    """Render one DI clip through each requested amp and write the wet files.

    Runs inside a worker process. Each amp is retried up to ``retries``
    times (with backoff) on plugin exceptions or failed post-write
    integrity checks; only permanently failed amps are reported.
    Returns (rendered_count, [error strings]).
    """
    x = load_di_mono(clip_path, input_gain_db)
    stereo = to_stereo(x)
    n = stereo.shape[1]

    rendered = 0
    errors = []
    for amp in amps:
        out_path = out_paths[amp]
        tmp_path = out_path + '.partial'
        last_error = None
        for attempt in range(1, retries + 2):
            try:
                wet = _pool.render(amp, stereo, sr, align)
                write_wav_atomic(out_path, wet, sr, subtype)
                ok, detail = _verify_written(out_path, n, sr)
                if not ok:
                    raise RuntimeError(f'integrity check failed: {detail}')
                rendered += 1
                last_error = None
                break
            except Exception as exc:  # transient VST failures: retry with backoff
                last_error = f'{os.path.basename(out_path)} attempt {attempt}/{retries + 1}: {exc!r}'
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
                if attempt <= retries:
                    time.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))
        if last_error is not None:
            errors.append(f'{last_error} (permanent, {retries + 1} attempts)')
    return rendered, errors


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------

def _collect_tasks(category, output_base, limit, overwrite, amps=None):
    """Build (clip_path, out_paths, missing_amps) tasks and count fully-done clips."""
    amps = amps or AMPS
    clip_dir = os.path.join(BASE, 'dataset_ready', 'di_clips', category)
    clips = sorted(glob.glob(os.path.join(clip_dir, '*.wav')))
    if limit:
        clips = clips[:limit]

    for amp in amps:
        os.makedirs(os.path.join(output_base, category, amp), exist_ok=True)

    tasks = []
    skipped = 0
    for clip_path in clips:
        clip_name = Path(clip_path).stem
        out_paths = {
            amp: os.path.join(output_base, category, amp, f'{clip_name}.wav')
            for amp in AMPS
        }
        if overwrite:
            missing = list(amps)
        else:
            # Resume trusts only intact outputs (non-empty, readable header);
            # corrupt/truncated files from an interrupted run are re-rendered.
            missing = [amp for amp in amps if not _output_ok(out_paths[amp])]
        if missing:
            tasks.append((clip_path, out_paths, missing))
        else:
            skipped += 1
    return tasks, skipped


def process_category(executor, category, tasks, skipped, max_workers, input_gain_db,
                     buffer_size, subtype, align=True, amps=None, progress_every=20,
                     retries=3):
    """Render pre-collected clip tasks for one category using a shared pool.

    Per-clip retry rounds: worker-level per-amp retries happen inside
    render_clip; this parent loop additionally re-queues tasks whose worker
    process died (future exception) for up to 2 extra rounds with backoff.
    Progress is persisted to <output_base>/reamp_manifest.jsonl after every
    completed task, and errors are returned for immediate failed-logging.
    """
    total = len(tasks)
    stats = {'processed': 0, 'skipped': skipped, 'failed': 0, 'errors': []}
    if total == 0:
        print(f'  {category}: nothing to do ({skipped} already rendered)')
        return stats

    # Manifest lives at <output_base>/reamp_manifest.jsonl; output_base is
    # two levels above <base>/<category>/<amp>/<clip>.wav task paths.
    manifest_path = None
    if tasks:
        first_out = next(iter(tasks[0][1].values()))
        base_dir = Path(first_out).parents[2]
        manifest_path = base_dir / 'reamp_manifest.jsonl'

    def append_manifest(record):
        if manifest_path is None:
            return
        try:
            with open(manifest_path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(record) + chr(10))
        except OSError:
            pass

    print(f'  {category}: {total} clips to render '
          f'({skipped} already done), workers={max_workers}, retries={retries}')
    t0 = time.time()
    done = 0
    current = list(tasks)
    for round_no in range(3):
        if not current:
            break
        if round_no:
            delay = min(2 ** round_no, 8)
            print(f'  {category}: retry round {round_no} for {len(current)} crashed task(s), backing off {delay}s')
            time.sleep(delay)
        crashed = []
        inflight_cap = max(2, max_workers * 2)
        task_iter = iter(current)
        pending = {}

        def submit_one():
            try:
                clip_path, out_paths, missing = next(task_iter)
            except StopIteration:
                return False
            future = executor.submit(
                render_clip, clip_path, out_paths, missing, SR,
                input_gain_db, subtype, align, retries,
            )
            pending[future] = (clip_path, out_paths, missing)
            return True

        while len(pending) < inflight_cap and submit_one():
            pass

        while pending:
            finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for future in finished:
                clip_path, out_paths, missing = pending.pop(future)
                clip_name = Path(clip_path).stem
                try:
                    rendered, errors = future.result()
                    stats['processed'] += rendered
                    stats['failed'] += len(errors)
                    stats['errors'].extend(errors)
                    still_missing = [a for a in missing if not _output_ok(out_paths[a])]
                    append_manifest({'ts': time.strftime('%Y-%m-%dT%H:%M:%S'), 'category': category,
                                     'clip': clip_name, 'round': round_no,
                                     'done_amps': [a for a in missing if a not in still_missing],
                                     'failed_amps': still_missing, 'errors': errors})
                except Exception as exc:
                    still_missing = [a for a in missing if not _output_ok(out_paths[a])]
                    err = f'{clip_name}: worker crashed: {exc!r}'
                    stats['failed'] += len(still_missing)
                    stats['errors'].append(err)
                    append_manifest({'ts': time.strftime('%Y-%m-%dT%H:%M:%S'), 'category': category,
                                     'clip': clip_name, 'round': round_no,
                                     'done_amps': [], 'failed_amps': still_missing,
                                     'errors': [err]})
                    if still_missing and round_no < 2:
                        crashed.append((clip_path, out_paths, still_missing))
                done += 1

                if done % progress_every == 0 or done == total:
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (total - done) / rate if rate > 0 else 0.0
                    rps = stats['processed'] / elapsed if elapsed > 0 else 0.0
                    print(f'    {done}/{total} clips | {rate:.2f} clips/s | '
                          f'{rps:.2f} renders/s | ETA {eta/60:.1f} min')

                while len(pending) < inflight_cap and submit_one():
                    pass
        current = crashed

    stats['elapsed'] = time.time() - t0
    return stats


def _log_errors(errors):
    if not errors:
        return
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(FAILED_LOG, 'a', encoding='utf-8') as f:
        for err in errors:
            f.write(f'{stamp} | reamp | {err}\n')


def _check_disk(subtype, total_renders):
    bytes_per_render = int(SR * CLIP_SECONDS) * (4 if subtype == 'FLOAT' else 2)
    need_gb = total_renders * bytes_per_render / 1e9
    try:
        free_gb = shutil.disk_usage('C:\\').free / 1e9
    except OSError:
        return
    print(f'Disk: need ~{need_gb:.1f} GB for {total_renders} renders '
          f'({subtype}), free on C: {free_gb:.1f} GB')
    if free_gb < need_gb + 5:
        print('  WARNING: low free space; the batch may run out of disk.')


def run_full_batch(max_workers, input_gain_db, buffer_size, subtype, output_base,
                   overwrite, tasks_per_child, limit, align=True, amp=None, retries=3):
    amps = [amp] if amp else list(AMPS)
    tag = f'[{amp}] ' if amp else ''
    print(f'=== FULL BATCH RE-AMP ===')
    print(f'{tag}workers={max_workers}  gain={input_gain_db}dB  '
          f'buffer={buffer_size}  subtype={subtype}  out={output_base}')

    amp_states = {a: s for a, s in load_amp_states(amps).items() if a in amps}
    latency = load_latency_for_amps(align, amps)
    if align:
        print('Latency alignment (samples): ' +
              ', '.join(f'{a}={latency[a]}' for a in amps))
    else:
        print('Latency alignment: OFF')
    os.makedirs(output_base, exist_ok=True)
    # In-flight temp files from a previous hard kill; resume ignores them, but
    # they waste disk until swept.
    for stale in glob.glob(os.path.join(output_base, '*', '*', '*.partial')):
        try:
            os.remove(stale)
        except OSError:
            pass

    n_clips = 0
    for cat in CATEGORIES:
        clip_dir = os.path.join(BASE, 'dataset_ready', 'di_clips', cat)
        n = len(glob.glob(os.path.join(clip_dir, '*.wav')))
        n_clips += min(n, limit) if limit else n
    _check_disk(subtype, n_clips * len(amps))

    t0 = time.time()
    total = {'processed': 0, 'skipped': 0, 'failed': 0, 'errors': []}

    # Collect all work up front so we only pay plugin-load cost when there is
    # actually something to render.
    per_category = []
    for cat in CATEGORIES:
        tasks, skipped = _collect_tasks(cat, output_base, limit, overwrite, amps)
        per_category.append((cat, tasks, skipped))
        total['skipped'] += skipped

    pending_tasks = sum(len(tasks) for _, tasks, _ in per_category)
    if pending_tasks == 0:
        print('\nNothing to render: all clips already exist '
              f'({total["skipped"]} skipped). Use --overwrite to redo them.')
        return

    # One pool for the whole run: plugins are loaded once per worker instead of
    # once per category, and workers stay warm across all four categories.
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=init_worker,
        initargs=(VST, amp_states, latency, buffer_size),
        max_tasks_per_child=tasks_per_child or None,
    ) as executor:
        for cat, tasks, skipped in per_category:
            print(f'\n--- {cat} ---')
            cat_stats = process_category(
                executor, cat, tasks, skipped, max_workers, input_gain_db,
                buffer_size, subtype, align, amps, retries=retries,
            )
            # Persist failures immediately, not only at end of run, so an
            # interrupted batch still leaves a clean failed-ID trail.
            _log_errors(cat_stats['errors'])
            for key in ('processed', 'failed'):
                total[key] += cat_stats[key]
            total['errors'].extend(cat_stats['errors'])

    dt = time.time() - t0
    renders = total['processed']
    rate = renders / dt if dt > 0 else 0.0

    print('\n=== SUMMARY ===')
    print(f'Processed renders: {total["processed"]}')
    print(f'Skipped clips:     {total["skipped"]}')
    print(f'Failed renders:    {total["failed"]}')
    print(f'Time: {dt:.1f}s ({dt/60:.1f} min, {dt/3600:.2f} hrs)')
    print(f'Rate: {rate:.3f} renders/s')
    print(f'Amp shard: {amp or "all"}')

    _log_errors(total['errors'])
    if total['errors']:
        print(f'\nErrors ({len(total["errors"])}):')
        for err in total['errors'][:10]:
            print(f'  {err}')
        if len(total['errors']) > 10:
            print(f'  ... and {len(total["errors"]) - 10} more (see {FAILED_LOG})')

    try:
        free_gb = shutil.disk_usage('C:\\').free / 1e9
        print(f'\nFree space on C: {free_gb:.2f} GB')
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

def run_sanity_check(input_gain_db, buffer_size, subtype, align=True):
    """Render one clip per category through all amps and report health/quality."""
    import numpy as np

    print('=== SANITY CHECK ===')
    os.makedirs(SANITY_OUT, exist_ok=True)
    for f in glob.glob(os.path.join(SANITY_OUT, '*.wav')):
        os.remove(f)

    clips = {}
    for cat in CATEGORIES:
        cat_clips = sorted(glob.glob(
            os.path.join(BASE, 'dataset_ready', 'di_clips', cat, '*.wav')))
        if cat_clips:
            clips[cat] = cat_clips[0]
    if not clips:
        print('No DI clips found.')
        return

    amp_states = load_amp_states()
    latency = load_latency(align)
    plugins = {}
    for amp in AMPS:
        p = pb.load_plugin(VST)
        p.raw_state = amp_states[amp]
        plugins[amp] = p

    if align:
        print('Latency alignment (samples): ' +
              ', '.join(f'{a}={latency[a]}' for a in AMPS))
    else:
        print('Latency alignment: OFF')

    def render_aligned(amp, stereo, sr, lag):
        if lag > 0:
            padded = np.pad(stereo, ((0, 0), (0, lag)))
            y = plugins[amp].process(padded, sr, buffer_size=buffer_size)
            n = stereo.shape[1]
            wet = np.zeros(n, dtype=np.float32)
            seg = y[0, lag:lag + n]
            wet[:len(seg)] = seg
            return wet
        return plugins[amp].process(stereo, sr, buffer_size=buffer_size)[0]

    gain = 10 ** (input_gain_db / 20.0)
    results = {}
    render_times = []

    for cname, cpath in clips.items():
        x, sr = sf.read(cpath, dtype='float32', always_2d=False)
        stereo = np.vstack([x * gain, x * gain]).astype(np.float32)
        for amp in AMPS:
            t = time.perf_counter()
            wet = render_aligned(amp, stereo, sr, latency[amp])
            render_times.append(time.perf_counter() - t)
            out_path = os.path.join(SANITY_OUT, f'{cname}_{amp}.wav')
            sf.write(out_path, wet, sr, subtype=subtype)
            results[(cname, amp)] = wet

    n = len(results)
    total_render = sum(render_times)
    mean_render = total_render / n
    print(f'Rendered {n} clips; mean render {mean_render:.3f}s for '
          f'{CLIP_SECONDS:.1f}s audio ({CLIP_SECONDS/mean_render:.2f}x realtime)')
    print(f'Single-worker full batch ({14016} renders): '
          f'{14016*mean_render/3600:.1f} hrs')

    print('\nAlignment check (residual click lag, expect ~0):')
    click = np.zeros(SR, dtype=np.float32)
    click_idx = SR // 10
    click[click_idx] = 0.25
    click_st = np.vstack([click, click]).astype(np.float32)
    for amp in AMPS:
        wet = render_aligned(amp, click_st, SR, latency[amp])
        print(f'  {amp}: {int(np.argmax(np.abs(wet))) - click_idx} samples')

    print('\nPairwise correlation (chugs):')
    if 'chugs' in clips:
        M = np.zeros((4, 4))
        for i, a in enumerate(AMPS):
            for j, b in enumerate(AMPS):
                M[i, j] = np.corrcoef(
                    results[('chugs', a)].flatten(),
                    results[('chugs', b)].flatten())[0, 1]
        for row in M:
            print('  ' + ' '.join(f'{v:.4f}' for v in row))

    print('\nHealth:')
    for (cname, amp), y in results.items():
        rms = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
        peak = 20 * np.log10(np.max(np.abs(y)) + 1e-12)
        nan = int(np.isnan(y).any())
        clip = int((np.abs(y) > 0.99).any())
        print(f'  {cname}_{amp}: rms={rms:.2f}dB peak={peak:.2f}dB '
              f'nan={nan} clip={clip}')
    try:
        free_gb = shutil.disk_usage('C:\\').free / 1e9
        print(f'\nFree space on C: {free_gb:.2f} GB')
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser(description='BIAS FX 2 batch re-amp (v2)')
    parser.add_argument('--full', action='store_true', help='run the full batch')
    parser.add_argument('--sanity', action='store_true', help='run sanity check')
    parser.add_argument('--workers', type=int, default=default_workers(),
                        help=f'parallel worker processes (default: {default_workers()}, physical cores)')
    parser.add_argument('--gain', type=float, default=-12.0, help='input gain in dB')
    parser.add_argument('--buffer-size', type=int, default=512,
                        help='plugin process block size (default: 512)')
    parser.add_argument('--subtype', default='PCM_16', choices=['FLOAT', 'PCM_16'],
                        help='output WAV subtype (default: PCM_16, half the disk I/O)')
    parser.add_argument('--out', default=FULL_OUT, help='output root directory')
    parser.add_argument('--overwrite', action='store_true', help='re-render existing files')
    parser.add_argument('--tasks-per-child', type=int, default=0,
                        help='recycle a worker after N clips (0 = never)')
    parser.add_argument('--limit', type=int, default=0,
                        help='only process the first N clips per category (benchmarks)')
    parser.add_argument('--no-align', action='store_true',
                        help='disable per-amp latency alignment')
    parser.add_argument('--amp', default=None, choices=AMPS,
                        help='render only this amp (one shard per amp)')
    parser.add_argument('--log', default=None,
                        help='append Python progress to this file and mute the '
                             'plugin console spam at the fd level')
    parser.add_argument('--retries', type=int, default=3,
                        help='extra attempts per amp render on plugin/integrity '
                             'failure (default 3, so up to 4 attempts)')
    parser.add_argument('--skip-sanity', action='store_true',
                        help='skip the standalone sanity/verification render and '
                             'go straight to the main batch (already the '
                             'default for --full; sanity only runs with --sanity)')
    args = parser.parse_args()

    # Must happen before any plugin is instantiated. The shard's legacy log
    # handle is inherited as fd 1/2, which is where BIAS FX 2's per-block
    # `m_pgeditor == nullptr` spam was landing.
    if args.log:
        mute_native_output()
        reopen_log(args.log)

    align = not args.no_align
    if args.sanity and not args.full:
        run_sanity_check(args.gain, args.buffer_size, args.subtype, align)
    else:
        if args.full:
            print('Verification/sanity render skipped '
                  '(--skip-sanity); proceeding directly to the main batch.')
        run_full_batch(args.workers, args.gain, args.buffer_size, args.subtype,
                       args.out, args.overwrite, args.tasks_per_child, args.limit,
                       align, args.amp, retries=args.retries)


if __name__ == '__main__':
    main()
