#!/usr/bin/env python3
"""
Benchmark script: renders ~100 DI clips through all 4 amps using optimized parallel workers,
reports throughput, then deletes the output files.
"""

import argparse
import os
import glob
import time
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf
import pedalboard as pb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
STATES_DIR = os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'states')
BENCH_OUT = os.path.join(BASE, 'dataset_ready', 'benchmark_tmp')

AMPS = ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']
CATEGORIES = ['chugs', 'chords', 'lead', 'synth_sweeps']

# Load amp states once
AMP_STATES = {}
for amp in AMPS:
    with open(os.path.join(STATES_DIR, f'{amp}.vststate'), 'rb') as f:
        AMP_STATES[amp] = f.read()


def init_worker(vst_path: str, amp_states: dict):
    global _plugins
    _plugins = {}
    for amp, state in amp_states.items():
        p = pb.load_plugin(vst_path)
        p.raw_state = state
        _plugins[amp] = p


def render_clip(clip_path: str, amp: str, sr: int, input_gain_db: float) -> np.ndarray:
    p = _plugins[amp]
    p.reset()
    x, _ = sf.read(clip_path, dtype='float32', always_2d=False)
    gain = 10 ** (input_gain_db / 20.0)
    stereo = np.vstack([x * gain, x * gain]).astype(np.float32)
    y = p.process(stereo, sr, buffer_size=512)
    return y[0]


def main():
    parser = argparse.ArgumentParser(description='Benchmark re-amp speed (~100 clips × 4 amps)')
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    parser.add_argument('--gain', type=float, default=-12.0)
    parser.add_argument('--clips-per-cat', type=int, default=25,
                        help='Clips per category (total = clips_per_cat × 4 categories)')
    args = parser.parse_args()

    total_clips = args.clips_per_cat * len(CATEGORIES)
    total_renders = total_clips * len(AMPS)
    
    print(f'=== BENCHMARK: {total_clips} clips × {len(AMPS)} amps = {total_renders} renders ===')
    print(f'Workers: {args.workers}, Gain: {args.gain}dB')

    # Collect clips
    all_clips = []
    for cat in CATEGORIES:
        clip_dir = os.path.join(BASE, 'dataset_ready', 'di_clips', cat)
        clips = sorted(glob.glob(os.path.join(clip_dir, '*.wav')))
        selected = clips[:args.clips_per_cat]
        all_clips.extend([(cat, c) for c in selected])
        print(f'  {cat}: {len(selected)} clips')

    # Clean output dir
    if os.path.exists(BENCH_OUT):
        shutil.rmtree(BENCH_OUT)
    os.makedirs(BENCH_OUT, exist_ok=True)

    # Submit all work
    t0 = time.time()
    submitted = 0
    
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(VST, AMP_STATES)
    ) as executor:
        futures = {}
        
        for cat, clip_path in all_clips:
            clip_name = Path(clip_path).stem
            for amp in AMPS:
                out_dir = os.path.join(BENCH_OUT, cat, amp)
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f'{clip_name}.wav')
                
                future = executor.submit(render_clip, clip_path, amp, 44100, args.gain)
                futures[future] = out_path
                submitted += 1
        
        print(f'Submitted {submitted} tasks...')
        
        # Wait for completion
        completed = 0
        for future in as_completed(futures):
            out_path = futures[future]
            try:
                wet = future.result()
                sf.write(out_path, wet, 44100, subtype='FLOAT')
            except Exception as e:
                print(f'  ERROR: {e}')
            completed += 1
            if completed % 50 == 0:
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (total_renders - completed) / rate if rate > 0 else 0
                print(f'  {completed}/{total_renders} done | {rate:.2f} clips/s | ETA: {eta:.1f}s')

    dt = time.time() - t0
    rate = total_renders / dt
    
    print(f'\n=== RESULTS ===')
    print(f'Total renders: {total_renders}')
    print(f'Time: {dt:.2f}s ({dt/60:.2f} min)')
    print(f'Rate: {rate:.2f} renders/s')
    print(f'Projected full batch (14,016): {14016/rate/60:.1f} min = {14016/rate/3600:.2f} hrs')

    # Cleanup
    print('\nCleaning up benchmark output...')
    shutil.rmtree(BENCH_OUT)
    print('Done.')


if __name__ == '__main__':
    main()