#!/usr/bin/env python3
"""Measure per-amp alignment delay and write dataset_ready/reamp_presets/latency.json.

Why an impulse and not cross-correlation:
  BIAS FX 2 chains are nonlinear and the cab sim has a frequency-dependent phase
  response, so cross-correlating a guitar/sweep against the wet output gives
  unstable lags (different value per segment). The direct-path delay is best read
  from the impulse response peak, which is what hosts use for plugin delay
  compensation. The plugin itself reports 0 samples of latency, so everything
  here is the amp/cab/filter response, not host I/O latency.
"""
import json
import os

import numpy as np
import soundfile as sf

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
STATES = os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'states')
OUT_JSON = os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'latency.json')
AMPS = ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']
SR = 44100
BUFFER = 512
CLICK_IDX = SR // 10


def render(p, x):
    stereo = np.vstack([x, x]).astype(np.float32)
    return p.process(stereo, SR, buffer_size=BUFFER)[0]


def main():
    import pedalboard as pb

    states = {a: open(os.path.join(STATES, a + '.vststate'), 'rb').read() for a in AMPS}

    results = {}
    for amp in AMPS:
        p = pb.load_plugin(VST)
        p.raw_state = states[amp]

        peaks = []
        for level in (0.1, 0.25, 0.5):
            click = np.zeros(SR, dtype=np.float32)
            click[CLICK_IDX] = level
            y = np.abs(render(p, click))
            peaks.append(int(np.argmax(y)) - CLICK_IDX)

        lag = int(round(float(np.median(peaks))))
        results[amp] = lag
        print(f'{amp}: click-peak lag at 0.1/0.25/0.5 = {peaks}  -> {lag} samples '
              f'({lag/SR*1000:.2f} ms)')

    payload = {
        'sample_rate': SR,
        'buffer_size': BUFFER,
        'method': 'impulse response peak (median of -20/-12/-6 dBFS clicks)',
        'lags': results,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print('\nWrote', OUT_JSON)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
