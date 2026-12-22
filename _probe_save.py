import os
import pedalboard as pb
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
BASE = r'C:\Users\andre\ai slop'
outdir = os.path.join(BASE, '_probe_states')
os.makedirs(outdir, exist_ok=True)
p = pb.load_plugin(VST)
open(os.path.join(outdir, 'default.vstpreset'), 'wb').write(bytes(p.preset_data))
for amp in ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']:
    raw = open(os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'states', amp + '.vststate'), 'rb').read()
    p.raw_state = raw
    open(os.path.join(outdir, amp + '.vstpreset'), 'wb').write(bytes(p.preset_data))
    print(amp, 'saved')
