import os, hashlib
import pedalboard as pb
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
BASE = r'C:\Users\andre\ai slop'
p = pb.load_plugin(VST)
print("load_preset help:", p.load_preset.__doc__)
try:
    print("preset_data type:", type(p.preset_data))
    pd = bytes(p.preset_data)
    print("preset_data len", len(pd), "sha", hashlib.sha256(pd).hexdigest()[:12], "head", pd[:200])
except Exception as e:
    print("preset_data ERR", repr(e))
for amp in ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']:
    raw = open(os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'states', amp + '.vststate'), 'rb').read()
    p.raw_state = raw
    try:
        pd = bytes(p.preset_data)
        print(amp, "preset_data len", len(pd), "sha", hashlib.sha256(pd).hexdigest()[:12], "head", pd[:120])
    except Exception as e:
        print(amp, "preset_data ERR", repr(e))
    print(amp, "reported_latency", p.reported_latency_samples)
