import base64, gzip, re, zlib, hashlib, os, sys
import pedalboard as pb

VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
BASE = r'C:\Users\andre\ai slop'
STATES = os.path.join(BASE, 'dataset_ready', 'reamp_presets', 'states')

p = pb.load_plugin(VST)
print("PLUGIN type", type(p))
print("dir relevant:", [d for d in dir(p) if not d.startswith('_')])
for attr in ("parameters", "parameter_names"):
    try:
        v = getattr(p, attr)
        print(attr, type(v), v if not callable(v) else "callable")
        if callable(v):
            print(" call ->", v())
    except Exception as e:
        print(attr, "ERR", repr(e))
try:
    print("get_parameters:", p.get_parameters())
except Exception as e:
    print("get_parameters ERR", repr(e))

def analyze(label, raw):
    print(f"\n=== {label} len={len(raw)} sha={hashlib.sha256(raw).hexdigest()[:12]} ===")
    print("head:", raw[:300])
    print("tail:", raw[-300:])
    cands = re.findall(rb'[A-Za-z0-9+/=_-]{40,}', raw)
    print("b64-ish candidates:", len(cands), [len(c) for c in cands[:20]])
    for i, c in enumerate(cands):
        if len(c) < 100:
            continue
        cc = c.strip()
        # pad
        try:
            b = base64.b64decode(cc + b'=' * (-len(cc) % 4), validate=False)
        except Exception as e:
            continue
        for name, fn in [
            ("zlib", lambda b: zlib.decompress(b)),
            ("rawdeflate", lambda b: zlib.decompress(b, wbits=-15)),
            ("gzip", gzip.decompress),
        ]:
            try:
                d = fn(b)
            except Exception:
                continue
            print(f" cand[{i}] len={len(c)} decoded={len(b)} via {name} -> {len(d)} bytes head={d[:500]!r}")
            # keyword scan
            low = d.lower()
            for kw in [b'gain', b'bass', b'treble', b'blackface', b'param', b'amp', b'cab', b'gate', b'reverb', b'jTM'.lower(), b'bias', b'dsp', b'"id"', b'value']:
                idx = low.find(kw)
                if idx >= 0:
                    print(f"   kw {kw!r} @{idx}: {d[max(0,idx-80):idx+200]!r}")
            break

raw0 = bytes(p.raw_state)
analyze("default plugin raw_state", raw0)
for amp in ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']:
    raw = open(os.path.join(STATES, amp + '.vststate'), 'rb').read()
    analyze(amp + " file", raw)
