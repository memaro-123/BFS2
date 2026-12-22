import copy, hashlib, json, os, struct, uuid
import numpy as np, soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test6.vstpreset')
CLIP = os.path.join(BASE, 'dataset_ready', 'di_clips', 'chugs', '00_BN1-129-Eb_comp_mix_56185c94_w000.wav')

def split_preset(b):
    s = b.find(b'{', 200); depth = 0; instr = False; esc = False
    for i in range(s, len(b)):
        c = chr(b[i])
        if instr:
            if esc: esc = False
            elif c == '\\': esc = True
            elif c == '"': instr = False
        else:
            if c == '"': instr = True
            elif c == '{': depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0: return s, i + 1, json.loads(b[s:i+1].decode())
    raise ValueError('no json')

def build_preset(tpl, outer):
    s, e, _ = split_preset(tpl)
    tail = tpl[e:]
    f1 = e + tail.find(b'Comp0') + 12
    f2 = e + tail.find(b'Cont') + 4
    new_json = json.dumps(outer, indent=3, separators=(',', ' : ')).encode()
    delta = len(new_json) - (e - s)
    out = bytearray(tpl[:s] + new_json + tpl[e:])
    struct.pack_into('<Q', out, 40, struct.unpack_from('<Q', tpl, 40)[0] + delta)
    struct.pack_into('>I', out, 68, struct.unpack_from('>I', tpl, 68)[0] + delta)
    struct.pack_into('>Q', out, 216, struct.unpack_from('>Q', tpl, 216)[0] + delta)
    struct.pack_into('<Q', out, f1 + delta, struct.unpack_from('<Q', tpl, f1)[0] + delta)
    struct.pack_into('<Q', out, f2 + delta, struct.unpack_from('<Q', tpl, f2)[0] + delta)
    return bytes(out)

def get_inner(o): return json.loads(o['appModel']['project']['liveSigPath']['presetData'])
def set_inner(o, inner): o['appModel']['project']['liveSigPath']['presetData'] = json.dumps(inner, indent=3, separators=(',', ' : '))
def emb(inner, bid): return [b for b in inner['embedded'][0]['ampData']['sigPath']['blocks']['items'] if b['id'] == bid][0]
def setp(params, pid, val):
    for q in params:
        if q.get('id') == pid: q['value'] = val; return

def render_arr(p, x, sr):
    g = 10 ** (-12.0 / 20.0)
    stereo = np.vstack([x * g, x * g]).astype(np.float32)
    y = p.process(stereo, sr, buffer_size=512)
    return y[0].astype(np.float32)

x_dry, sr_dry = sf.read(CLIP, dtype='float32')
imp = np.zeros(int(sr_dry * 2), dtype=np.float32); imp[10000:10010] = 0.5

p = pb.load_plugin(VST)
templates = {}
for amp in ['clean_blackface', 'crunch_lead800', 'highgain_treadplate', 'metal_satan']:
    b = open(os.path.join(BASE, '_probe_states', amp + '.vstpreset'), 'rb').read()
    _s, _e, o = split_preset(b)
    templates[amp] = (b, o)

print("-- amp latency via impulse (raw, no pad) --")
for amp, (b, o) in templates.items():
    p.load_preset(os.path.join(BASE, '_probe_states', amp + '.vstpreset'))
    y = render_arr(p, imp, sr_dry)
    idx = np.where(np.abs(y) > 1e-4)[0]
    print(amp, "first>1e-4 at", int(idx[0]) if len(idx) else None, "lag=", int(idx[0] - 10000) if len(idx) else None, "peak", float(np.max(np.abs(y))))

def load_mutated(amp, mutate):
    b, o = templates[amp]
    outer = copy.deepcopy(o); inner = get_inner(outer); mutate(inner); set_inner(outer, inner)
    open(TMP, 'wb').write(build_preset(b, outer)); p.load_preset(TMP)

print("\n-- baseline clean chug --")
p.load_preset(os.path.join(BASE, '_probe_states', 'clean_blackface.vstpreset'))
y0 = render_arr(p, x_dry, sr_dry)
print("rms", float(np.sqrt(np.mean(y0.astype(np.float64) ** 2))))

def trial(label, mutate):
    load_mutated('clean_blackface', mutate)
    y = render_arr(p, x_dry, sr_dry)
    d = float(np.max(np.abs(y - y0)))
    r = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    print(f"{label}: maxdiff={d:.5f} rms={r:.5f}")

print("\n-- slot11 candidates embedded poweramp 0.1 vs 0.9 --")
for pid in [5, 6, 7, 10, 14, 3, 4, 8, 9]:
    base_val = [q['value'] for q in emb(get_inner(copy.deepcopy(templates['clean_blackface'][1])), 'bias.poweramp')['params'] if q['id'] == pid][0]
    trial(f"poweramp{pid}={0.1} (base {base_val:.3f})", lambda inner, pid=pid: setp(emb(inner, 'bias.poweramp')['params'], pid, 0.1))
    trial(f"poweramp{pid}={0.9}", lambda inner, pid=pid: setp(emb(inner, 'bias.poweramp')['params'], pid, 0.9))

print("\n-- slot12 binary candidates flip --")
for bid, pid in [('bias.preamp', 2), ('bias.preamp', 4), ('bias.preamp', 9), ('bias.preamp', 20), ('bias.preamp', 22), ('bias.poweramp', 12), ('bias.transformer', 0), ('bias.poweramp', 1), ('bias.poweramp', 11)]:
    inner0 = get_inner(copy.deepcopy(templates['clean_blackface'][1]))
    cur = [q['value'] for q in emb(inner0, bid)['params'] if q['id'] == pid][0]
    newv = 0.0 if cur == 1 else 1.0
    trial(f"{bid} p{pid}: {cur}->{newv}", lambda inner, bid=bid, pid=pid, newv=newv: setp(emb(inner, bid)['params'], pid, newv))

print("\n-- cab slot13 candidates sigPath cab module --")
def cabmod(inner):
    mods = [m for m in inner['sigPath'] if m['dspId'] == 'BiasAmp2']
    return mods[-1]
for pid in [2, 7, 8, 9, 0, 5]:
    trial(f"cab p{pid}=0.2", lambda inner, pid=pid: setp(cabmod(inner)['param'], pid, 0.2))
    trial(f"cab p{pid}=0.8", lambda inner, pid=pid: setp(cabmod(inner)['param'], pid, 0.8))

print("\n-- pedal-only sigPath=[device] --")
def device_only(dsp, params):
    def mut(inner):
        inner['sigPath'] = [{"dspId": dsp, "id": str(uuid.uuid4()).upper(), "active": True, "ModulePresetName": "", "selected": False,
                             "param": [{"id": i, "value": v} for i, v in enumerate(params)]}]
    return mut
for name, dsp, params in [
    ("TS9", "FX2.TS9", [0.85, 0.5, 0.7]),
    ("Muff", "FX2.HarmonixBigMuff", [0.85, 0.5, 0.7]),
    ("LA2A", "FX2.LA2A", [0.5, 0.5, 0.5, 0.5]),
    ("ChorusStereo", "FX2.ChorusStereo", [0.5, 0.5, 0.5, 0.5, 0.5]),
    ("Delay", "FX2.Delay", [0.3, 0.4, 0.3, 0.5, 0.5]),
    ("Echoplex", "FX2.Echoplex", [0.3, 0.4, 0.3, 0.5, 0.5, 0.5, 0.5, 0.5]),
    ("DigitalReverb", "FX2.DigitalReverb", [0.5, 0.5, 0.3, 0.5]),
    ("AmbientReverb", "FX2.AmbientReverb", [0.5, 0.5, 0.3, 0.5]),
    ("EQ6", "FX2.EQ6", [0.5] * 7),
    ("NoiseGate", "FX2.NoiseGate", [0.5, 0.7, 0.7, 1]),
]:
    load_mutated('clean_blackface', device_only(dsp, params))
    y = render_arr(p, x_dry, sr_dry)
    yi = render_arr(p, imp, sr_dry)
    idx = np.where(np.abs(yi) > 1e-4)[0]
    lag = int(idx[0] - 10000) if len(idx) else None
    print(f"{name} ({dsp} {len(params)}p): chug rms={float(np.sqrt(np.mean(y.astype(np.float64)**2))):.5f} peak={float(np.max(np.abs(y))):.3f} impulse_lag={lag}")
