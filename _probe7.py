import copy, hashlib, json, os, struct, uuid
import numpy as np, soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test7.vstpreset')
BASE_PRESET = os.path.join(BASE, '_probe_states', 'clean_blackface.vstpreset')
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
def getp(params, pid):
    for q in params:
        if q.get('id') == pid: return q['value']
def render_arr(p, x, sr):
    g = 10 ** (-12.0 / 20.0)
    stereo = np.vstack([x * g, x * g]).astype(np.float32)
    return p.process(stereo, sr, buffer_size=512)[0].astype(np.float32)
def metrics(y, sr):
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    spec = np.abs(np.fft.rfft(y.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    tot = spec.sum() + 1e-12
    hf = float(spec[freqs > 5000].sum() / tot)
    cent = float((spec * freqs).sum() / tot)
    crest = float(np.max(np.abs(y)) / (rms + 1e-12))
    return rms, hf, cent, crest
def readback_inner(p):
    _s, _e, o = split_preset(bytes(p.preset_data))
    return get_inner(o)

p = pb.load_plugin(VST)
base_bytes = open(BASE_PRESET, 'rb').read()
_s, _e, base_outer = split_preset(base_bytes)
x_dry, sr = sf.read(CLIP, dtype='float32')
imp = np.zeros(int(sr * 2), dtype=np.float32); imp[10000:10010] = 0.5

def load_mut(mutate, template=BASE_PRESET):
    b = base_bytes if template == BASE_PRESET else open(template, 'rb').read()
    _s, _e, o = split_preset(b)
    outer = copy.deepcopy(o); inner = get_inner(outer); mutate(inner); set_inner(outer, inner)
    open(TMP, 'wb').write(build_preset(b, outer)); p.load_preset(TMP)
    return readback_inner(p)

def mod(dsp, params, active=True):
    return {"dspId": dsp, "id": str(uuid.uuid4()).upper(), "active": active, "ModulePresetName": "", "selected": False,
            "param": [{"id": i, "value": v} for i, v in enumerate(params)]}

print("-- V1 pedal-only variants (readback sigPath) --")
def v1(inner):
    ts9 = mod("FX2.TS9", [0.85, 0.5, 0.7])
    gate = inner['sigPath'][0]; amp = inner['sigPath'][1]; cab = inner['sigPath'][2]
    gate['active'] = False; amp['active'] = False; cab['active'] = False
    inner['sigPath'] = [gate, ts9, amp, cab]
rb = load_mut(v1); y = render_arr(p, x_dry, sr)
print("V1 [gateOFF,TS9,ampOFF,cabOFF]:", [m['dspId'] + ':' + str(m['active']) for m in rb['sigPath']], "rms/hf/cent/crest=", [round(v, 4) for v in metrics(y, sr)])

def v3(inner):
    inner['sigPath'] = [mod("FX2.TS9", [0.85, 0.5, 0.7])]
    inner.pop('embedded', None)
rb = load_mut(v3); y = render_arr(p, x_dry, sr)
print("V3 [TS9] embedded removed:", [m['dspId'] + ':' + str(m['active']) for m in rb['sigPath']], "rms/hf/cent/crest=", [round(v, 4) for v in metrics(y, sr)])

p.load_preset(BASE_PRESET); yamp = render_arr(p, x_dry, sr)
print("amp baseline rms/hf/cent/crest=", [round(v, 4) for v in metrics(yamp, sr)])
print("dry rms=", float(np.sqrt(np.mean(x_dry.astype(np.float64) ** 2))) * 10 ** (-12 / 20))

print("\n-- cab params readback-verified sweep (sigPath cab) --")
def cabmod(inner): return [m for m in inner['sigPath'] if m['dspId'] == 'BiasAmp2'][-1]
for pid in [2, 5, 7, 8, 9, 13, 14, 15]:
    for val in [0.2, 0.8]:
        rb = load_mut(lambda inner, pid=pid, val=val: setp(cabmod(inner)['param'], pid, val))
        stuck = getp(cabmod(rb)['param'], pid)
        y = render_arr(p, x_dry, sr)
        rms, hf, cent, crest = metrics(y, sr)
        print(f"cab p{pid}={val}: readback={stuck} rms={rms:.5f} hf={hf:.3f} cent={cent:.0f}")

print("\n-- slot12 candidates spectral --")
p.load_preset(BASE_PRESET); y0 = render_arr(p, x_dry, sr)
print("baseline rms/hf/cent/crest=", [round(v, 4) for v in metrics(y0, sr)])
inner0 = get_inner(copy.deepcopy(base_outer))
for bid, pid in [('bias.preamp', 9), ('bias.preamp', 20), ('bias.preamp', 22), ('bias.poweramp', 11), ('bias.poweramp', 12), ('bias.preamp', 2), ('bias.preamp', 18)]:
    cur = getp(emb(inner0, bid)['params'], pid); newv = 0.0 if cur == 1 else 1.0
    rb = load_mut(lambda inner, bid=bid, pid=pid, newv=newv: setp(emb(inner, bid)['params'], pid, newv))
    stuck = getp(emb(rb, bid)['params'], pid)
    y = render_arr(p, x_dry, sr)
    print(f"{bid} p{pid} {cur}->{newv}: readback={stuck} rms/hf/cent/crest=", [round(v, 4) for v in metrics(y, sr)])

print("\n-- TS9 param semantics (in amp chain, after gate) --")
for pid in [0, 1, 2]:
    for val in [0.1, 0.9]:
        def mut(inner, pid=pid, val=val):
            params = [0.5, 0.5, 0.5]; params[pid] = val
            inner['sigPath'].insert(1, mod("FX2.TS9", params))
        rb = load_mut(mut)
        ts9mods = [m for m in rb['sigPath'] if m['dspId'] == 'FX2.TS9']
        stuck = getp(ts9mods[0]['param'], pid) if ts9mods else None
        y = render_arr(p, x_dry, sr)
        print(f"TS9 p{pid}={val}: readback={stuck} rms/hf/cent/crest=", [round(v, 4) for v in metrics(y, sr)])

print("\n-- FX2.Delay p0 echo spacing (amp chain + delay after cab, impulse in) --")
for val in [0.2, 0.5, 0.8]:
    def mut(inner, val=val):
        inner['sigPath'].append(mod("FX2.Delay", [val, 0.45, 0.35, 0.5, 0.5]))
    rb = load_mut(mut)
    y = render_arr(p, imp, sr)
    env = np.abs(y)
    # peaks after main burst (skip first 3000 samples after onset region 10000)
    seg = env[13000:]
    peaks = []
    for i in range(2, len(seg) - 2):
        if seg[i] > 0.02 and seg[i] >= seg[i-1] and seg[i] >= seg[i+1] and (not peaks or i - peaks[-1][0] > 500):
            peaks.append((i, float(seg[i])))
        if len(peaks) >= 4: break
    print(f"Delay p0={val}: peaks(sample_offset_from_13000,amp)={[(a, round(b,3)) for a,b in peaks]} sig={[m['dspId'] for m in rb['sigPath']]}")
