import copy, hashlib, json, os, struct, uuid
import numpy as np, soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test5.vstpreset')
BASE_PRESET = os.path.join(BASE, '_probe_states', 'clean_blackface.vstpreset')
DEFAULT_PRESET = os.path.join(BASE, '_probe_states', 'default.vstpreset')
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
    # locate tail size fields in template: search after json end
    tail = tpl[e:]
    i1 = tail.find(b'Comp0')
    i2 = tail.find(b'Cont')
    f1 = e + i1 + 5 + 7  # int64 LE Comp size (19 dc 01...)
    f2 = e + i2 + 4      # int64 LE Cont size
    new_json = json.dumps(outer, indent=3, separators=(',', ' : ')).encode()
    delta = len(new_json) - (e - s)
    out = bytearray(tpl[:s] + new_json + tpl[e:])
    struct.pack_into('<Q', out, 40, struct.unpack_from('<Q', tpl, 40)[0] + delta)
    struct.pack_into('>I', out, 68, struct.unpack_from('>I', tpl, 68)[0] + delta)
    struct.pack_into('>Q', out, 216, struct.unpack_from('>Q', tpl, 216)[0] + delta)
    nf1 = f1 + delta; nf2 = f2 + delta
    struct.pack_into('<Q', out, nf1, struct.unpack_from('<Q', tpl, f1)[0] + delta)
    struct.pack_into('<Q', out, nf2, struct.unpack_from('<Q', tpl, f2)[0] + delta)
    return bytes(out)

def get_inner(o): return json.loads(o['appModel']['project']['liveSigPath']['presetData'])
def set_inner(o, inner): o['appModel']['project']['liveSigPath']['presetData'] = json.dumps(inner, indent=3, separators=(',', ' : '))
def pg(o): return json.dumps(o, indent=3, separators=(',', ' : '))
def render(p):
    x, sr = sf.read(CLIP, dtype='float32'); g = 10 ** (-12.0 / 20.0)
    stereo = np.vstack([x * g, x * g]).astype(np.float32); lag = 30
    y = p.process(np.pad(stereo, ((0, 0), (0, lag))), sr, buffer_size=512)
    wet = np.zeros(stereo.shape[1], dtype=np.float32); seg = y[0, lag:lag + stereo.shape[1]]; wet[:len(seg)] = seg
    return wet
def siglist(p):
    _s, _e, o = split_preset(bytes(p.preset_data)); inner = get_inner(o)
    return [m['dspId'] + ':' + str(m['active']) for m in inner['sigPath']]

p = pb.load_plugin(VST)
base_bytes = open(BASE_PRESET, 'rb').read()
_s, _e, base_outer = split_preset(base_bytes)
p.load_preset(BASE_PRESET); y0 = render(p)
print("baseline", hashlib.sha256(y0.tobytes()).hexdigest()[:12], siglist(p))

def booster():
    return {"dspId": "FX2.Booster", "id": str(uuid.uuid4()).upper(), "active": True, "ModulePresetName": "", "selected": False,
            "param": [{"id": 0, "value": 0.95}, {"id": 1, "value": 0.5}, {"id": 2, "value": 1.0}, {"id": 3, "value": 0.5}]}
def ts9():
    return {"dspId": "FX2.TS9", "id": str(uuid.uuid4()).upper(), "active": True, "ModulePresetName": "", "selected": False,
            "param": [{"id": 0, "value": 0.85}, {"id": 1, "value": 0.5}, {"id": 2, "value": 0.7}]}

def trial(label, mutate):
    print(f"\n== {label} ==")
    p.load_preset(BASE_PRESET)
    outer = copy.deepcopy(base_outer); inner = get_inner(outer); mutate(inner); set_inner(outer, inner)
    data = build_preset(base_bytes, outer)
    print(" file delta vs base:", len(data) - len(base_bytes))
    open(TMP, 'wb').write(data); p.load_preset(TMP)
    print(" sig:", siglist(p)); y = render(p)
    print(f" sha={hashlib.sha256(y.tobytes()).hexdigest()[:12]} diff_vs_base={np.max(np.abs(y-y0)):.5f} rms={float(np.sqrt(np.mean(y.astype(np.float64)**2))):.5f}")

trial("noop rebuild tailfixed", lambda inner: None)
trial("add Booster pos1 tailfixed", lambda inner: inner['sigPath'].insert(1, booster()))
trial("add TS9 pos1 tailfixed", lambda inner: inner['sigPath'].insert(1, ts9()))
trial("add Booster end tailfixed", lambda inner: inner['sigPath'].append(booster()))
defts9 = ts9()
def add2(inner):
    inner['sigPath'].insert(1, booster()); inner['sigPath'].append(ts9())
trial("add Booster+TS9 tailfixed", add2)

for refname in ['ref_04_Ambient_Articulation']:
    print(f"\n== WRAP {refname} tailfixed ==")
    ref = json.load(open(os.path.join(BASE, 'dataset_ready', 'reference_presets', refname + '.json')))
    tpl = open(DEFAULT_PRESET, 'rb').read()
    _s, _e, outer = split_preset(tpl); outer = copy.deepcopy(outer)
    lsp = outer['appModel']['project']['liveSigPath']
    lsp['presetData'] = pg(ref); lsp['currentPresetName'] = ref.get('name', refname)
    data = build_preset(tpl, outer)
    print(" file delta:", len(data) - len(tpl))
    open(TMP, 'wb').write(data)
    p.load_preset(BASE_PRESET); p.load_preset(TMP)
    print(" sig:", siglist(p)); y = render(p)
    print(f" sha={hashlib.sha256(y.tobytes()).hexdigest()[:12]} rms={float(np.sqrt(np.mean(y.astype(np.float64)**2))):.5f}")
