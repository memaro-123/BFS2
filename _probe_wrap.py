import copy, hashlib, json, os, struct, uuid
import numpy as np, soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test4.vstpreset')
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
    new_json = json.dumps(outer, indent=3, separators=(',', ' : ')).encode()
    delta = len(new_json) - (e - s)
    out = bytearray(tpl[:s] + new_json + tpl[e:])
    struct.pack_into('<Q', out, 40, struct.unpack_from('<Q', tpl, 40)[0] + delta)
    struct.pack_into('>I', out, 68, struct.unpack_from('>I', tpl, 68)[0] + delta)
    struct.pack_into('>Q', out, 216, struct.unpack_from('>Q', tpl, 216)[0] + delta)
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
    return [m['dspId'] + ':' + str(m['active']) for m in inner['sigPath']], inner

p = pb.load_plugin(VST)
base_bytes = open(BASE_PRESET, 'rb').read()
_s, _e, base_outer = split_preset(base_bytes)
p.load_preset(BASE_PRESET); y0 = render(p)
print("baseline", hashlib.sha256(y0.tobytes()).hexdigest()[:12], siglist(p)[0])

booster_tpl = {"dspId": "FX2.Booster", "id": str(uuid.uuid4()).upper(), "active": True, "ModulePresetName": "", "selected": False,
               "param": [{"id": 0, "value": 0.5}, {"id": 1, "value": 0.54}, {"id": 2, "value": 0.99}, {"id": 3, "value": 0.6}]}

def trial(label, mutate):
    print(f"\n== {label} ==")
    p.load_preset(BASE_PRESET)
    outer = copy.deepcopy(base_outer); inner = get_inner(outer); mutate(inner); set_inner(outer, inner)
    open(TMP, 'wb').write(build_preset(base_bytes, outer)); p.load_preset(TMP)
    lst, _ = siglist(p); y = render(p)
    print(f" sig={lst} sha={hashlib.sha256(y.tobytes()).hexdigest()[:12]} diff={np.max(np.abs(y-y0)):.5f}")

trial("E1 prepend Booster pos0 (count4)", lambda inner: inner['sigPath'].insert(0, copy.deepcopy(booster_tpl)))
trial("E2 replace cab pos2 with Booster", lambda inner: inner['sigPath'].__setitem__(2, copy.deepcopy(booster_tpl)))
def e3(inner): inner['sigPath'].insert(0, copy.deepcopy(booster_tpl)); del inner['sigPath'][1]
trial("E3 Booster pos0 + delete gate (count3)", e3)

for refname in ['ref_04_Ambient_Articulation', 'ref_01_45-100_High_Gain']:
    print(f"\n== WRAP {refname} into default outer ==")
    ref = json.load(open(os.path.join(BASE, 'dataset_ready', 'reference_presets', refname + '.json')))
    tpl = open(DEFAULT_PRESET, 'rb').read()
    _s, _e, outer = split_preset(tpl)
    outer = copy.deepcopy(outer)
    lsp = outer['appModel']['project']['liveSigPath']
    lsp['presetData'] = pg(ref)
    lsp['currentPresetName'] = ref.get('name', refname)
    open(TMP, 'wb').write(build_preset(tpl, outer))
    p.load_preset(BASE_PRESET)  # reset to known state first
    print(" reset sig:", siglist(p)[0])
    p.load_preset(TMP)
    lst, inner2 = siglist(p)
    print(" after wrap load sig:", lst)
    y = render(p)
    print(f" sha={hashlib.sha256(y.tobytes()).hexdigest()[:12]} rms={float(np.sqrt(np.mean(y.astype(np.float64)**2))):.5f}")
    outpath = os.path.join(BASE, '_probe_states', refname + '_readback.vstpreset')
    open(outpath, 'wb').write(bytes(p.preset_data))
    print(" saved readback:", outpath)
