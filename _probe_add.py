import copy, hashlib, json, os, struct, uuid
import numpy as np, soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test2.vstpreset')
BASE_PRESET = os.path.join(BASE, '_probe_states', 'clean_blackface.vstpreset')
REF04 = os.path.join(BASE, 'dataset_ready', 'reference_presets', 'ref_04_Ambient_Articulation.json')
REF01 = os.path.join(BASE, 'dataset_ready', 'reference_presets', 'ref_01_45-100_High_Gain.json')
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

def render(p):
    x, sr = sf.read(CLIP, dtype='float32')
    g = 10 ** (-12.0 / 20.0)
    stereo = np.vstack([x * g, x * g]).astype(np.float32)
    lag = 30
    y = p.process(np.pad(stereo, ((0, 0), (0, lag))), sr, buffer_size=512)
    wet = np.zeros(stereo.shape[1], dtype=np.float32)
    seg = y[0, lag:lag + stereo.shape[1]]; wet[:len(seg)] = seg
    return wet

def summ(label, y):
    print(f"{label}: sha={hashlib.sha256(y.tobytes()).hexdigest()[:12]} rms={float(np.sqrt(np.mean(y.astype(np.float64)**2))):.5f} peak={np.max(np.abs(y)):.3f}")
    return y

def siglist(p):
    _s, _e, o = split_preset(bytes(p.preset_data))
    inner = get_inner(o)
    return [m['dspId'] + ':' + str(m['active']) for m in inner['sigPath']], inner

p = pb.load_plugin(VST)
base_bytes = open(BASE_PRESET, 'rb').read()
_s, _e, base_outer = split_preset(base_bytes)
ref04 = json.load(open(REF04)); ref01 = json.load(open(REF01))
catalog = json.load(open(os.path.join(BASE, 'dataset_ready', 'bias_schema_catalog.json')))
print("TS9 catalog:", json.dumps(catalog['devices']['FX2.TS9'])[:600])

def trial(label, module, pos):
    print(f"\n== {label} pos={pos} ==")
    p.load_preset(BASE_PRESET)
    y0 = render(p)
    lst, _ = siglist(p); print(" reset sigPath:", lst)
    outer = copy.deepcopy(base_outer); inner = get_inner(outer)
    inner['sigPath'].insert(pos, copy.deepcopy(module))
    set_inner(outer, inner)
    open(TMP, 'wb').write(build_preset(base_bytes, outer))
    p.load_preset(TMP)
    lst, inner2 = siglist(p)
    print(" after load sigPath:", lst)
    y = summ(label, render(p))
    print(f" maxdiff vs reset-baseline={np.max(np.abs(y-y0)):.5f}")

def clone(mod):
    m = copy.deepcopy(mod); m['id'] = str(uuid.uuid4()).upper(); m['active'] = True; return m

trial("Booster verbatim(ref04)", clone(ref04['sigPath'][0]), 1)
trial("DigitalReverb verbatim(ref01)", clone(ref01['sigPath'][3]), 3)
trial("AdvComp verbatim(ref04)", clone(ref04['sigPath'][1]), 1)
ts9 = {"dspId": "FX2.TS9", "id": str(uuid.uuid4()).upper(), "active": True, "ModulePresetName": "", "selected": False,
       "param": [{"id": 0, "value": 0.85}, {"id": 1, "value": 0.5}, {"id": 2, "value": 0.7}]}
trial("TS9 constructed end", ts9, 3)
trial("TS9 constructed pos1", ts9, 1)

print("\n== delete gate module ==")
p.load_preset(BASE_PRESET); y0 = render(p)
outer = copy.deepcopy(base_outer); inner = get_inner(outer)
del inner['sigPath'][0]
set_inner(outer, inner)
open(TMP, 'wb').write(build_preset(base_bytes, outer))
p.load_preset(TMP)
lst, _ = siglist(p); print(" after delete sigPath:", lst)
y = summ("delgate", render(p)); print(" maxdiff vs baseline( gate was OFF )=", np.max(np.abs(y - y0)))
