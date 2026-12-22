import copy, hashlib, json, os, struct, uuid
import numpy as np, soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test3.vstpreset')
BASE_PRESET = os.path.join(BASE, '_probe_states', 'clean_blackface.vstpreset')
REF04 = os.path.join(BASE, 'dataset_ready', 'reference_presets', 'ref_04_Ambient_Articulation.json')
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
ref04 = json.load(open(REF04))
booster = ref04['sigPath'][0]
booster_scene = {"uniqueid": booster['id'], "active": True, "Parameters": copy.deepcopy(booster['param'])}
booster_scene['Parameters'] = [{"index": q['id'], "value": q['value']} for q in booster['param']]
for _slot in ref04.get('scenes', {}).get('slot', []):
    for _g in _slot.get('iTonesPreset', {}).get('Fxs', []):
        for _m in _g.get('Fxs', []):
            if _m.get('uniqueid') == booster['id']:
                booster_scene = _m
print("ref04 booster scene entry:", json.dumps(booster_scene)[:300])

p.load_preset(BASE_PRESET); y0 = render(p)
print("baseline sha", hashlib.sha256(y0.tobytes()).hexdigest()[:12])

print("\n-- parameter objects --")
for k in ['0', '1', '39', 'bypass']:
    prm = p.parameters[k]
    print(k, repr(prm))
print("\n-- try setting numeric params via setitem --")
for k in ['0', '1', '2', '3']:
    p.load_preset(BASE_PRESET)
    before = hashlib.sha256(bytes(p.preset_data)).hexdigest()[:12]
    try:
        p[k] = 1.0
        after = hashlib.sha256(bytes(p.preset_data)).hexdigest()[:12]
        print(k, "setitem ok preset_data", before, "->", after, "sig:", siglist(p))
    except Exception as ex:
        print(k, "setitem ERR", repr(ex))

def trial(label, mutate):
    print(f"\n== {label} ==")
    p.load_preset(BASE_PRESET)
    outer = copy.deepcopy(base_outer); inner = get_inner(outer)
    mutate(inner)
    set_inner(outer, inner)
    open(TMP, 'wb').write(build_preset(base_bytes, outer))
    p.load_preset(TMP)
    print(" sigPath:", siglist(p))
    y = render(p)
    print(f" sha={hashlib.sha256(y.tobytes()).hexdigest()[:12]} maxdiff_vs_base={np.max(np.abs(y-y0)):.5f} rms={float(np.sqrt(np.mean(y.astype(np.float64)**2))):.5f}")

def clone_booster():
    m = copy.deepcopy(booster); m['id'] = str(uuid.uuid4()).upper(); m['active'] = True; m['param'] = [{"id": 0, "value": 0.95}, {"id": 1, "value": 0.5}, {"id": 2, "value": 1.0}, {"id": 3, "value": 0.5}]
    return m

def scene_booster(bid):
    e = copy.deepcopy(booster_scene); e['uniqueid'] = bid; e['active'] = True
    e['Parameters'] = [{"index": 0, "value": 0.95}, {"index": 1, "value": 0.5}, {"index": 2, "value": 1.0}, {"index": 3, "value": 0.5}]
    return e

trial("C1 replace gate with Booster(pos0,newid)", lambda inner: inner['sigPath'].__setitem__(0, clone_booster()))
def c2(inner):
    inner['sigPath'][0]['dspId'] = 'FX2.Booster'
trial("C2 gate dspId->Booster only", c2)
def b1(inner):
    m = clone_booster(); inner['sigPath'].insert(1, m)
    for slot in inner['scenes']['slot']:
        slot['iTonesPreset']['Fxs'][0]['Fxs'].insert(1, scene_booster(m['id']))
trial("B1 Booster pos1 + scenes(ref04 entry)", b1)
def a1(inner):
    m = clone_booster(); inner['sigPath'].append(m)
    for slot in inner['scenes']['slot']:
        slot['iTonesPreset']['Fxs'][0]['Fxs'].append(scene_booster(m['id']))
trial("A1 Booster end + scenes", a1)
def d1(inner):
    m = clone_booster(); inner['sigPath'].insert(1, m); del inner['sigPath'][0]
trial("D1 add Booster pos1 + delete gate", d1)
def d2(inner):
    m = clone_booster(); inner['sigPath'].insert(1, m); del inner['sigPath'][0]
    for slot in inner['scenes']['slot']:
        fxs = slot['iTonesPreset']['Fxs'][0]['Fxs']
        slot['iTonesPreset']['Fxs'][0]['Fxs'] = [x for x in fxs if x['uniqueid'] != '0C136551-821C-4923-B0F7-39BBDA7EA0F1']
        slot['iTonesPreset']['Fxs'][0]['Fxs'].insert(0, scene_booster(m['id']))
trial("D2 add Booster + delete gate everywhere", d2)
