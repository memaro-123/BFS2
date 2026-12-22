import copy, hashlib, json, os, struct, uuid
import numpy as np
import soundfile as sf
import pedalboard as pb

BASE = r'C:\Users\andre\ai slop'
VST = r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
TMP = os.path.join(BASE, '_probe_states', 'test.vstpreset')
BASE_PRESET = os.path.join(BASE, '_probe_states', 'clean_blackface.vstpreset')
CLIP = os.path.join(BASE, 'dataset_ready', 'di_clips', 'chugs', '00_BN1-129-Eb_comp_mix_56185c94_w000.wav')

def split_preset(b):
    s = b.find(b'{', 200)
    depth = 0; instr = False; esc = False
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
                if depth == 0:
                    return s, i + 1, json.loads(b[s:i+1].decode())
    raise ValueError('no json end')

def build_preset(template_bytes, outer):
    s, e, _old = split_preset(template_bytes)
    new_json = json.dumps(outer, indent=3, separators=(',', ' : ')).encode()
    delta = len(new_json) - (e - s)
    out = bytearray(template_bytes[:s] + new_json + template_bytes[e:])
    struct.pack_into('<Q', out, 40, struct.unpack_from('<Q', template_bytes, 40)[0] + delta)
    struct.pack_into('>I', out, 68, struct.unpack_from('>I', template_bytes, 68)[0] + delta)
    struct.pack_into('>Q', out, 216, struct.unpack_from('>Q', template_bytes, 216)[0] + delta)
    return bytes(out)

def get_inner(outer):
    return json.loads(outer['appModel']['project']['liveSigPath']['presetData'])

def set_inner(outer, inner):
    outer['appModel']['project']['liveSigPath']['presetData'] = json.dumps(inner, indent=3, separators=(',', ' : '))

def amp_module(inner):
    return [m for m in inner['sigPath'] if m['dspId'] == 'BiasAmp2'][0]

def emb_block(inner, bid):
    return [b for b in inner['embedded'][0]['ampData']['sigPath']['blocks']['items'] if b['id'] == bid][0]

def set_param(params, pid, val):
    for q in params:
        if q.get('id', q.get('index')) == pid:
            q['value'] = val; return
    raise KeyError(pid)

def render(p):
    x, sr = sf.read(CLIP, dtype='float32')
    g = 10 ** (-12.0 / 20.0)
    stereo = np.vstack([x * g, x * g]).astype(np.float32)
    lag = 30
    padded = np.pad(stereo, ((0, 0), (0, lag)))
    y = p.process(padded, sr, buffer_size=512)
    wet = np.zeros(stereo.shape[1], dtype=np.float32)
    wet[:len(y[0, lag:lag + stereo.shape[1]])] = y[0, lag:lag + stereo.shape[1]]
    return wet

def summ(label, y):
    sha = hashlib.sha256(y.tobytes()).hexdigest()[:12]
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
    print(f"{label}: sha={sha} rms={rms:.5f} peak={np.max(np.abs(y)):.3f}")
    return y

def readback(p):
    b = bytes(p.preset_data)
    _s, _e, outer = split_preset(b)
    inner = get_inner(outer)
    amp = amp_module(inner)
    gate = inner['sigPath'][0]
    pre = emb_block(inner, 'bias.preamp')
    gs = outer['appModel']['project']['liveSigPath']['globalSettings']
    sel = gs['output_setting'][gs['Selected']]
    scene0 = inner['scenes']['slot'][0]['iTonesPreset']['Fxs'][0]['Fxs']
    print(f"  readback: sigPath={[m['dspId']+':'+str(m['active']) for m in inner['sigPath']]}")
    print(f"  amp sig param0={amp['param'][0]['value']} preamp13={ [q['value'] for q in pre['params'] if q['id']==13][0] } gate active={gate['active']} gate0={gate['param'][0]['value']}")
    print(f"  scenes0={[(m.get('uniqueid','')[:6], m['active']) for m in scene0]} eq_enabled={sel['eq_enabled']} eq={[q['value'] for q in sel['eq_params']]}")
    return inner

p = pb.load_plugin(VST)
base_bytes = open(BASE_PRESET, 'rb').read()
_s, _e, base_outer = split_preset(base_bytes)

print("== B0 baseline original file ==")
p.load_preset(BASE_PRESET)
y0 = summ("B0", render(p)); readback(p)

def trial(label, mutate, extra=None):
    print(f"\n== {label} ==")
    outer = copy.deepcopy(base_outer)
    inner = get_inner(outer)
    mutate(inner, outer)
    set_inner(outer, inner)
    data = build_preset(base_bytes, outer)
    open(TMP, 'wb').write(data)
    try:
        p.load_preset(TMP)
    except Exception as ex:
        print("  LOAD FAIL", repr(ex)); return None
    y = summ(label, render(p))
    print(f"  maxdiff vs B0 = {np.max(np.abs(y - y0)):.5f} corr={np.corrcoef(y, y0)[0,1]:.5f}")
    readback(p)
    return y

trial("T0 noop rebuild", lambda inner, outer: None)

def both_gain(inner, outer):
    set_param(amp_module(inner)['param'], 0, 0.15)
    set_param(emb_block(inner, 'bias.preamp')['params'], 13, 0.15)
trial("T1 gain both=0.15", both_gain)

def sig_gain(inner, outer):
    set_param(amp_module(inner)['param'], 0, 0.15)
trial("T2 gain sigPath-only=0.15", sig_gain)

def emb_gain(inner, outer):
    set_param(emb_block(inner, 'bias.preamp')['params'], 13, 0.15)
trial("T3 gain embedded-only=0.15", emb_gain)

def gate_on(inner, outer):
    g = inner['sigPath'][0]; g['active'] = True; set_param(g['param'], 0, 0.9)
trial("T4 gate on thresh0.9", gate_on)

def eq_on(inner, outer):
    gs = outer['appModel']['project']['liveSigPath']['globalSettings']
    sel = gs['output_setting'][gs['Selected']]
    sel['eq_enabled'] = True
    for q, v in zip(sel['eq_params'], [0.95, 0.05, 0.95, 0.05]):
        q['value'] = v
trial("T6 global EQ on", eq_on)

TS9_ID = str(uuid.uuid4()).upper()
def add_ts9(inner, outer):
    mod = {"dspId": "FX2.TS9", "id": TS9_ID, "active": True, "ModulePresetName": "", "selected": False,
           "param": [{"id": 0, "value": 0.85}, {"id": 1, "value": 0.5}, {"id": 2, "value": 0.7}]}
    inner['sigPath'].insert(1, mod)
trial("T5a add TS9 sigPath only", add_ts9)

def add_ts9_scenes(inner, outer):
    add_ts9(inner, outer)
    for slot in inner['scenes']['slot']:
        slot['iTonesPreset']['Fxs'][0]['Fxs'].insert(1, {"uniqueid": TS9_ID, "active": True,
            "Parameters": [{"index": 0, "value": 0.85}, {"index": 1, "value": 0.5}, {"index": 2, "value": 0.7}]})
trial("T5b add TS9 sigPath+scenes", add_ts9_scenes)

def amp_off_ts9(inner, outer):
    add_ts9_scenes(inner, outer)
    for m in inner['sigPath']:
        if m['dspId'] == 'BiasAmp2':
            m['active'] = False
trial("T7 TS9 with amp+cab OFF", amp_off_ts9)
print("\nTS9_ID used:", TS9_ID)
