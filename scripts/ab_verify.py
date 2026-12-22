import pedalboard as pb, numpy as np, soundfile as sf, os, json, shutil
VST=r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP=os.path.join(BASE,'dataset_ready','di_clips','chugs','00_BN1-129-Eb_comp_mix_56185c94_w000.wav')
x,sr=sf.read(CLIP)
print('clip',x.shape,sr)
p=pb.load_plugin(VST)
print('params keys[:30]', list(p.parameters.keys())[:30])
rs=p.raw_state
print('raw_state len', len(rs))
print('first 300:', repr(rs[:300]))
# Try raw_state JSON parse
try:
    txt=rs.decode('utf-8',errors='replace')
    print('utf8 ok, has {:', '{' in txt)
except Exception as e:
    print('decode err', e)
# Test render dry
y_dry=p(x.astype(np.float32),sr)
print('dry rms', 20*np.log10(np.sqrt(np.mean(y_dry**2))+1e-12))
# Method A: try setting raw_state from preset file
for name in ['clean_blackface','metal_satan']:
    preset=json.load(open(os.path.join(BASE,'dataset_ready','reamp_presets',name+'.json')))
    pb2=pb.load_plugin(VST)
    try:
        pb2.raw_state=json.dumps(preset).encode()
        print(name,'raw_state set OK')
    except Exception as e:
        print(name,'raw_state set FAIL', e)
    y=pb2(x.astype(np.float32),sr)
    sf.write(os.path.join(BASE,'dataset_ready',f'test_{name}.wav'),y,sr)
    print(name,'rms',20*np.log10(np.sqrt(np.mean(y**2))+1e-12))
