import pedalboard as pb, numpy as np, soundfile as sf, os, base64, zlib, gzip, json
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VST=r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
STATES=os.path.join(BASE,'dataset_ready','reamp_presets','states')
os.makedirs(STATES,exist_ok=True)

# 1. compression check
p=pb.load_plugin(VST)
orig=bytes(p.raw_state)
lt=orig.find(b'<'); gt=orig.rfind(b'>')
xml=orig[lt:gt+1]
# try base64 segments
import re
cands=re.findall(rb'[A-Za-z0-9+/]{40,}={0,2}', xml)
print('num b64 candidates', len(cands))
for c in cands[:5]:
    for dec in (base64.b64decode,):
        try:
            b=dec(c, validate=False)
            for w in (15,-15,31,47):
                try:
                    d=zlib.decompress(b,wbits=w); print('zlib wbits',w,'len',len(d)); print(d[:400]); raise SystemExit
                except Exception as e: pass
            try:
                d=gzip.decompress(b); print('gzip len',len(d)); print(d[:400]); raise SystemExit
            except Exception as e: pass
        except Exception as e: pass
print('no decompression found')

# 2. interactive capture
AMPS=['clean_blackface','crunch_lead800','highgain_treadplate','metal_satan']
INSTR={
 'clean_blackface':"Select '67 Blackface V2 amp head, bypass all pedals (light noise gate OFF). Close window when done.",
 'crunch_lead800':"Select British Lead 800 amp head, bypass all pedals. Close window when done.",
 'highgain_treadplate':"Select '92 Treadplate V2 amp head, enable light Noise Gate. Close window when done.",
 'metal_satan':"Select Insane SATAN V2 amp head, enable light Noise Gate. Close window when done.",
}
for a in AMPS:
    print('\n===',a,'===')
    print(INSTR[a])
    input('Press Enter to open editor...')
    pl=pb.load_plugin(VST)
    pl.show_editor()
    data=bytes(pl.raw_state)
    out=os.path.join(STATES,a+'.vststate')
    open(out,'wb').write(data)
    print('saved',out,len(data))

# 3. verify
def rms(x): return 20*np.log10(np.sqrt(np.mean(x**2))+1e-12)
clip=os.path.join(BASE,'dataset_ready','di_clips','chugs','00_BN1-129-Eb_comp_mix_56185c94_w000.wav')
x,sr=sf.read(clip)
p1=pb.load_plugin(VST); p1.raw_state=open(os.path.join(STATES,'clean_blackface.vststate'),'rb').read()
y1=p1(x.astype(np.float32),sr)
p2=pb.load_plugin(VST); p2.raw_state=open(os.path.join(STATES,'metal_satan.vststate'),'rb').read()
y2=p2(x.astype(np.float32),sr)
sf.write(os.path.join(BASE,'dataset_ready','test_clean.wav'),y1,sr)
sf.write(os.path.join(BASE,'dataset_ready','test_metal.wav'),y2,sr)
corr=np.corrcoef(y1.flatten(),y2.flatten())[0,1]
print('clean rms',rms(y1),'metal rms',rms(y2))
print('corr',corr,'maxdiff',np.max(np.abs(y1-y2)))
