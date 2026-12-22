import pedalboard as pb, numpy as np, soundfile as sf, os, time, shutil, glob
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VST=r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
STATES=os.path.join(BASE,'dataset_ready','reamp_presets','states')
OUT=os.path.join(BASE,'dataset_ready','sanity_check')
os.makedirs(OUT,exist_ok=True)
# pick clips
chugs=sorted(glob.glob(os.path.join(BASE,'dataset_ready','di_clips','chugs','*.wav')))[0]
chords=sorted(glob.glob(os.path.join(BASE,'dataset_ready','di_clips','chords','*.wav')))[0]
sweeps=sorted(glob.glob(os.path.join(BASE,'dataset_ready','di_clips','synth_sweeps','*.wav')))[0]
clips={'chugs':chugs,'chords':chords,'synth_sweeps':sweeps}
amps=['clean_blackface','crunch_lead800','highgain_treadplate','metal_satan']
states={a:open(os.path.join(STATES,a+'.vststate'),'rb').read() for a in amps}
t0=time.time(); n=0
results={}
for cname,cpath in clips.items():
    x,sr=sf.read(cpath)
    for a in amps:
        p=pb.load_plugin(VST); p.raw_state=states[a]
        y=p(x.astype(np.float32),sr)
        outp=os.path.join(OUT,f'{cname}_{a}.wav')
        sf.write(outp,y,sr)
        results[(cname,a)]=y
        n+=1
dt=time.time()-t0
print('rendered',n,'clips in',round(dt,2),'s =>',round(n/dt,3),'clips/s')
# latency via cross-corr on sweep
print('\nLatency (samples/ms):')
for a in amps:
    x,sr=sf.read(sweeps); y=results[('synth_sweeps',a)]
    # cross corr
    corr=np.correlate(y.flatten(),x.flatten(),'full')
    lag=np.argmax(corr)-(len(x)-1)
    print(f'  {a}: {lag} samples = {lag/sr*1000:.2f} ms')
# pairwise corr matrix on chugs
print('\nPairwise corr (chugs):')
M=np.zeros((4,4))
for i,a in enumerate(amps):
    for j,b in enumerate(amps):
        M[i,j]=np.corrcoef(results[('chugs',a)].flatten(),results[('chugs',b)].flatten())[0,1]
for row in M: print('  '+' '.join(f'{v:.4f}' for v in row))
# health
print('\nHealth:')
allrms=[]; allpeak=[]
for (cname,a),y in results.items():
    rms=20*np.log10(np.sqrt(np.mean(y**2))+1e-12)
    peak=20*np.log10(np.max(np.abs(y))+1e-12)
    allrms.append(rms); allpeak.append(peak)
    nan=int(np.isnan(y).any()); clip=int((np.abs(y)>0.99).any())
    print(f'  {cname}_{a}: rms={rms:.2f} peak={peak:.2f} nan={nan} clip={clip}')
print('min RMS',min(allrms),'max peak',max(allpeak))
# disk
free=shutil.disk_usage('C:\\').free/1e9
print('\nfree GB on C:',round(free,2))
total_files=14016
print('ETA for',total_files,'files:',round(total_files/(n/dt)/60,1),'min')
