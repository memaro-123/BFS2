import glob
import time

t_import0 = time.time()
from rendering import audio as audio_mod
from rendering.runner import RenderContext, make_spec

print(f"import rendering.runner: {time.time()-t_import0:.2f}s", flush=True)

# sf.info cost over existing wavs (resume-time _intact check)
wavs = sorted(glob.glob("renders_v52/pass1/clean_blackface/wav/*.wav"))[:100]
t0 = time.time()
for w in wavs:
    audio_mod.verify_wav_file(w)
dt = time.time() - t0
print(f"verify_wav_file x{len(wavs)}: {dt:.2f}s ({dt/max(len(wavs),1)*1000:.1f}ms/file) "
      f"=> x1390 done = {dt/max(len(wavs),1)*1390:.1f}s per shard startup", flush=True)

t0 = time.time()
ctx = RenderContext(52)
print(f"RenderContext init (pools+catalog+Host load_plugin): {time.time()-t0:.2f}s", flush=True)

# 8 sequential in-memory renders, pass4 crunch (heaviest chain family)
for i in range(8):
    spec = make_spec(4, "crunch_lead800", 9000 + i, 52, ctx.pools, ctx.catalog)
    t0 = time.time()
    wet, mets, lag, sig = ctx.render_one(4, spec)
    print(f"render_one #{i}: {time.time()-t0:.2f}s lag={lag} peak={mets['peak']:.3f} sha={mets['sha256'][:8]}", flush=True)

# raw process_stereo decay on fixed buffer
import numpy as np
x = np.zeros(2 * 44100, dtype=np.float32); x[1000] = 0.5
for i in range(4):
    t0 = time.time()
    ctx.host.process_stereo(x, 44100)
    print(f"process_stereo 1s-audio #{i}: {time.time()-t0:.2f}s", flush=True)
print("BENCH DONE", flush=True)
