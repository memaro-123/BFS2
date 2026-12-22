import pedalboard as pb, numpy as np, soundfile as sf, os, json, re, struct
VST=r'C:\Program Files\Common Files\VST3\BIAS FX 2_x64.vst3'
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p=pb.load_plugin(VST)
orig=bytes(p.raw_state)
print('len',len(orig))
print('hex32',orig[:32].hex())
print('uint32@4', struct.unpack('<I',orig[4:8])[0])
# find xml
lt=orig.find(b'<')
gt=orig.rfind(b'>')
print('xml start',lt,'end',gt)
xml=orig[lt:gt+1]
print('xml len',len(xml))
# print skeleton: truncate long base64-ish runs
txt=xml.decode('utf-8',errors='replace')
# collapse runs of dots/long alphanum
print('--- XML (first 4000) ---')
print(txt[:4000])
