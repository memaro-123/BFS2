import json, random, os, copy, uuid
BASE="/mnt/c/Users/andre/ai slop"
CAT=json.load(open(f"{BASE}/dataset_ready/bias_schema_catalog.json"))
REF=json.load(open(f"{BASE}/dataset_ready/reference_presets/ref_01_45-100_High_Gain.json"))

AMPS={
 "clean_blackface": ("BiasAmp2","F16D4A30-288B-4432-88EC-7EBDBF01B747"),  # '67 Blackface Duo
 "crunch_lead800": ("BiasAmp2","82A6AAEE-F6FC-4865-B391-BD67BF8B8A1E"),  # British Lead 800
 "highgain_treadplate": ("BiasAmp2","6901FB81-AE59-4B4A-9B2F-F16C73BA9519"),  # Triple Treadplate
 "metal_satan": ("BiasAmp2","BA4AFE4F-8832-40DE-8F17-FB760842E67E"),  # Insane 6503
}

def make_preset(amp_name, model_guid, randomize=False, rng=None):
    p=copy.deepcopy(REF)
    # replace sigPath amp modules: keep noise gate + reverb, swap amp head/cab dspId instance id
    for m in p["sigPath"]:
        if "Amp" in m.get("dspId","") or m.get("dspId","").startswith("FX2.JTM") or m.get("dspId","").startswith("bias."):
            m["id"]=str(uuid.uuid4()).upper()
    # set amp model guid on head module
    for m in p["sigPath"]:
        if "AmpHead" in m.get("dspId","") or m.get("AmpType","")=="PackAmpHead":
            m["id"]=model_guid
    rng=rng or random.Random(42)
    meta_vec=[0.5]*24
    if randomize:
        for i in range(24):
            meta_vec[i]=round(rng.random(),6)
    return p, meta_vec

os.makedirs(f"{BASE}/dataset_ready/reamp_presets",exist_ok=True)
meta=[]
for name,guid in AMPS.items():
    p,vec=make_preset(name,guid,False)
    path=f"{BASE}/dataset_ready/reamp_presets/{name}.json"
    json.dump(p,open(path,"w"),indent=2)
    meta.append({"amp_class":name,"preset_json_path":path,"vector":vec,"type":"base"})
# 200 randomized
rng=random.Random(123)
for i in range(200):
    amp_name=random.choice(list(AMPS))
    guid=AMPS[amp_name][1]
    p,vec=make_preset(amp_name,guid,True,rng)
    path=f"{BASE}/dataset_ready/reamp_presets/rand_{i:04d}_{amp_name}.json"
    json.dump(p,open(path,"w"),indent=2)
    meta.append({"amp_class":amp_name,"preset_json_path":path,"vector":vec,"type":"random"})
json.dump(meta,open(f"{BASE}/dataset_ready/reamp_presets/presets_metadata.json","w"),indent=2)
print("generated",len(meta))
