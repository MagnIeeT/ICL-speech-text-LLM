import os,re,json,hashlib,sys
from collections import Counter
from datasets import load_from_disk, Audio
env=dict(re.findall(r"^(\w+)=(.*)$",open(os.path.expanduser("~/ICL-speech-text-LLM/.env")).read(),re.M))
out={}
for t in ["RAVDESS_SONG","SKIT_S2I","MINDS14_FR","MINDS14_KO"]:
    d=load_from_disk(os.path.expandvars(env[t+"_TEST_PATH"].strip('"')))
    if hasattr(d,"keys"): d=d[list(d.keys())[0]]
    a=d.cast_column("audio",Audio(decode=False))["audio"] if "audio" in d.column_names else [None]*len(d)
    h=[hashlib.md5(x["bytes"]).hexdigest() if x and x.get("bytes") else (x or {}).get("path") for x in a]
    lab=[c for c in d.column_names if c in("emotion_label","intent_label")][0]
    txt=[str(x) for x in d["text"]]; L=[str(x).lower() for x in d[lab]]
    ex=[c for c in d.column_names if c not in("audio","few_shot_examples","text",lab)]
    print(t,len(d),"unique audio",len(set(h)),"unique text+label",len(set(zip(txt,L))),ex,{k:str(d[0][k])[:60] for k in ex})
    out[t.lower()]=[dict(text=a,gold=b,audio=c,**{k:str(v) for k,v in e.items()}) for a,b,c,e in zip(txt,L,h,[dict(zip(ex,v)) for v in zip(*[d[k] for k in ex])] if ex else [{}]*len(d))]
json.dump(out,open(sys.argv[1],"w"))
