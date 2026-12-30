import json,glob,os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
B=os.path.expanduser("~/training/")
def one(f):
    try: d=json.load(open(f))
    except Exception as e: return f"{f} ERR"
    if not isinstance(d,list) or not d or "dataset_type" not in d[0]: return None
    m=sorted({x.get("validation_mode","?") for x in d}); t=Counter(x["dataset_type"] for x in d)
    n=f[len(B):].split('/'); s="scores" if any("label_scores" in x for x in d[:30]) else ""
    return f"{n[0]}/{n[-3]}/{n[-2][:70]} | {len(d)} | {','.join(m)} | {','.join(k[:4]+k[-2:] for k in t)[:90]} {s}"
fs=[f for d in("eval_speech","e0a","e0b","heldout") for f in glob.glob(B+d+"/**/*_p.json",recursive=True)]
with ProcessPoolExecutor(12) as p:
    for r in sorted(filter(None,p.map(one,fs))): print(r)
