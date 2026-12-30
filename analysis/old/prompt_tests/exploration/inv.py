import json,glob,os
from collections import Counter
M=os.path.expanduser("~/training/symbol_training/metrics")
for f in sorted(glob.glob(M+"/2026-09-0[1-9]/*/*_p.json")+glob.glob(M+"/2026-1[12]-*/*/*_p.json")):
    try: d=json.load(open(f))
    except Exception as e: print(f,e); continue
    c=Counter((x["dataset_type"],x["validation_mode"]) for x in d)
    modes=sorted({m for _,m in c}); ts=sorted({t for t,_ in c})
    print(f[len(M)+1:].split('/')[0]+"/"+f.split('/')[-2][:75],len(d),"|",",".join(modes),"|",",".join(ts),"| scores" if any("label_scores" in x for x in d[:50]) else "")
