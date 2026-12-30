import json,glob,os
from collections import Counter
M=os.path.expanduser("~/training/symbol_training/metrics")
for r in ["2026-09-01/235158_*","2026-12-21/fx_IT_s1","2026-11-25/gl_IT_s1_g1","2026-12-29/fl_qa_s1","2026-12-20/af_nt_IT_s1","2026-12-20/af_nt_base","2026-09-01/234052_*"]:
    fs=glob.glob(f"{M}/{r}/*_p.json"); print(r,fs)
    if not fs: continue
    d=json.load(open(fs[0])); print(len(d),Counter((x["dataset_type"],x["validation_mode"]) for x in d))
    x=d[0]; print({k:(str(v)[:1500]) for k,v in x.items()})
