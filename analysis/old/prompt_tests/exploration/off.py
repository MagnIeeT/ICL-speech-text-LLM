import sys,glob,json,os
sys.path.insert(0,os.path.expanduser("~/ICL-speech-text-LLM/analysis/paper"))
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import fresh
from fresh import ck
from difficulty import UNSEEN,M,GEN
from collections import Counter
def raw(run,mode):
    d=json.load(open(glob.glob(f"{M}/{run}/*_p.json")[0]))
    return [x for x in d if x["dataset_type"] in UNSEEN and x["validation_mode"]==mode]
S={(b,st,s):ck(b,st,s) for b in("qwen","af3") for st in("IT","Sym","Flip") for s in(1,2,3)}
S[("af3","base",0)]={"real":("2026-12-20/af_nt_base","original"),"sym":("2026-12-20/af_nt_base","fixed"),"gen":("2026-12-20/af_nt_base",GEN)}
for k,c in S.items():
    for n,v in c.items():
        d=raw(*v); labs={t:{x["true_label"].strip().lower() for x in d if x["dataset_type"]==t} for t in UNSEEN}
        o=[x for x in d if x["predicted_label"].strip().lower() not in labs[x["dataset_type"]]]
        per=Counter(x["dataset_type"] for x in o)
        nm=sum(x["raw_prediction"].strip().lower() in labs[x["dataset_type"]] for x in o)
        print(k,n,"N",len(d),"off",len(o),dict(per),"raw is real name:",nm,Counter((x["raw_prediction"][:45],x["predicted_label"][:25]) for x in o).most_common(4))
