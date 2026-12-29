# Qwen one-seed Nov-19 set: gold definition removed + conflict, from raw text, all methods
import json,glob,os
from lib import *
B=os.path.expanduser("~/training/eval_speech/metrics/2026-11-19/")
def L(n):
    f=glob.glob(B+n+"/*_p.json"); return json.load(open(f[0])) if f else []
def acc(d,mode,fn):
    c=defaultdict(list)
    for x in d:
        if x["validation_mode"]==mode and x["dataset_type"] in TASKS: c[x["dataset_type"]].append(fn(x))
    return {t:np.mean(v) for t,v in c.items()}
nm=lambda x:(x["raw_prediction"] or "").strip().lower()==x["true_label"].strip().lower()
bk=lambda a:np.mean([a[t] for t in TASKS[1:] if t in a]) if a else float("nan")
for m in("IT","Sym","Flip","Mix","Cons"):
    sg=L(f"diag_{m}_sg_heldout"); fl=L(f"diag_{m}_flip_heldout"); sf=L(f"diag_{m}_sgfresh_heldout")
    a=acc(sg,"original",nm)
    labs={t:set(LAB[t]) for t in TASKS}; F=[x for x in fl if x["true_label"].lower() in labs.get(x["dataset_type"],())]
    d=acc(F,"flipped",lambda x:x["predicted_label"].strip().lower()==x["true_label"].strip().lower()); n=acc(F,"flipped",nm)
    sgn=acc(sg,"original",lambda x:False)
    print(f"{m:5} gold def removed, real names: banking {bk(a):.2f} emotion {a.get(TASKS[0],np.nan):.2f} | conflict banking DEF {bk(d):.2f} NAME {bk(n):.2f} | emotion DEF {d.get(TASKS[0],np.nan):.2f} NAME {n.get(TASKS[0],np.nan):.2f}")
f=glob.glob(B+"diag_IT_flip_heldout/*_m.json")[0]; print(open(f).read()[:600])
