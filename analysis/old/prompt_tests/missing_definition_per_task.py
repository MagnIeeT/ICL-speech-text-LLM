# Qwen, ONE seed (Nov 19): the correct class's definition is removed, everything else stays. All four tasks, fixed scoring.
import json,glob,os
from lib import *
B=os.path.expanduser("~/training/eval_speech/metrics/2026-11-19/")
def L(n):
    f=glob.glob(B+n+"/*_p.json"); return json.load(open(f[0])) if f else []
for m in("IT","Sym","Flip"):
    for tag,modes in(("sg",None),("sgfresh",None),("flip",None)):
        d=L(f"diag_{m}_{tag}_heldout"); c=defaultdict(list); u=defaultdict(list)
        for x in d:
            t=x["dataset_type"]
            if t not in TASKS: continue
            g=x["true_label"].strip().lower(); c[(x["validation_mode"],t)].append(parse(x["raw_prediction"] or "",t,{k:k for k in LAB[t]})[1]==g); u[(x["validation_mode"],t)].append((x["predicted_label"] or "").strip().lower()==g)
        for md in sorted({k[0] for k in c}): print(f"{m:5}{tag:8} mode {md:9} real-name scoring / mapped scoring:"," ".join(f"{t[:4]+t[-2:]} {100*np.mean(c[(md,t)]):.0f}/{100*np.mean(u[(md,t)]):.0f} (n={len(c[(md,t)])})" for t in TASKS if (md,t) in c))
