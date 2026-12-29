# One table per unseen task (no banking average): accuracy with correct names, and what is followed when name and definition disagree
from per_task import *
import numpy as np
for bb in("qwen","af3"):
    print("\n"+bb,"| cells: mean over seeds (per seed) | real names acc | symbols | label1..N | conflict DEF / NAME")
    for t in TASKS:
        for st in("base","IT","Sym","Flip"):
            ks=sorted({k for k in X if k[0]==bb and k[1]==st and k[3]==t},key=str)
            if not ks: continue
            V=np.array([[np.nanmean(np.asarray(X[k][i],float)) for i in range(5)] for k in ks]); m=V.mean(0)
            print(f"{t:13} {st:5} n={np.asarray(X[ks[0]][0]).size:5} real {m[0]:.0f} sym {m[1]:.0f} gen {m[2]:.0f} | DEF {m[3]:.0f} NAME {m[4]:.0f} | seeds "+" ".join("%.0f/%.0f"%(v[3],v[4]) for v in V)+" | real seeds "+" ".join("%.0f"%v[0] for v in V))
