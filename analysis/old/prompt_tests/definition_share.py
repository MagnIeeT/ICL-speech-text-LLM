# definition answers as a share of (definition + name) answers in the wrong-name test, per task, both models, per seed
from per_task import *
for t in ["banking"]+TASKS:
    ts=TASKS[1:] if t=="banking" else [t]; print(t)
    for st in("base","IT","Sym","Flip"):
        o=[]
        for bb in("qwen","af3"):
            v=[]
            for s in sd(st):
                m=np.mean([X[(bb,st,s,u)].mean(1)[3:] for u in ts],0); v.append(100*m[0]/m.sum())
            o.append(f"{bb} {np.mean(v):3.0f} ({' '.join('%.0f'%z for z in v)})")
        print(f"   {st:5}"," | ".join(o))
