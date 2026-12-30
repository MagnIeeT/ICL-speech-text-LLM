# clips a checkpoint gets right with the name ALONE and with the definition ALONE: which clue wins when they disagree?
from names_only_test import Z,X,BT,TASKS,sd
import numpy as np
rng=np.random.default_rng(0)
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1])):
    print(nm,": follows definition / follows name, task average, on matched clips [95% CI for definition]")
    for bb in("qwen","af3"):
        for st in("base","IT","Sym","Flip"):
            K={(s,t):(Z[(bb,st,s,t)]>0)&(X[(bb,st,s,t)][2]>0) for s in sd(st) for t in ts}
            def f(seeds,idx):
                o=[]
                for t in ts:
                    a=np.concatenate([X[(bb,st,s,t)][3:][:,idx[t]][:,K[(s,t)][idx[t]]] for s in seeds],1)
                    if a.shape[1]: o.append(a.mean(1))
                return np.mean(o,0)
            full={t:np.arange(len(BT[t])) for t in ts}; p=f(sd(st),full); S=list(sd(st))
            B=np.array([f(rng.choice(S,len(S)),{t:rng.integers(0,len(BT[t]),len(BT[t])) for t in ts}) for _ in range(500)])
            print(f"   {bb:5}{st:5} {p[0]:3.0f} / {p[1]:3.0f}  [{np.nanpercentile(B[:,0],2.5):.0f},{np.nanpercentile(B[:,0],97.5):.0f}]  per seed "+" ".join("%.0f/%.0f"%tuple(f([s],full)) for s in S)+"  clips per task",[int(np.mean([K[(s,t)].sum() for s in S])) for t in ts])
