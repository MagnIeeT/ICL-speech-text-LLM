# Clips the SAME checkpoint gets right from the name alone. Now add definitions for half of the classes, never the correct one. Is the correct name still chosen? If not, where does the answer go?
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):
    from partial_definitions import *
ms=lambda a:f"{np.mean(a):.0f} ± {np.std(a,ddof=1):.0f}"
print("kept % per task (emotion, Skit, French, Korean), mean of tasks ± std over seeds | lost answers that go to a class WITH a definition % (chance about 55)")
for bb in bbs:
    for st in("IT","Sym","Flip"):
        K_,L_=[],[]
        for s in SDS:
            k,l=[],[]
            for t in TASKS:
                n=view(bb,st,s,"right","name",t)==G[t]; a=MD[bb,st,s,"both",t]; k.append(100*(a==G[t])[n].mean()); w=[LAB[t][a[j]] not in U[t][j] for j in np.where(n&(a!=G[t])&(a>=0))[0]]; l.append(100*np.mean(w) if w else np.nan)
            K_.append(k); L_.append(l)
        K_,L_=np.array(K_),np.array(L_); print(f"{bb:5}{st:5}",np.round(K_.mean(0)),"|",ms(K_.mean(1)),"per seed",np.round(K_.mean(1)),"|",np.round(np.nanmean(L_,0)),f"mean {np.nanmean(L_):.0f}")
print("\npre-trained vs trained: names only, label1..N, normal prompt (mean of four tasks)")
from names_only_test import Z
for bb in bbs:
    for st in("base","IT","Sym","Flip"): print(f"{bb:5}{st:5}"," / ".join("%.0f"%np.mean([np.mean([f(s,t) for s in sd(st)]) for t in TASKS]) for f in(lambda s,t:Z[(bb,st,s,t)].mean(),lambda s,t:X[(bb,st,s,t)][2].mean(),lambda s,t:X[(bb,st,s,t)][0].mean())))
