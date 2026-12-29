# what are the biases? over-pick minus gold (pts of task), seed mean, only where all 3 seeds agree in sign; and combining recipes vs seeds
from lib import *
import itertools
P=table(); cls=lambda e:e[2] or e[1]
BT={t:[x for x in KEEP if x[0]==t] for t in TASKS}
for t in TASKS:
    g=Counter(GOLD[x] for x in BT[t]); N=len(BT[t])
    print("\n",t,"picks/gold ratio per class (seed mean; * all seeds same side by >15%)")
    for bb in("qwen","af3"):
        for n in("real","gen"):
            for st in("base","IT","Sym","Flip","DefCheck","Mixed"):
                ck_=[k for k in P if k[0]==bb and k[1]==st]
                if not ck_: continue
                o=[]
                for c in LAB[t]:
                    r=[sum(cls(P[k][n][x])==c for x in BT[t] if x in P[k][n])/g[c] for k in ck_] if g[c] else [np.nan]
                    f="*" if len(r)>1 and (all(v>1.15 for v in r) or all(v<.85 for v in r)) else ""
                    o.append(f"{c[:9]} {np.mean(r):.1f}{f}")
                print(f"{bb:5}{n:5}{st:9}"," ".join(o))
print("\nmajority vote of 3 (ties -> first): 3 seeds of one recipe vs 1 seed from each of IT,Sym,Flip")
def vote(ps,t):
    ok=0
    for x in BT[t]:
        v=[cls(p[x]) if x in p else None for p in ps]; v=[u for u in v if u]
        if v: ok+=Counter(v).most_common(1)[0][0]==GOLD[x]
    return ok/len(BT[t])
for bb in("qwen","af3"):
    for n in("real","sym","gen"):
        o=[f"{st}: single {np.mean([vote([P[(bb,st,i)][n]],t) for i in(1,2,3) for t in TASKS]):.3f} seeds {np.mean([vote([P[(bb,st,i)][n] for i in pr],t) for pr in itertools.permutations((1,2,3)) for t in TASKS]):.3f}" for st in("IT","Sym","Flip")]
        m=np.mean([vote([P[(bb,s,i)][n] for s,i in pr],t) for a in(1,2,3) for b in(1,2,3) for c in(1,2,3) for pr in itertools.permutations((("IT",a),("Sym",b),("Flip",c))) for t in TASKS])
        print(bb,n," | ".join(o),f"| mixed recipes {m:.3f}")
