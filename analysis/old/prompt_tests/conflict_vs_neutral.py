from lib import *
P=table(); rng=np.random.default_rng(0)
F={"base":["2026-09-02/153300_*"],"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; X={}
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        L=logmap(r,0); D=rows(r,"flipped")
        for t in TASKS:
            m={k.lower():v.lower() for k,v in L[t][0].items()}; d=[];nm=[];g=[];real=[]
            for x in BT[t]:
                a=parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1] if x in D else None
                d.append(a==m[GOLD[x]]); nm.append(a==GOLD[x])
                e=P[("af3",st,s)]["gen"].get(x); g.append(bool(e) and (e[2] or e[1])==GOLD[x] and e[0].startswith("listed"))
                e=P[("af3",st,s)]["real"].get(x); real.append(bool(e) and e[1]==GOLD[x])
            X[(st,s,t)]=np.array([real,g,d,nm],float)
def f(st,ts,idx,sd): return np.mean([np.mean([X[(st,s,t)][:,idx[t]].mean(1) for s in sd],0) for t in ts],0)
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1])):
    print(nm,"cols: right with real names | right with label1..N (listed) | conflict: follows DEFINITION | conflict: follows NAME")
    for st in F:
        sd=(1,) if st=="base" else (1,2,3); p=f(st,ts,{t:np.arange(len(BT[t])) for t in ts},sd)
        B=np.array([f(st,ts,{t:rng.integers(0,len(BT[t]),len(BT[t])) for t in ts},rng.choice(sd,len(sd))) for _ in range(1000)])
        print(f"  {st:5}"," | ".join(f"{100*p[i]:.0f} [{100*np.percentile(B[:,i],2.5):.0f},{100*np.percentile(B[:,i],97.5):.0f}]" for i in range(4)))
print("among clips each IT ckpt gets right BOTH with real names and with label1..N (banking): share following definition / name in conflict")
for st in F:
    sd=(1,) if st=="base" else (1,2,3); o=[]
    for t in TASKS[1:]:
        A=np.concatenate([X[(st,s,t)] for s in sd],1); k=(A[0]>0)&(A[1]>0); o.append(f"{t} n={k.sum()} DEF {A[2][k].mean():.0%} NAME {A[3][k].mean():.0%}")
    print("  ",st," ; ".join(o))
