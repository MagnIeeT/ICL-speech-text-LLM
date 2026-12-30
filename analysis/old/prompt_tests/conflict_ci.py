# reviewer checks on the headline: strict neutral-name accuracy vs conflict, chance-of-map, IT minus Sym/Flip differences with CI, paired on same clips; also macro-F1; per task
from lib import *
P=table(); rng=np.random.default_rng(3); BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}
F={"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
X={}
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        L=logmap(r,0); D=rows(r,"flipped")
        for t in TASKS:
            m={k.lower():v.lower() for k,v in L[t][0].items()}
            an={x:parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1] if x in D else None for x in BT[t]}
            g=P[("af3",st,s)]["gen"]
            X[(st,s,t)]=np.array([[bool(g.get(x)) and g[x][0].startswith("listed") and g[x][1]==GOLD[x] for x in BT[t]],[an[x]==m[GOLD[x]] for x in BT[t]],[an[x]==GOLD[x] for x in BT[t]]],float)
def f(st,idx,sd): return np.mean([np.mean([X[(st,s,t)][:,idx[t]].mean(1) for s in sd],0) for t in TASKS[1:]],0)
full={t:np.arange(len(BT[t])) for t in TASKS}; S3=(1,2,3)
def ci(fn):
    v=[fn({t:rng.integers(0,len(BT[t]),len(BT[t])) for t in TASKS},{s:rng.integers(1,4,3) for s in F}) for _ in range(1000)]
    return f"{100*fn(full,{s:S3 for s in F}):+.0f} [{100*np.percentile(v,2.5):+.0f},{100*np.percentile(v,97.5):+.0f}]"
for st in("Sym","Flip"):
    print("banking",st,"minus IT: neutral names",ci(lambda i,s:f(st,i,s[st])[0]-f("IT",i,s["IT"])[0]),"| conflict, follows definition",ci(lambda i,s:f(st,i,s[st])[1]-f("IT",i,s["IT"])[1]))
print("Flip minus Sym conflict:",ci(lambda i,s:f("Flip",i,s["Flip"])[1]-f("Sym",i,s["Sym"])[1]))
for t in TASKS: print(t,{st:[round(float(v),2) for v in np.mean([X[(st,s,t)].mean(1) for s in S3],0)] for st in F},"(neutral right, DEF, NAME)")
# copying double dissociation: off-list rate under two symbol sets, AF3 & Qwen
print("not-a-listed-symbol rate, fixed symbols, per seed")
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        for nm,ts in(("emotion",TASKS[:1]),("banking",TASKS[1:])):
            print(bb,st,nm,[f"{np.mean([np.mean([not P[(bb,st,s)]['sym'][x][0].startswith('listed') for x in BT[t] if x in P[(bb,st,s)]['sym']]) for t in ts]):.0%}" for s in S3],end=" ; ")
        print()
