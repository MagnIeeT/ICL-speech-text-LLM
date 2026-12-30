# E: reword the definitions, keep REAL names. How often does the answer change? (AF3, 3 seeds, 3 rewordings)
from lib import *
V={"IT":{"para":["104841","104905","105102"],"terse":["153139","153040","152635"],"verb":["153515","153709","153724"]},
"Sym":{"para":["105134","105242","151337"],"terse":["152607","152539","152439"],"verb":["192921","192931","192943"]},
"Flip":{"para":["151400","151421","151721"],"terse":["152229","152200","152151"],"verb":["193000","193016","193250"]}}
O={"IT":["2026-09-01/232820_*","2026-09-01/232856_*","2026-09-01/232938_*"],"Sym":["2026-09-01/233453_*","2026-09-01/233509_*","2026-09-01/233518_*"],"Flip":["2026-09-02/095835_*","2026-09-02/100340_*","2026-09-02/100425_*"]}
BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; rng=np.random.default_rng(0)
def ans(run):
    D=rows(run,"original"); return {k:parse(x["raw_prediction"],k[0],{c:c for c in LAB[k[0]]})[1] for k,x in D.items() if k in KEEP}
A={st:[ans(r) for r in rs] for st,rs in O.items()}; W={st:{v:[ans(f"2026-09-04/{r}_*") for r in rs] for v,rs in d.items()} for st,d in V.items()}
X={}
for st in A:
    for s in range(3):
        for t in TASKS:
            X[(st,s,t)]=np.array([[A[st][s].get(x)!=W[st][v][s].get(x) for x in BT[t]] for v in("para","terse","verb")]+[[A[st][s].get(x)==GOLD[x] for x in BT[t]]]+[[W[st][v][s].get(x)==GOLD[x] for x in BT[t]] for v in("para","terse","verb")],float)
def f(st,ts,idx,sd): return np.mean([np.mean([X[(st,s,t)][:,idx[t]].mean(1) for s in sd],0) for t in ts],0)
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1]))+tuple((t,[t]) for t in TASKS[1:]):
    for st in A:
        fu={t:np.arange(len(BT[t])) for t in ts}; p=f(st,ts,fu,(0,1,2)); B=np.array([f(st,ts,{t:rng.integers(0,len(BT[t]),len(BT[t])) for t in ts},rng.integers(0,3,3)) for _ in range(400)]); b=B[:,:3].mean(1)
        print(f"{nm:12}{st:5} answers changed: paraphrase {p[0]:.1%} terse {p[1]:.1%} verbose {p[2]:.1%} mean {p[:3].mean():.1%} [{np.percentile(b,2.5):.1%},{np.percentile(b,97.5):.1%}] | acc orig {p[3]:.2f} para {p[4]:.2f} terse {p[5]:.2f} verb {p[6]:.2f}")
