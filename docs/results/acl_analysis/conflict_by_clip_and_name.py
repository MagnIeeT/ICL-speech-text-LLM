# A,N: AF3 conflict: which clips and names? difficulty = share of the 10 AF3 ckpts wrong under label1..N (excluding this ckpt's strategy)
from lib import *
P=table(); F={"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}
R={}
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        L=logmap(r,0); D=rows(r,"flipped")
        for x in KEEP:
            if x not in D: continue
            m={k.lower():v.lower() for k,v in L[x[0]][0].items()}; a=parse(D[x]["raw_prediction"],x[0],{k:k for k in LAB[x[0]]})[1]
            R[(st,s,x)]="D" if a==m[GOLD[x]] else "N" if a==GOLD[x] else "o"
g=lambda st,s,x:(lambda e:bool(e) and (e[2] or e[1])==GOLD[x])(P[("af3",st,s)]["gen"].get(x))
print("by difficulty (share of other strategies' ckpts wrong with label1..N), banking: DEF/NAME among all, n")
for st in F:
    b=defaultdict(Counter)
    for (q,s,x),v in R.items():
        if q!=st or x[0]=="ravdess_song": continue
        d=np.mean([not g(o,z,x) for o in F if o!=st for z in(1,2,3)]); b["easy" if d==0 else "hard" if d>=.5 else "mid"][v]+=1
    print("  ",st," ".join(f"{k}: DEF {b[k]['D']/sum(b[k].values()):.0%} NAME {b[k]['N']/sum(b[k].values()):.0%} n={sum(b[k].values())}" for k in("easy","mid","hard")))
print("per class name share N/(N+D), IT and Sym, all seeds; * = IT range over seeds")
for t in TASKS:
    o=[]
    for c in LAB[t]:
        v={}
        for st in("IT","Sym"):
            v[st]=[(lambda C:C["N"]/(C["N"]+C["D"]) if C["N"]+C["D"]>=5 else np.nan)(Counter(R[(st,s,x)] for x in BT[t] if GOLD[x]==c and (st,s,x) in R)) for s in(1,2,3)]
        o.append((np.nanmean(v["IT"]),f"{c} IT {np.nanmean(v['IT']):.2f} ({np.nanmin(v['IT']):.2f}-{np.nanmax(v['IT']):.2f}) Sym {np.nanmean(v['Sym']):.2f}"))
    print(t,"; ".join(a for _,a in sorted(o,reverse=True)))
print("do seeds agree on WHICH clips the name wins? (corr of N indicator across seeds), and across strategies")
import itertools
for st in("IT","Sym"):
    print("  ",st,[f"{t[:4]+t[-2:]} {np.mean([np.corrcoef([R.get((st,a,x))=='N' for x in BT[t]],[R.get((st,b,x))=='N' for x in BT[t]])[0,1] for a,b in itertools.combinations((1,2,3),2)]):.2f}" for t in TASKS])
