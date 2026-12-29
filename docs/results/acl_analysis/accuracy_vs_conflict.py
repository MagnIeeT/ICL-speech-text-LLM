# does ordinary (real-name) or neutral-name accuracy predict name-following? AF3 checkpoints incl. SymDemo + base
from lib import *
P=table()
F={"base":["2026-09-02/153300_*"],"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; rowsout=[]
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        L=logmap(r,0); D=rows(r,"flipped"); v=defaultdict(list)
        for t in TASKS[1:]:
            m={k.lower():z.lower() for k,z in L[t][0].items()}; a={x:parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1] for x in BT[t] if x in D}
            v["DEF"].append(np.mean([a.get(x)==m[GOLD[x]] for x in BT[t]])); v["NAME"].append(np.mean([a.get(x)==GOLD[x] for x in BT[t]]))
            for n in("real","gen"): v[n].append(np.mean([(lambda e:bool(e) and e[1]==GOLD[x])(P[("af3",st,s)][n].get(x)) for x in BT[t]]))
        q={k:np.mean(z) for k,z in v.items()}; rowsout.append((st,s,q)); print(st,s," ".join(f"{k} {100*z:.0f}" for k,z in q.items()))
T=[q for st,s,q in rowsout if st!="base"]; sp=lambda a,b:np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
for n in("real","gen"): print(n,"vs NAME, 9 trained ckpts: pearson %.2f spearman %.2f; range %.0f-%.0f"%(np.corrcoef([q[n] for q in T],[q["NAME"] for q in T])[0,1],sp([q[n] for q in T],[q["NAME"] for q in T]),100*min(q[n] for q in T),100*max(q[n] for q in T)))
print("NAME range",[round(100*f(q["NAME"] for q in T)) for f in(min,max)])
