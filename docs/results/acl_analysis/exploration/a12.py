# robustness of the conflict result: exemplar symbol tuning, static symbols; per-seed; chance level; does accuracy with neutral names predict conflict?
from lib import *
P=table(); BT={t:[x for x in KEEP if x[0]==t] for t in TASKS}
F={"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"SymDemo":["2026-09-02/152921_*","2026-09-02/152929_*","2026-09-02/152946_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
print("per seed, banking mean: definition-right with label1..N -> definition / name in conflict; + name share of the two")
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        L=logmap(r,0); D=rows(r,"flipped"); a=[];b=[];c=[]
        for t in TASKS[1:]:
            m={k.lower():v.lower() for k,v in L[t][0].items()}
            ans={x:parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1] for x in BT[t] if x in D}
            a.append(np.mean([ans.get(x)==m[GOLD[x]] for x in BT[t]])); b.append(np.mean([ans.get(x)==GOLD[x] for x in BT[t]]))
            if ("af3",st,s) in P: c.append(np.mean([(lambda e:e and e[0].startswith('listed') and e[1]==GOLD[x])(P[("af3",st,s)]["gen"].get(x)) or False for x in BT[t]]))
        print(f"  {st:8}{s} neutral {np.mean(c) if c else float('nan'):.2f} | DEF {np.mean(a):.2f} NAME {np.mean(b):.2f} | name share {np.mean(b)/(np.mean(a)+np.mean(b)):.2f}")
