# conflict test (AF3): real names permuted onto wrong definitions
from lib import *
F={"base":["2026-09-02/153300_*"],"IT":["2026-09-02/151142_*","2026-09-02/151202_*","2026-09-02/152553_*"],"Sym":["2026-09-02/152609_*","2026-09-02/152628_*","2026-09-02/152838_*"],"SymDemo":["2026-09-02/152921_*","2026-09-02/152929_*","2026-09-02/152946_*"],"Flip":["2026-09-03/015906_*","2026-09-03/020043_*","2026-09-03/020129_*"]}
BAD=Counter()
print("share of answers: DEF = name shown next to the right definition; NAME = right class's old name (now has wrong definition); else")
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        L=logmap(r,0); D=rows(r,"flipped"); o=[]; tot=Counter()
        for t in TASKS:
            m={k.lower():v.lower() for k,v in L[t][0].items()}; inv={v:k for k,v in m.items()}
            c=Counter(); n=0
            for (tt,i),x in D.items():
                if tt!=t or (tt,i) not in KEEP: continue
                g=GOLD[(t,i)]
                if canon(x["true_label"]) not in (canon(m[g]),canon(g)): BAD[(r,t,g,m[g],x["true_label"])]+=1
                kd,a=parse(x["raw_prediction"],t,{k:k for k in LAB[t]}); n+=1
                c["DEF" if a==m[g] else "NAME" if a==g else "off" if a is None else "other"]+=1
            o.append(f"{t[:4]+t[-2:]} "+" ".join(f"{k}={c[k]/n:.0%}" for k in("DEF","NAME","other","off")))
        print(f"{st:8}{s} "," | ".join(o))
print("odd gold rows",sum(BAD.values()),BAD.most_common(5))
