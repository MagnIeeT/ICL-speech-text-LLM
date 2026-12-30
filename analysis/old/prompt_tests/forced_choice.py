# forced choice among the listed names (log-prob scores), seed 1; real vs label1..N; also silence prior
from lib import *
P=table()
R={"qwen":{s:f"2026-12-21/cal_qa_{s}" for s in("base","IT","Sym","Mixed")},"af3":{s:f"2026-12-21/cal_af_{s}" for s in("base","IT","Sym")}}
print("acc: forced choice | free answer credited. columns real, label1..N ; margin p(top)")
for bb,d in R.items():
    for st,r in d.items():
        for n,mode in(("real","original"),("gen","fixed")):
            D=rows(r,mode); o=[]
            for t in TASKS:
                ks=[k for k in D if k[0]==t and k in KEEP and D[k].get("label_scores")]
                sc={k:{c.lower():v for c,v in D[k]["label_scores"].items()} for k in ks}
                pick={k:max(sc[k],key=lambda c:sc[k][c][0]) for k in ks}
                a=np.mean([pick[k]==GOLD[k] for k in ks])
                fr=np.mean([(lambda e:(e[2] or e[1])==GOLD[k])((lambda q:(q[0],q[1],q[1]))(parse(D[k]["raw_prediction"],t,shown(n,t)))) for k in ks])
                mass=np.mean([np.exp(np.logaddexp.reduce([v[0] for v in sc[k].values()])) for k in ks])
                top=Counter(pick.values()).most_common(2)
                o.append(f"{t[:4]+t[-2:]} {a:.2f}|{fr:.2f} listmass {mass:.2f} {top[0][0][:9]} {top[0][1]/len(ks):.0%}")
            print(bb,st,n," ; ".join(o))
