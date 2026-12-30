# AF3 VALIDATION clips (disjoint from test): conflict for 7 training regimes + names-only for IT/Sym
from lib import *
rng=np.random.default_rng(0)
FL={"base":["2026-08-06/122937"],"IT def":["2026-08-06/122840","2026-08-06/122730"],"IT def+demo":["2026-08-11/183222","2026-08-11/183326","2026-08-11/183620"],"IT demo":["2026-08-11/183628","2026-08-11/183636","2026-08-11/183736"],
"Sym def":["2026-08-06/122230","2026-08-06/122620","2026-08-06/122635"],"Sym def+demo":["2026-08-11/182919","2026-08-11/182935","2026-08-11/182942"],"Sym demo":["2026-08-11/182952","2026-08-11/183057","2026-08-11/183200"]}
NO={"IT def":["2026-08-06/140135","2026-08-06/140051"],"Sym def":["2026-08-06/135658","2026-08-06/135930"]}
def load(run,t):
    f=glob.glob(M+run+"*/*_p.json"); assert len(f)==1,(run,f); return [x for x in json.load(open(f[0])) if x["dataset_type"]==t]
REF={t:load("2026-08-06/140051",t) for t in TASKS}; TX={t:[x["text"].strip() for x in REF[t]] for t in TASKS}; G={t:[x["true_label"].strip().lower() for x in REF[t]] for t in TASKS}
C={}
for st,rs in FL.items():
    for s,r in enumerate(rs):
        L=logmap(r,0)
        for t in TASKS:
            d=load(r,t); assert [x["text"].strip() for x in d]==TX[t],(r,t,len(d)); assert len(L[t])==1,(r,t,len(L[t]))
            m={k.lower():v.lower() for k,v in L[t][0].items()}; a=[parse(x["raw_prediction"],t,{k:k for k in LAB[t]})[1] for x in d]
            C[(st,s,t)]=np.array([[y==m[g],y==g] for y,g in zip(a,G[t])],float)
BK=TASKS[1:]
def ms(st,ts,idx=None,sd=None):
    sd=range(len(FL[st])) if sd is None else sd
    return np.mean([np.mean([C[(st,s,t)][idx[t] if idx else slice(None)].mean(0) for s in sd],0) for t in ts],0)*100
print("regime | banking DEF, NAME [95% CI] | per seed DEF/NAME | emotion DEF/NAME")
for st in FL:
    p=ms(st,BK); B=np.array([ms(st,BK,{t:rng.integers(0,len(TX[t]),len(TX[t])) for t in BK},rng.integers(0,len(FL[st]),len(FL[st]))) for _ in range(500)]); q=np.percentile(B,[2.5,97.5],axis=0)
    print(f"{st:13} DEF {p[0]:.0f} [{q[0,0]:.0f},{q[1,0]:.0f}] NAME {p[1]:.0f} [{q[0,1]:.0f},{q[1,1]:.0f}] | "," ".join("%.0f/%.0f"%tuple(ms(st,BK,None,[s])) for s in range(len(FL[st])))," | %.0f/%.0f"%tuple(ms(st,TASKS[:1])))
print("\nnames ONLY (no definitions) accuracy, then conflict on clips the SAME ckpt got right from the name alone")
for st,rs in NO.items():
    for s,r in enumerate(rs):
        o=[];tot=[]
        for t in BK+TASKS[:1]:
            d=load(r,t); assert [x["text"].strip() for x in d]==TX[t]
            k=np.array([parse(x["raw_prediction"],t,{z:z for z in LAB[t]})[1]==g for x,g in zip(d,G[t])]); c=C[(st,s,t)][k].mean(0)
            o.append(f"{t[:4]+t[-2:]} names-only {k.mean():.0%} -> DEF {c[0]:.0%} NAME {c[1]:.0%}"); 
            if t in BK: tot.append([k.mean(),*c])
        print(f"{st} s{s+1}","; ".join(o)," | banking mean %.2f DEF %.2f NAME %.2f"%tuple(np.mean(tot,0)))
