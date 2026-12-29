# replicate the decomposition with the September 'fresh' symbols (different random symbols per run)
from lib import *
import warnings; warnings.filterwarnings("ignore")
F={("qwen","base"):["2026-09-01/234052_*"],("qwen","IT"):["2026-09-01/235158_*","2026-09-01/235236_*","2026-09-02/092914_*"],("qwen","Sym"):["2026-09-02/092928_*","2026-09-02/093100_*","2026-09-02/093251_*"],("qwen","Flip"):["2026-09-03/181456_*","2026-09-03/181729_*","2026-09-03/183002_*"],
("af3","base"):["2026-09-01/234945_*"],("af3","IT"):["2026-09-01/232820_*","2026-09-01/232856_*","2026-09-01/232938_*"],("af3","Sym"):["2026-09-01/233453_*","2026-09-01/233509_*","2026-09-01/233518_*"],("af3","Flip"):["2026-09-02/095835_*","2026-09-02/100340_*","2026-09-02/100425_*"]}
odd=Counter()
for (bb,st),rs in F.items():
    res=defaultdict(list)
    for r in rs:
        L=logmap(r,0); D=rows(r,"fresh")
        for t in TASKS:
            if len(L[t])!=1: odd[(bb,st,r,t,len(L[t]))]+=1
            if not L[t]: continue
            sh={k.lower():v for k,v in L[t][0].items()}; ks=[k for k in D if k[0]==t and k in KEEP]; E_=[]
            for k in ks:
                kd,cl=parse(D[k]["raw_prediction"],t,sh); rs_=cl if kd.startswith("listed") else (rescue(D[k]["raw_prediction"],sh) if kd=="other" else None)
                E_.append((kd,cl,rs_,GOLD[k]))
            N=len(E_); res[t].append((sum(e[0]=="listed" and e[1]==e[3] for e in E_)/N,sum(e[2]==e[3] for e in E_)/N,sum((e[2] or e[1])==e[3] for e in E_)/N,sum(e[0]=="other" for e in E_)/N,sum(e[0]=="hidden" for e in E_)/N))
    m={t:np.mean(v,0) for t,v in res.items()}
    f=lambda ts:np.mean([m[t] for t in ts],0)
    for nm,ts in(("emotion",["ravdess_song"]),("banking",TASKS[1:]),("all4",TASKS)):
        a=f(ts); print(f"{bb:5}{st:5}{nm:8} strict {a[0]:.3f} +spelling {a[1]:.3f} +free words {a[2]:.3f} | misspelt/other {a[3]:.0%} free emotion words {a[4]:.0%}")
print("odd",odd)
