# QWEN conflict (flip inference, 3 seeds, shared shuffles) with the same method as AF3 (a11), plus confidence and seed-paired gaps
from lib import *
from fresh import ck
import math
P=table(); rng=np.random.default_rng(0); L0=T0+"logs_inference/2026-12-29/"
F={"base":["cf_qa_base"],"IT":[f"cf_qa_IT_s{s}" for s in(1,2,3)],"Sym":[f"cf_qa_Sym_s{s}" for s in(1,2,3)],"Flip":[f"cf_qa_Flip_s{s}" for s in(1,2,3)]}
BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; X={}; CF=defaultdict(list); MP={}
def lp(x):
    v=x.get("symbol_log_prob"); return float(v) if v not in(None,"","None") else np.nan
for st,rs in F.items():
    for s,r in enumerate(rs,1):
        txt=open(L0+r+".log",errors="ignore").read(); D=rows("2026-12-29/"+r,"flipped"); run,mode=ck("qwen",st,s)["real"]; A=rows(run,mode)
        for t in TASKS:
            ms_={str(ast.literal_eval(m)) for m in re.findall(r"VAL \[%s\] symbol mapping: (\{.*?\})"%t,txt)}; assert len(ms_)==1,(r,t,len(ms_))
            m={k.lower():v.lower() for k,v in ast.literal_eval(ms_.pop()).items()}; MP[(st,s,t)]=m; idn={k:k for k in LAB[t]}
            miss=sum(x not in D for x in BT[t]); 
            if miss: print("MISSING",r,t,miss)
            v=[]
            for x in BT[t]:
                a=parse(D[x]["raw_prediction"],t,idn)[1] if x in D else None
                g=P[("qwen",st,s)]["gen"].get(x); e=P[("qwen",st,s)]["real"].get(x)
                v.append([bool(e) and e[1]==GOLD[x], bool(g) and g[0].startswith("listed") and (g[2] or g[1])==GOLD[x], bool(g) and (g[2] or g[1])==GOLD[x], a==m[GOLD[x]], a==GOLD[x]])
                if x in D and x in A and a==GOLD[x] and parse(A[x]["raw_prediction"],t,idn)[1]==GOLD[x] and D[x]["raw_prediction"].strip()==A[x]["raw_prediction"].strip():
                    CF[(st,s,"bank" if t!=TASKS[0] else "emo")].append((math.exp(lp(A[x])),math.exp(lp(D[x]))))
            X[(st,s,t)]=np.array(v,float).T
assert all(MP[("IT",s,t)]==MP[("Sym",s,t)]==MP[("Flip",s,t)] for s in(1,2,3) for t in TASKS); print("maps shared across strategies: yes; maps differ across seeds:",[MP[("IT",1,t)]!=MP[("IT",2,t)]!=MP[("IT",3,t)] for t in TASKS])
def f(st,ts,idx,sd): return np.mean([np.mean([X[(st,s,t)][:,idx[t]].mean(1) for s in sd],0) for t in ts],0)
C=["real","lab1 strict","lab1 credited","DEF","NAME"]
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1])):
    print("\n"+nm,C); BB={}
    for st in F:
        sd=(1,) if st=="base" else (1,2,3); full={t:np.arange(len(BT[t])) for t in ts}; p=f(st,ts,full,sd); r2=np.random.default_rng(1)
        B=[]
        for _ in range(2000):
            idx={t:r2.integers(0,len(BT[t]),len(BT[t])) for t in ts}; q=r2.integers(0,3,3); B.append(f(st,ts,idx,(1,) if st=="base" else tuple(1+q)))
        BB[st]=np.array(B); print(f"  {st:5}"," | ".join(f"{100*p[i]:.0f} [{100*np.percentile(BB[st][:,i],2.5):.0f},{100*np.percentile(BB[st][:,i],97.5):.0f}]" for i in range(5)),"| per seed DEF/NAME"," ".join("%.0f/%.0f"%tuple(100*f(st,ts,full,(s,))[3:]) for s in sd))
    for a,b in(("Sym","IT"),("Flip","IT"),("Flip","Sym")):
        d=BB[a]-BB[b]; full={t:np.arange(len(BT[t])) for t in ts}; p=f(a,ts,full,(1,2,3))-f(b,ts,full,(1,2,3)); print(f"  {a}-{b}"," | ".join(f"{C[i]} {100*p[i]:+.0f} [{100*np.percentile(d[:,i],2.5):.0f},{100*np.percentile(d[:,i],97.5):.0f}]" for i in range(5)))
print("\nper task DEF/NAME"); 
for st in F: print("  ",st," ".join(f"{t[:4]+t[-2:]} "+"%.0f/%.0f"%tuple(100*np.mean([X[(st,s,t)].mean(1)[3:] for s in((1,) if st=='base' else (1,2,3))],0)) for t in TASKS))
print("\nclips right with BOTH real names and label1..N: DEF/NAME in conflict (banking)")
for st in F:
    o=[]
    for t in TASKS[1:]:
        A=np.concatenate([X[(st,s,t)] for s in((1,) if st=="base" else (1,2,3))],1); k=(A[0]>0)&(A[2]>0); o.append(f"{t} n={k.sum()} {A[3][k].mean():.0%}/{A[4][k].mean():.0%}")
    print("  ",st,"; ".join(o))
print("\nsame name answered with matching vs wrong definitions: probability before -> in conflict")
for k,v in CF.items():
    v=np.array(v); 
    if len(v)>=10: print("  ",k,"n=%d  %.2f -> %.2f  lower on %.0f%%  nan %.2f"%(len(v),np.nanmean(v[:,0]),np.nanmean(v[:,1]),100*np.mean(v[:,1]<v[:,0]),np.isnan(v).mean()))
