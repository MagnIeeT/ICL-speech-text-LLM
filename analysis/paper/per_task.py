# every main number per task, both models: real, symbols, label1..N (credited), wrong-name test DEF / NAME
from lib import *
from fresh import AF3_FLIPPED
import itertools
P=table(); BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}; X={}; C=["real","sym","lab1","DEF","NAME"]
def maps(bb,st,s,run):
    if bb=="af3": return {t:v[0] for t,v in logmap(run,0).items()}
    txt=open(T0+f"logs_inference/2026-12-29/{run.split('/')[1]}.log",errors="ignore").read()
    return {t:ast.literal_eval(m) for t,m in re.findall(r"VAL \[(\w+)\] symbol mapping: (\{.*?\})",txt)}
for bb in("qwen","af3"):
    for st in("base","IT","Sym","Flip"):
        for s in((1,) if st=="base" else (1,2,3)):
            run=AF3_FLIPPED[(st,s)] if bb=="af3" else "2026-12-29/cf_qa_"+("base" if st=="base" else f"{st}_s{s}")
            D=rows(run,"flipped"); L=maps(bb,st,s,run); Q=P[(bb,st,s)]
            for t in TASKS:
                m={k.lower():v.lower() for k,v in L[t].items()}; idn={k:k for k in LAB[t]}; v=[]
                for x in BT[t]:
                    a=parse(D[x]["raw_prediction"],t,idn)[1] if x in D else None
                    ok=lambda n:(lambda e:bool(e) and (e[2] or e[1])==GOLD[x])(Q[n].get(x))
                    v.append([ok("real"),ok("sym"),ok("gen"),a==m[GOLD[x]],a==GOLD[x]])
                X[(bb,st,s,t)]=np.array(v,float).T*100
sd=lambda st:(1,) if st=="base" else (1,2,3)
def boot(bb,st,t,n=1000):
    r=np.random.default_rng(1); N=len(BT[t]); A=np.stack([X[(bb,st,s,t)] for s in sd(st)]); o=np.empty((n,5))
    for i in range(n): o[i]=A[r.integers(0,len(A),len(A))][:,:,r.integers(0,N,N)].mean((0,2))
    return o
if __name__=="__main__":
    for t in TASKS:
        print(f"\n== {t} ({len(BT[t])} clips, {len(LAB[t])} classes)")
        for bb in("qwen","af3"):
            B={}
            for st in("base","IT","Sym","Flip"):
                m=np.mean([X[(bb,st,s,t)].mean(1) for s in sd(st)],0); B[st]=boot(bb,st,t)
                print(f"  {bb:5}{st:5}"," ".join(f"{c} {v:3.0f}" for c,v in zip(C,m)),"| seeds DEF/NAME"," ".join("%.0f/%.0f"%tuple(X[(bb,st,s,t)].mean(1)[3:]) for s in sd(st)))
            for a,b in(("Sym","IT"),("Flip","IT")):
                d=B[a]-B[b]; p=np.mean([X[(bb,a,s,t)].mean(1)-X[(bb,b,s,t)].mean(1) for s in(1,2,3)],0); print(f"       {a}-{b}: "," ".join(f"{c} {p[i]:+.0f} [{np.percentile(d[:,i],2.5):.0f},{np.percentile(d[:,i],97.5):.0f}]" for i,c in enumerate(C)))
    print("\nper class, share of name among (name+definition) answers, IT, seeds pooled, n>=8: Qwen vs AF3")
    for t in TASKS:
        g=np.array([GOLD[x] for x in BT[t]]); o=[]
        for c in LAB[t]:
            v=[]
            for bb in("qwen","af3"):
                A=np.concatenate([X[(bb,"IT",s,t)][3:][:,g==c] for s in(1,2,3)],1).sum(1)/100; v.append(A[1]/A.sum() if A.sum()>=8 else np.nan)
            o.append((c,*v))
        k=[x for x in o if not np.isnan(x[1]+x[2])]; r=np.corrcoef([x[1] for x in k],[x[2] for x in k])[0,1] if len(k)>3 else np.nan
        print("  ",t,f"corr {r:.2f} over {len(k)} classes:","; ".join(f"{c} {a:.2f}/{b:.2f}" for c,a,b in sorted(k,key=lambda z:-z[1])))
