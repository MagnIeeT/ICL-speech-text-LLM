# names-only runs (metrics/2026-12-29/no_*): real names, definitions removed. Per task, both models, 3 seeds.
from per_task import *
import os
S1={"qwen":"qa","af3":"af"}; Z={}
for bb in S1:
    for st in("base","IT","Sym","Flip"):
        for s in sd(st):
            n=f"no_{S1[bb]}_"+("base" if st=="base" else f"{st}_s{s}")
            if not glob.glob(M+f"2026-12-29/{n}/*_p.json"): print("not finished:",n); continue
            D=rows("2026-12-29/"+n,"original")
            for t in TASKS: Z[(bb,st,s,t)]=np.array([x in D and parse(D[x]["raw_prediction"],t,{k:k for k in LAB[t]})[1]==GOLD[x] for x in BT[t]],float)*100
def V(bb,st,s,t): return np.vstack([X[(bb,st,s,t)][[0,2,3,4]],Z[(bb,st,s,t)]])   # both, definitions only (label1), DEF, NAME, names only
def bt(bb,st,ts,n=1000):
    r=np.random.default_rng(1); o=np.zeros((n,5))
    A={t:np.stack([V(bb,st,s,t) for s in sd(st)]) for t in ts}; k=len(sd(st))
    for i in range(n):
        q=r.integers(0,k,k); o[i]=np.mean([A[t][q][:,:,r.integers(0,A[t].shape[2],A[t].shape[2])].mean((0,2)) for t in ts],0)
    return o
G={"banking":TASKS[1:],**{t:[t] for t in TASKS}}
for nm,ts in G.items():
    print(f"\n== {nm}: names+definitions | names only | definitions only (label1..N) | loss when definitions are removed [95% CI]")
    for bb in S1:
        B={}
        for st in("base","IT","Sym","Flip"):
            if not all((bb,st,s,t) in Z for s in sd(st) for t in ts): continue
            m=np.mean([[V(bb,st,s,t).mean(1) for s in sd(st)] for t in ts],(0,1)); b=B[st]=bt(bb,st,ts); L=b[:,0]-b[:,4]
            print(f"  {bb:5}{st:5} {m[0]:3.0f} | {m[4]:3.0f} [{np.percentile(b[:,4],2.5):.0f},{np.percentile(b[:,4],97.5):.0f}] | {m[1]:3.0f} | {m[0]-m[4]:+.0f} [{np.percentile(L,2.5):.0f},{np.percentile(L,97.5):.0f}] | names-only seeds",[round(float(np.mean([Z[(bb,st,s,t)].mean() for t in ts]))) for s in sd(st)])
        for a,b in(("Sym","IT"),("Flip","IT"),("Flip","Sym")):
            if a in B and b in B: d=B[a][:,4]-B[b][:,4]; print(f"       names only {a}-{b}: {d.mean():+.0f} [{np.percentile(d,2.5):.0f},{np.percentile(d,97.5):.0f}]")
print("\nwrong-name test on clips the SAME checkpoint got right from the name alone (DEF/NAME)")
for bb in S1:
    for st in("base","IT","Sym","Flip"):
        o=[]
        for t in TASKS:
            v=[(X[(bb,st,s,t)][3:][:,Z[(bb,st,s,t)]>0]).T for s in sd(st) if (bb,st,s,t) in Z]
            if v: v=np.concatenate(v); o.append(f"{t[:4]+t[-2:]} {v[:,0].mean():.0f}/{v[:,1].mean():.0f} n={len(v)}")
        if o: print(f"  {bb:5}{st:5}","; ".join(o))
print("\nper class: does a name that works alone pull harder in the wrong-name test? corr(names-only recall, name share), IT and Sym")
for bb in S1:
    for st in("IT","Sym"):
        for t in TASKS:
            g=np.array([GOLD[x] for x in BT[t]]); a=[];b=[]
            if not all((bb,st,s,t) in Z for s in(1,2,3)): continue
            for c in LAB[t]:
                A=np.concatenate([X[(bb,st,s,t)][3:][:,g==c] for s in(1,2,3)],1).sum(1)/100
                if A.sum()>=8: a.append(np.mean([Z[(bb,st,s,t)][g==c].mean() for s in(1,2,3)])); b.append(A[0+1]/A.sum())
            if len(a)>4: print(f"  {bb} {st} {t} r={np.corrcoef(a,b)[0,1]:.2f} n={len(a)}")
