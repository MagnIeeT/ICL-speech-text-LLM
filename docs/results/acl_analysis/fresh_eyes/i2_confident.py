# confidence (Qwen): answer log prob by naming, right/wrong; conflict: N vs D answers; AUROC
from common2 import *
lp=lambda e: float(e["lp"]) if e and e["lp"] is not None else np.nan
def auc(p,n):
    p=np.array(p);n=np.array(n); p=p[~np.isnan(p)];n=n[~np.isnan(n)]
    if len(p)<5 or len(n)<5: return np.nan
    a=np.concatenate([p,n]); r=np.empty(len(a)); o=a.argsort(); r[o]=np.arange(1,len(a)+1)
    u,inv=np.unique(a,return_inverse=True); rr=np.bincount(inv,r)/np.bincount(inv); r=rr[inv]
    return (r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n))
for t in TASKS:
    print("==",SH[t],"median prob of answer: real sym gen flip | flip answers N, D, other | AUROC(right>wrong) real sym gen | AUROC flip vs real")
    for st in ST:
        for s in sd(st):
            k=("qwen",st,s); o=[]
            V={n:[lp(D[k+(n,)].get(x)) for x in CL[t]] for n in("real","sym","gen","flip")}
            med=lambda v: np.nanmedian(np.exp(np.array(v,float))) if len(v) else np.nan
            p=perm(*k,t); F=[(D[k+("flip",)].get(x) or {}).get("name") for x in CL[t]]
            N=[v for v,a,x in zip(V["flip"],F,CL[t]) if a==GOLD[x]]; Dd=[v for v,a,x in zip(V["flip"],F,CL[t]) if a==p[GOLD[x]]]; O=[v for v,a,x in zip(V["flip"],F,CL[t]) if a not in(GOLD[x],p[GOLD[x]])]
            au=[auc([v for v,x in zip(V[n],CL[t]) if cls(k+(n,),x)==GOLD[x]],[v for v,x in zip(V[n],CL[t]) if cls(k+(n,),x)!=GOLD[x]]) for n in("real","sym","gen")]
            print(f"{st:5}{s}"," ".join(f"{med(V[n]):.2f}" for n in V),"|"," ".join(f"{med(v):.2f}({len(v)})" for v in(N,Dd,O)),"|"," ".join(f"{a:.2f}" for a in au),"|",f"{auc(V['real'],V['flip']):.2f}",f"N>D {auc(N,Dd):.2f}")
