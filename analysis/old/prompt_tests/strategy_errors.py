# User hypothesis: does each strategy have its OWN selection bias? class over-picking profile, + shared wrong answers
from lib import *
import itertools,random
P=table(); random.seed(1)
def cls(e): return e[2] or e[1]
def prof(k,n,t):
    ks=[x for x in KEEP if x[0]==t and x in P[k][n] and cls(P[k][n][x])]
    p=Counter(cls(P[k][n][x]) for x in ks); g=Counter(GOLD[x] for x in ks); N=len(ks)
    return np.array([(p[c]-g[c])/N for c in LAB[t]])
def errsame(a,b,n,t,m=None):
    """both wrong: share giving the same wrong class"""
    s=w=0
    for x in KEEP:
        if x[0]!=t: continue
        u,v=P[a][n].get(x),P[b][m or n].get(x)
        if not u or not v: continue
        u,v=cls(u),cls(v)
        if u and v and u!=GOLD[x] and v!=GOLD[x]: w+=1; s+=u==v
    return s/w if w>=10 else np.nan
corr=lambda a,b: np.corrcoef(a,b)[0,1] if a.std()>0 and b.std()>0 else np.nan
for bb in("qwen","af3"):
    sts=["IT","Sym","Flip"]+(["DefCheck"] if bb=="qwen" else [])
    for n in("real","sym","gen"):
        for name,f in(("over-pick profile corr",lambda a,b,t:corr(prof(a,n,t),prof(b,n,t))),("same wrong answer",lambda a,b,t:errsame(a,b,n,t))):
            K=[(bb,s,i) for s in sts for i in(1,2,3)]
            M_={}
            for t in TASKS:
                for a,b in itertools.combinations(K,2): M_[(a,b,t)]=f(a,b,t)
            def stat(lab):
                w=[v for (a,b,t),v in M_.items() if lab[a]==lab[b]]; x=[v for (a,b,t),v in M_.items() if lab[a]!=lab[b]]
                return np.nanmean(w)-np.nanmean(x),np.nanmean(w),np.nanmean(x)
            lab={k:k[1] for k in K}; o=stat(lab); c=0; N=400
            for _ in range(N):
                v=[k[1] for k in K]; random.shuffle(v); c+=stat(dict(zip(K,v)))[0]>=o[0]
            per=" ".join(f"{t[:4]+t[-2:]} {np.nanmean([M_[(a,b,t)] for a,b in itertools.combinations(K,2) if a[1]==b[1]]):.2f}/{np.nanmean([M_[(a,b,t)] for a,b in itertools.combinations(K,2) if a[1]!=b[1]]):.2f}" for t in TASKS)
            print(f"{bb} {n:4} {name:24} within {o[1]:.2f} across {o[2]:.2f} diff {o[0]:+.2f} p={(c+1)/(N+1):.3f} | {per}")
# similarity to pre-trained errors under real names
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip","DefCheck","Mixed"):
        ks=[k for k in P if k[0]==bb and k[1]==st]
        if ks: print(bb,st,"same wrong answer as pre-trained (real):",[f"{np.nanmean([errsame(k,(bb,'base',1),'real',t) for k in ks]):.2f}" for t in TASKS])
