# stress tests of the fingerprint
from lib import *
import itertools,random,warnings; warnings.filterwarnings("ignore")
P=table(); rng=random.Random(2)
cls=lambda e:e[2] or e[1]
def V(k,n,strict=False):
    return {x:(e[1] if e[0].startswith("listed") else None) if strict else cls(e) for x,e in P[k][n].items()}
C={(k,n,s):V(k,n,s) for k in P for n in P[k] for s in(False,True)}
def errsame(a,b,ks):
    s=w=0
    for x in ks:
        u,v=a.get(x),b.get(x)
        if u and v and u!=GOLD[x] and v!=GOLD[x]: w+=1; s+=u==v
    return s/w if w>=10 else np.nan
BT={t:[x for x in KEEP if x[0]==t] for t in TASKS}
def E(a,na,b,nb,strict=False): return np.nanmean([errsame(C[(a,na,strict)],C[(b,nb,strict)],BT[t]) for t in TASKS])
ST=["IT","Sym","Flip"]
print("1. strict listed-only answers: within vs across")
for bb in("qwen","af3"):
    for n in("real","gen"):
        K=[(bb,s,i) for s in ST for i in(1,2,3)]
        w=[E(a,n,b,n,True) for a,b in itertools.combinations(K,2) if a[1]==b[1]]; x=[E(a,n,b,n,True) for a,b in itertools.combinations(K,2) if a[1]!=b[1]]
        print("  ",bb,n,f"{np.nanmean(w):.2f} vs {np.nanmean(x):.2f}")
print("2. does it survive renaming? same strategy, other seed, OTHER naming vs other strategy, SAME naming / other naming")
for bb in("qwen","af3"):
    K=[(bb,s,i) for s in ST for i in(1,2,3)]
    for n,m in(("real","gen"),("real","sym"),("sym","gen")):
        A=[E(a,n,b,m) for a in K for b in K if a[1]==b[1] and a!=b]; B=[E(a,n,b,m) for a in K for b in K if a[1]!=b[1]]; D=[E(a,z,b,z) for a,b in itertools.combinations(K,2) if a[1]!=b[1] for z in(n,m)]
        S0=[E(a,n,a,m) for a in K]
        print("  ",bb,n,m,f"same ckpt {np.nanmean(S0):.2f} | same strat other seed {np.nanmean(A):.2f} | other strat {np.nanmean(B):.2f} | other strat same naming {np.nanmean(D):.2f}")
print("3. across backbones: qwen X vs af3 Y, same wrong answer (rows qwen strat, cols af3)")
for n in("real","gen"):
    for a in ST: print("  ",n,a," ".join(f"{b}:{np.nanmean([E(('qwen',a,i),n,('af3',b,j),n) for i in(1,2,3) for j in(1,2,3)]):.2f}" for b in ST))
print("4. guess strategy of a held-out checkpoint from its errors (nearest neighbour)")
for bb in("qwen","af3"):
    for n in("real","sym","gen"):
        K=[(bb,s,i) for s in ST+(["DefCheck"] if bb=="qwen" else []) for i in(1,2,3)]; ok=0; bad=[]
        for a in K:
            sc={s:np.nanmean([E(a,n,b,n) for b in K if b!=a and b[1]==s]) for s in {k[1] for k in K}}; p=max(sc,key=sc.get); ok+=p==a[1]
            if p!=a[1]: bad.append((a[1:],p))
        print("  ",bb,n,f"{ok}/{len(K)}",bad)
