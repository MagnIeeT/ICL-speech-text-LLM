# Was the voting recipe lucky on the test clips? Pick the best recipe on a random half of the clips, score it on the OTHER half. No new inference.
from best_of_both import *
import collections
rng=np.random.default_rng(0); NAMES=[k for k,f in T.items() if f]; W=("right","wrong"); BB=("qwen","af3")
# OK[recipe][(bb,w,t)] = per clip accuracy averaged over repetitions
OK={k:{(bb,w,t):np.mean([vote(ms,t)==G[t] for ms in T[k](bb,N[w])],0) for bb in BB for w in W for t in TASKS} for k in NAMES}
def sc(k,bb,w,ts,ix): return 100*np.mean([OK[k][(bb,w,t)][ix[t]].mean() for t in ts])
A="Sym, 3 prompts"; B="IT, names shown"
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1])):
    for bb in BB:
        pick=collections.Counter(); D=[]; F=[]
        for _ in range(1000):
            a,b={}, {}
            for t in ts:
                p=rng.permutation(len(BT[t])); h=len(p)//2; a[t],b[t]=p[:h],p[h:]
            k=max(NAMES,key=lambda k:sc(k,bb,"right",ts,a)+sc(k,bb,"wrong",ts,a)); pick[k]+=1
            D.append([sc(k,bb,w,ts,a) for w in W]+[sc(k,bb,w,ts,b) for w in W]); F.append([sc(k_,bb,w,ts,b) for k_ in(A,B) for w in W])
        d,f=np.mean(D,0),np.mean(F,0)
        print(f"{nm:8} {bb:5} picked recipe: picking half {d[0]:.0f}/{d[1]:.0f}, OTHER half {d[2]:.0f}/{d[3]:.0f} | on other half {A} {f[0]:.0f}/{f[1]:.0f}, IT {f[2]:.0f}/{f[3]:.0f} | most picked:",[(x,round(c/10)) for x,c in pick.most_common(3)])
# Is voting better than plain Flip (one model, one prompt)? paired bootstrap over clips and seeds
def V(ms): return {t:np.stack([vote(m,t)==G[t] for m in ms]).astype(float) for t in TASKS}
print("\nright/wrong names; difference to 'Flip, names shown' [95% CI, clips and seeds]")
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1])):
    for bb in BB:
        R={(k,w):V(T[k](bb,N[w])) for k in("Flip, names shown","Sym, 3 prompts","Flip, 3 prompts") for w in W}
        m=lambda r,ix,s:100*np.mean([r[t][s][:,ix[t]].mean() for t in ts]); full={t:np.arange(len(BT[t])) for t in ts}; o=[]
        for k in("Flip, names shown","Sym, 3 prompts","Flip, 3 prompts"):
            p=[m(R[k,w],full,[0,1,2]) for w in W]; x=f"{k} {p[0]:.0f}/{p[1]:.0f}"
            if k!="Flip, names shown":
                B_=[]
                for _ in range(1000):
                    ix={t:rng.integers(0,len(BT[t]),len(BT[t])) for t in ts}; s1,s2=rng.integers(0,3,3),rng.integers(0,3,3)
                    B_.append([m(R[k,w],ix,s1)-m(R["Flip, names shown",w],ix,s2) for w in W])
                q=np.percentile(B_,[2.5,97.5],axis=0); x+=" ("+", ".join(f"{p[i]-m(R['Flip, names shown',w],full,[0,1,2]):+.0f} [{q[0,i]:.0f},{q[1,i]:.0f}]" for i,w in enumerate(W))+")"
            o.append(x)
        print(f"{nm:8} {bb:5} | "+" | ".join(o))
