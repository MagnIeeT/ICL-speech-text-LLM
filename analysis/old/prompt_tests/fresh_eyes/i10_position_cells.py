# conflict cells (class x run): is the cue listed LATER favoured? class fixed effects; permutation test shuffling whole runs' name maps is approximated by within-class label shuffles
from common2 import *
rng=np.random.default_rng(0)
def cells(bb,st,tasks):
    R=[]
    for t in tasks:
        L=LAB[t]
        for s in sd(st):
            k=(bb,st,s); p=perm(*k,t); inv={b:a for a,b in p.items()}; F=D[k+("flip",)]
            for c in L:
                f=[(F.get(x) or {}).get("name") for x in CL[t] if GOLD[x]==c]; N=sum(a==c for a in f); d=sum(a==p[c] for a in f)
                i,j=L.index(inv[c]),L.index(c) # i: line carrying the gold name; j: line carrying the gold definition
                if N+d>=3: R.append(dict(t=t,c=c,s=s,y=N/(N+d),n=N/len(f),d=d/len(f),later=float(i>j),dist=(i-j)/(len(L)-1),i=i/(len(L)-1),j=j/(len(L)-1),bb=bb))
    return R
def within(R,key,feat):
    """OLS slope of y on feat after removing class means; p by shuffling feat within class"""
    G=defaultdict(list)
    for i,r in enumerate(R): G[(r["bb"],r["t"],r["c"])].append(i)
    G=[np.array(g) for g in G.values() if len(g)>1]; idx=np.concatenate(G); Y=np.array([r[key] for r in R],float); X=np.array([r[feat] for r in R],float)
    dm=lambda v: np.concatenate([v[g]-v[g].mean() for g in G])
    y,x=dm(Y),dm(X); xx=max(1e-9,(x*x).sum()); b0=(x*y).sum()/xx
    B=1500; grp=np.concatenate([[i]*len(g) for i,g in enumerate(G)]); o=np.argsort(grp+rng.random((B,len(grp))),1); z=(x[o]*y).sum(1)/xx
    return b0,(1+np.sum(np.abs(z)>=abs(b0)-1e-12))/(B+1),len(y)
INT=["skit_s2i","minds14_fr","minds14_ko"]
if __name__=="__main__":
    for st in("IT","Sym","Flip"):
        for bb in(("qwen",),("af3",),("qwen","af3")):
            for T in(["skit_s2i"],["minds14_fr"],["minds14_ko"],INT,["ravdess_song"]):
                R=sum((cells(b,st,T) for b in bb),[]); 
                raw=(np.mean([r["y"] for r in R if r["later"]]),np.mean([r["y"] for r in R if not r["later"]]))
                print(st,"+".join(bb),"+".join(SH[t] for t in T),f"raw later {raw[0]:.2f} earlier {raw[1]:.2f} | class-FE: later b=%+.2f p=%.3f n=%d"%within(R,"y","later"),"| dist b=%+.2f p=%.3f"%within(R,"y","dist")[:2],"| N-rate b=%+.2f p=%.3f"%within(R,"n","dist")[:2],"| D-rate b=%+.2f p=%.3f"%within(R,"d","dist")[:2])
