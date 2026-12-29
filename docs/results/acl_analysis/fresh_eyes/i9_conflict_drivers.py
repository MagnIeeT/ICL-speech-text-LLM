# what decides name vs definition under conflict?
from common2 import *
def nm(k,x): return (D[k+("flip",)].get(x) or {}).get("name")
def share(N,Dd): return N/(N+Dd) if N+Dd>=5 else np.nan
print("(a) base vs IT: N/(N+D)")
for bb in("qwen","af3"):
    for t in TASKS:
        o=[]
        for st in("base","IT"):
            for s in sd(st):
                k=(bb,st,s); p=perm(*k,t); f=[(nm(k,x),GOLD[x]) for x in CL[t]]; N=sum(a==g for a,g in f); d=sum(a==p[g] for a,g in f); o.append(f"{st}{s} {share(N,d):.2f} ({N}/{d})")
        print("  ",bb,SH[t]," ".join(o))
print("(b) answers that were WRONG vs RIGHT under real names: does the same answer follow the name or the definition?  name%/def%")
for t in TASKS:
    for bb in("qwen","af3"):
        for st in ST:
            o=[]
            for s in sd(st):
                k=(bb,st,s); p=perm(*k,t)
                for w in(True,False):
                    X=[x for x in CL[t] if cls(k+("real",),x) and (cls(k+("real",),x)==GOLD[x])==w]
                    o.append(f"{'R' if w else 'W'}{len(X)}:%.0f/%.0f"%(100*np.mean([nm(k,x)==cls(k+('real',),x) for x in X]),100*np.mean([nm(k,x)==p[cls(k+('real',),x)] for x in X])) if len(X)>=8 else "-")
            print("  ",SH[t],bb,st," ".join(o))
print("(c) position: when the gold NAME is listed earlier than the gold DEFINITION vs later: N/(N+D), IT and Sym, class x run cells averaged")
for bb in("qwen","af3"):
    for st in("base","IT","Sym"):
        for t in TASKS:
            E,Lt=[],[]
            for s in sd(st):
                k=(bb,st,s); p=perm(*k,t); inv={b:a for a,b in p.items()}
                for c in LAB[t]:
                    f=[nm(k,x) for x in CL[t] if GOLD[x]==c]; v=share(sum(a==c for a in f),sum(a==p[c] for a in f))
                    if not np.isnan(v): (E if LAB[t].index(inv[c])<LAB[t].index(c) else Lt).append(v)
            print("  ",bb,st,SH[t],f"name earlier {np.mean(E):.2f} (n{len(E)}) later {np.mean(Lt):.2f} (n{len(Lt)})")
print("(d) all-or-nothing by class? share of variance of name-vs-definition between class cells, and % cells >90% one way; seed runs")
for bb in("qwen","af3"):
    for st in("base","IT","Sym"):
        t="skit_s2i"; o=[]
        for s in sd(st):
            k=(bb,st,s); p=perm(*k,t); cells=[]
            for c in LAB[t]:
                f=[nm(k,x) for x in CL[t] if GOLD[x]==c]; y=[1]*sum(a==c for a in f)+[0]*sum(a==p[c] for a in f)
                if len(y)>=20: cells.append(y)
            al=np.concatenate(cells); mu=al.mean(); bt=sum(len(y)*(np.mean(y)-mu)**2 for y in cells)/((al-mu)**2).sum()
            o.append(f"between {bt:.2f} extreme {np.mean([np.mean(y)>.9 or np.mean(y)<.1 for y in cells]):.2f} "+",".join(f"{np.mean(y):.1f}" for y in cells))
        print("  ",bb,st," || ".join(o))
