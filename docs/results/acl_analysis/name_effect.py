# Selection bias: does the class picked change with the name, beyond seeds and beyond symbols vs label1..N ?
from lib import *
import itertools
P=table()
def cls(e): return e[2] or e[1]      # best-effort class (listed, misspelling rescued, hidden name, definition)
def cl_strict(e): return e[1] if e[0].startswith("listed") else e[2]
def dis(A,B,ks,f):
    p=[(f(A[k]),f(B[k])) for k in ks if k in A and k in B]; p=[(a,b) for a,b in p if a and b]
    return (sum(a!=b for a,b in p)/len(p),len(p)) if len(p)>=30 else (float("nan"),len(p))
print("disagreement in chosen class (off-list handled): R-S, R-G, S-G within a checkpoint; seed-seed under R,S,G")
for bb in("qwen","af3"):
  for st in("base","IT","Sym","Flip","DefCheck","Mixed"):
    ck_=[k for k in P if k[0]==bb and k[1]==st]
    if not ck_: continue
    for t in TASKS+["ALL"]:
        ks=[k for k in KEEP if t in("ALL",k[0])]
        if t=="ALL":
            def D(A,B): return float(np.nanmean([dis(A,B,[k for k in ks if k[0]==u],cls)[0] for u in TASKS]))
        else:
            def D(A,B): return dis(A,B,ks,cls)[0]
        w=[np.nanmean([D(P[k][a],P[k][b]) for k in ck_]) for a,b in(("real","sym"),("real","gen"),("sym","gen"))]
        sd=[np.nanmean([D(P[a][n],P[b][n]) for a,b in itertools.combinations(ck_,2)]) if len(ck_)>1 else float("nan") for n in("real","sym","gen")]
        print(f"{bb:5}{st:9}{t:13} R-S {w[0]:.0%} R-G {w[1]:.0%} S-G {w[2]:.0%}  name effect {100*((w[0]+w[1])/2-w[2]):+.0f} | seeds R {sd[0]:.0%} S {sd[1]:.0%} G {sd[2]:.0%}")
