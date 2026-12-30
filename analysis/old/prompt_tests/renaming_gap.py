# decomposition of the renaming gap with bootstrap over clips and seeds
from lib import *
import warnings; warnings.filterwarnings("ignore")
P=table(); rng=np.random.default_rng(0)
BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS}
lev={"strict":lambda e:e[1] if e[0]=="listed" else None,"spell":lambda e:e[1] if e[0].startswith("listed") else e[2],"credit":lambda e:e[2] or e[1]}
A={}
for k,d in P.items():
    for n in("real","sym","gen"):
        for l,f in lev.items():
            for t in TASKS: A[(k,n,l,t)]=np.array([float(x in d[n] and f(d[n][x])==GOLD[x]) for x in BT[t]])
def acc(bb,st,n,l,ts,idx,sd): return np.mean([np.mean([A[((bb,st,s),n,l,t)][idx[t]].mean() for s in sd]) for t in ts])
def boot(fn,ts,B=1000):
    full={t:np.arange(len(BT[t])) for t in TASKS}; p=fn(full,(1,2,3),(1,2,3)); v=[]
    for _ in range(B):
        i={t:rng.integers(0,len(BT[t]),len(BT[t])) for t in ts}; v.append(fn(i,rng.integers(1,4,3),rng.integers(1,4,3)))
    return f"{100*p:+5.1f} [{100*np.percentile(v,2.5):+.1f},{100*np.percentile(v,97.5):+.1f}]"
I3=["skit_s2i","minds14_fr","minds14_ko"]
for bb in("qwen","af3"):
    for nm,ts in(("4 tasks",TASKS),("banking",I3),("emotion",["ravdess_song"])):
        for st in("Sym","Flip"):
            print(f"{bb} {nm:8} {st}-IT:"," | ".join(f"{n} {l} "+boot(lambda i,a,b:acc(bb,st,n,l,ts,i,a)-acc(bb,"IT",n,l,ts,i,b),ts) for n,l in(("real","strict"),("sym","strict"),("sym","spell"),("sym","credit"),("gen","strict"),("gen","credit"))))
print("\nmean accuracy by level")
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        full={t:np.arange(len(BT[t])) for t in TASKS}
        print(bb,st," ".join(f"{n}/{l} {acc(bb,st,n,l,TASKS,full,(1,2,3)):.3f}" for n,l in(("real","strict"),("sym","strict"),("sym","spell"),("sym","credit"),("gen","strict"),("gen","spell"),("gen","credit"))))
