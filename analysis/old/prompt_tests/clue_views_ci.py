# 95% ranges (clips and seeds) for the main combining rules, average of the four unseen tasks, names right / wrong
from clue_views import *
import sys
rng=np.random.default_rng(0); BB=[sys.argv[1]] if len(sys.argv)>1 else ["qwen","af3"]
three=SETS["both+sym+gen"]; four=SETS["name+sym+gen+both"]
def one(st): return lambda bb,s,w,t:view(bb,st,s,w,"both",t)==G[t]
F={"IT, normal prompt":one("IT"),"Flip, normal prompt":one("Flip"),"Sym, normal prompt":one("Sym"),"Sym vote 3":lambda bb,s,w,t:pred(bb,"Sym",s,w,t,three,"vote"),"Sym DS 3":lambda bb,s,w,t:pred(bb,"Sym",s,w,t,three,"DS"),"Sym DS 4":lambda bb,s,w,t:pred(bb,"Sym",s,w,t,four,"DS"),"Flip DS 3":lambda bb,s,w,t:pred(bb,"Flip",s,w,t,three,"DS")}
for bb in BB:
    R={k:{(w,t):np.stack([f(bb,s,w,t) for s in SDS]).astype(float) for w in("right","wrong") for t in TASKS} for k,f in F.items()}
    def cmp(a,b,w):
        full=100*np.mean([R[a][w,t].mean()-R[b][w,t].mean() for t in TASKS]); o=[]
        for _ in range(1000):
            ix={t:rng.integers(0,len(BT[t]),len(BT[t])) for t in TASKS}; s1=rng.integers(0,3,3); s2=s1 if a.split()[0].strip(",")==b.split()[0].strip(",") else rng.integers(0,3,3)
            o.append(100*np.mean([R[a][w,t][s1][:,ix[t]].mean()-R[b][w,t][s2][:,ix[t]].mean() for t in TASKS]))
        return "%+.1f [%.1f, %.1f]"%(full,*np.percentile(o,[2.5,97.5]))
    for a,b in(("Sym DS 3","IT, normal prompt"),("Sym vote 3","IT, normal prompt"),("Sym DS 4","IT, normal prompt"),("Sym DS 3","Sym, normal prompt"),("Sym DS 3","Flip, normal prompt"),("Sym DS 3","Sym vote 3"),("Flip DS 3","IT, normal prompt"),("Flip, normal prompt","IT, normal prompt"),("Sym DS 4","Sym DS 3")):
        print(f"{bb:5}{a:20} minus {b:20} right {cmp(a,b,'right')}   wrong {cmp(a,b,'wrong')}")
