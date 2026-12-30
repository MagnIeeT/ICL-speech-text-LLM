# Correct names. Is "half the definitions is worse than none" (Flip) carried by a few classes or one task? Half minus none (names only), points.
# Compared with the IT minus Sym gap on the normal prompt, which we know is carried by two classes.
from missing_definition import *
def acc(bb,st,s,v,t): return (MD[bb,st,s,"both",t]==G[t] if v=="half" else view(bb,st,s,"right",v,t)==G[t]).astype(float)
def report(nm,bb,f):
    D={t:np.mean([100*f(s,t) for s in SDS],0) for t in TASKS}          # per clip, mean over seeds
    tot=np.mean([D[t].mean() for t in TASKS]); con=[]; per=[]
    for t in TASKS:
        for c,n in enumerate(LAB[t]):
            m=G[t]==c
            if m.sum()>=3: con.append(((D[t]*m).mean()/4,f"{t[:4]+t[-2:]}:{n}")); per.append((t,D[t][m].mean()))
    con.sort(key=lambda x:x[0]*np.sign(tot)); con=con[::-1]; p=np.array([x[1] for x in per])*np.sign(tot); T=np.array([x[0] for x in per]); k=np.array([x[0] for x in con])
    sd=np.std([np.mean([100*f(s,t).mean() for t in TASKS]) for s in SDS],ddof=1)
    print(f"{bb:5}{nm:22} total {tot:+6.1f} ± {sd:.1f} | tasks "+" ".join(f"{D[t].mean():+.0f}" for t in TASKS)+f" | classes same direction by 5+: {(p>5).sum()}, opposite by 5+: {(p<-5).sum()}, of {len(p)} | without the 2 biggest classes {tot-k[:2].sum():+.1f}, 5 biggest {tot-k[:5].sum():+.1f} | top: "+", ".join(f"{n} {x:+.1f}" for x,n in con[:3]))
    print("        per task classes down/up:",{t[:4]+t[-2:]:(int((p[T==t]>5).sum()),int((p[T==t]<-5).sum()),int((T==t).sum())) for t in TASKS})
for bb in bbs:
    for st in("Flip","Sym","IT"): report(st+" half - none",bb,lambda s,t:acc(bb,st,s,"half",t)-acc(bb,st,s,"name",t))
    report("IT - Flip, half",bb,lambda s,t:acc(bb,"IT",s,"half",t)-acc(bb,"Flip",s,"half",t))
    report("IT - Flip, normal",bb,lambda s,t:acc(bb,"IT",s,"both",t)-acc(bb,"Flip",s,"both",t))
    report("IT - Sym, normal",bb,lambda s,t:acc(bb,"IT",s,"both",t)-acc(bb,"Sym",s,"both",t))
    report("IT - Sym, half",bb,lambda s,t:acc(bb,"IT",s,"half",t)-acc(bb,"Sym",s,"half",t))
