# Each checkpoint on each prompt, one scoring for all: answer matched to the closest listed label. Also share of answers in the list.
import contextlib,io,re
with contextlib.redirect_stdout(io.StringIO()): from main_f1 import *
c0=lambda z:re.sub(r"[^a-z0-9]","",str(z).lower())
def close(raw,sh):
    r=c0(raw.split(":")[0]); return min((ed(r,c0(v))/max(len(r),len(c0(v)),1),c) for c,v in sh.items())[1]
for bb in bbs:
    for v,nm in(("real","regular"),("sym","symbols"),("gen","label1..N")):
        for st in("IT","Sym","Flip"):
            A=[];L=[]
            for s in SDS:
                q=P[(bb,st,s)][v]
                A.append([100*np.mean([x in q and (q[x][1] if q[x][0]=="listed" else close(q[x][3],shown(v,t)))==GOLD[x] for x in BT[t]]) for t in TASKS])
                L.append([100*np.mean([x in q and q[x][0]=="listed" for x in BT[t]]) for t in TASKS])
            m=np.array(A).mean(1); print(f"{bb:4} {nm:10} {st:4} {m.mean():.1f} ± {m.std(ddof=1):.1f} | tasks "+" ".join(f"{z:.0f}" for z in np.mean(A,0))+f" | in list {np.mean(L):.1f}%")

# right/wrong per clip, closest-label scoring
def ok(bb,st,s,v,t):
    q=P[(bb,st,s)][v]; return np.array([x in q and (q[x][1] if q[x][0]=="listed" else close(q[x][3],shown(v,t)))==GOLD[x] for x in BT[t]])
OK={(bb,st,s,v,t):ok(bb,st,s,v,t) for bb in bbs for st in("IT","Sym","Flip") for s in SDS for v in("real","sym","gen") for t in TASKS}
rng=np.random.default_rng(0)
print("\nCase 2 per task, regular prompt: IT minus Sym / Flip, 95% range over clips and runs | each run")
for bb in bbs:
    for st in("Sym","Flip"):
        for t in TASKS:
            D=np.stack([OK[bb,"IT",s,"real",t].astype(float)-OK[bb,st,s,"real",t] for s in SDS])*100; n=D.shape[1]
            b=[D[rng.integers(0,3,3)][:,rng.integers(0,n,n)].mean() for _ in range(2000)]
            print(f"  {bb:4} {st:4} {t:12} n={n:4} {D.mean():+.1f} [{np.percentile(b,2.5):+.1f}, {np.percentile(b,97.5):+.1f}] | "+" ".join(f"{z:+.1f}" for z in D.mean(1)))
print("\nBest of two prompts, one checkpoint (uses correct answers). control: same prompt, two runs of the same strategy")
for bb in bbs:
    for st in("IT","Sym","Flip"):
        for v in("sym","gen"):
            f=lambda g_:100*np.mean([[g_(s,t).mean() for t in TASKS] for s in SDS],0)
            a=f(lambda s,t:OK[bb,st,s,"real",t]); b=f(lambda s,t:OK[bb,st,s,v,t]); o=f(lambda s,t:OK[bb,st,s,"real",t]|OK[bb,st,s,v,t])
            best="real" if a.mean()>=b.mean() else v; c=f(lambda s,t:OK[bb,st,s,best,t]|OK[bb,st,s%3+1,best,t])
            print(f"  {bb:4} {st:4} regular {a.mean():.1f} {v} {b.mean():.1f} best of both {o.mean():.1f} | control {c.mean():.1f} | per task best "+" ".join(f"{z:.0f}" for z in o)+f" | only regular right {np.mean(o-b):.1f}, only {v} right {np.mean(o-a):.1f}")
