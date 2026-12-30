# When two models agree, is the answer right? IT+Flip against controls: same strategy with another seed (IT+IT, Flip+Flip). Normal prompts, no new inference.
from clue_views import *
PR0=[(1,2),(2,3),(3,1)]; rng=np.random.default_rng(0)
for bb in("qwen","af3"):
    for w in("right","wrong"):
        print(f"\n== {bb}, names {w}: agree % / shared answer right % [95% CI] | right when they do NOT agree: first model / second model")
        for a,b in(("IT","Flip"),("IT","IT"),("Flip","Flip"),("IT","Sym")):
            o=[]; PR=PR0 if a==b else [(1,1),(2,2),(3,3)]
            if w=="wrong" and (a==b or bb=="af3"): print(f"  {a}+{b}: not valid, the two runs saw different swapped names"); continue
            for t in TASKS:
                x=np.stack([view(bb,a,i,w,"both",t) for i,_ in PR]); y=np.stack([view(bb,b,j,w,"both",t) for _,j in PR]); m=(x==y)&(x>=0); c=x==G[t]; d=y==G[t]; B=[]
                for _ in range(400):
                    k=rng.integers(0,m.shape[1],m.shape[1]); s=rng.integers(0,3,3); q=m[s][:,k]; B.append(c[s][:,k][q].mean() if q.any() else np.nan)
                o.append(f"{t[:4]+t[-2:]} {100*m.mean():3.0f} / {100*c[m].mean():3.0f} [{100*np.nanpercentile(B,2.5):.0f},{100*np.nanpercentile(B,97.5):.0f}] | {100*c[~m].mean():.0f}/{100*d[~m].mean():.0f}")
            print(f"  {a+'+'+b:10}","   ".join(o))
