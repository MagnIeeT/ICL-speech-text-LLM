# list-position bias: share of wrong answers whose chosen class is in first third / last third of prompt order vs uniform-over-wrong baseline
from common2 import *
print("mean normalised position (0 first,1 last) of wrong answer minus expected if wrong answers uniform; per seed")
for t in TASKS:
    L=LAB[t]; pos={c:i/(len(L)-1) for i,c in enumerate(L)}
    for bb in("qwen","af3"):
        for st in ST:
            o=[]
            for nm in("real","sym","gen"):
                v=[]
                for s in sd(st):
                    e=[(pos[cls((bb,st,s,nm),x)],(sum(pos.values())-pos[GOLD[x]])/(len(L)-1)) for x in CL[t] if cls((bb,st,s,nm),x) and cls((bb,st,s,nm),x)!=GOLD[x]]
                    v.append(np.mean([a-b for a,b in e]) if e else np.nan)
                o.append(nm+" "+" ".join(f"{a:+.2f}" for a in v))
            print(SH[t],bb,st," | ".join(o))
