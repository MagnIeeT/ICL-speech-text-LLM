# per class recall by strategy and naming, and prediction share (sinks)
from common2 import *
for t in TASKS:
    print("==",SH[t],"recall % real/sym/gen (seed mean) and share-of-predictions real/sym/gen")
    for c in LAB[t]:
        X=[x for x in CL[t] if GOLD[x]==c]; line=f"{c[:20]:20}"
        for bb in("qwen","af3"):
            for st in("IT","Sym","Flip"):
                r=[np.mean([np.mean([cls((bb,st,s,n),x)==c for x in X]) for s in(1,2,3)]) for n in("real","sym","gen")]
                q=[np.mean([np.mean([cls((bb,st,s,n),x)==c for x in CL[t]]) for s in(1,2,3)])*len(CL[t])/len(X) for n in("real","sym","gen")]
                line+=f"| {bb[0]}{st} "+"/".join(f"{100*v:.0f}" for v in r)+" x"+"/".join(f"{v:.1f}" for v in q)
        print(line)
