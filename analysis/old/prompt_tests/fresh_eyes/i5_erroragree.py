# When two runs are both wrong on a clip, do they pick the same wrong class? chance-corrected within gold class
from common2 import *
import itertools
def ea(k1,k2,t):
    """same wrong class given both wrong & parsed; and chance = product of error distributions within gold class"""
    P=[(GOLD[x],cls(k1,x),cls(k2,x)) for x in CL[t]]; P=[(g,a,b) for g,a,b in P if a and b and a!=g and b!=g]
    if len(P)<8: return np.nan,np.nan,len(P)
    obs=np.mean([a==b for _,a,b in P]); 
    A=defaultdict(Counter);B=defaultdict(Counter);n=Counter()
    for g,a,b in P: A[g][a]+=1;B[g][b]+=1;n[g]+=1
    ch=sum(sum(A[g][c]*B[g][c] for c in A[g])/n[g] for g in n)/len(P)
    return obs,ch,len(P)
for t in TASKS:
    print("==",SH[t])
    for st in("IT","Sym","Flip"):
        line=f"{st:5}"
        for nm in("real","sym","gen"):
            v=[ea(("qwen",st,a,nm),("af3",st,b,nm),t) for a in(1,2,3) for b in(1,2,3)]; line+=f" | cross-model {nm} {np.nanmean([x[0] for x in v]):.2f} (sd {np.nanstd([x[0] for x in v]):.2f}, ch {np.nanmean([x[1] for x in v]):.2f}, n {np.mean([x[2] for x in v]):.0f})"
        print(line)
        line="     "
        for bb in("qwen","af3"):
            for nm in("real","sym","gen"):
                v=[ea((bb,st,a,nm),(bb,st,b,nm),t) for a,b in itertools.combinations((1,2,3),2)]; line+=f" | {bb} seeds {nm} {np.nanmean([x[0] for x in v]):.2f}"
            for n1,n2 in(("real","sym"),("real","gen"),("sym","gen")):
                v=[ea((bb,st,a,n1),(bb,st,a,n2),t) for a in(1,2,3)]; line+=f" | {bb} {n1}-{n2} {np.nanmean([x[0] for x in v]):.2f}"
        print(line)
