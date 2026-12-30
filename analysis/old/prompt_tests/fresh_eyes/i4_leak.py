# conflict: N rate vs expectation from a definition-only reader = P(class inv[g] | g) under neutral namings (same checkpoint). Both neutral namings as controls
from common2 import *
print("cell: N observed / expected(sym) / expected(gen) ; D observed / acc sym / acc gen")
for t in TASKS:
    for bb in("qwen","af3"):
        for st in("IT","Sym","Flip"):
            o=[]
            for s in(1,2,3):
                k=(bb,st,s); p=perm(*k,t); inv={b:a for a,b in p.items()}; F=D[k+("flip",)]
                N=np.mean([(F.get(x) or {}).get("name")==GOLD[x] for x in CL[t]]); Dd=np.mean([(F.get(x) or {}).get("name")==p[GOLD[x]] for x in CL[t]])
                e=[np.mean([cls(k+(n,),x)==inv[GOLD[x]] for x in CL[t]]) for n in("sym","gen")]; a=[np.mean([cls(k+(n,),x)==GOLD[x] for x in CL[t]]) for n in("sym","gen")]
                o.append("%4.1f/%4.1f/%4.1f ; %2.0f/%2.0f/%2.0f"%tuple(100*v for v in[N]+e+[Dd]+a))
            print(SH[t],bb,st," || ".join(o))
