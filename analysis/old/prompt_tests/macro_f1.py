# Correct names. Main results in accuracy and macro F1 from the same saved answers (classes without clips left out, invalid answers count as wrong).
from missing_definition import *
def f1(p,g):
    return 100*np.mean([2*((p==c)&(g==c)).sum()/((p==c).sum()+(g==c).sum()) for c in np.unique(g)])
def ac(p,g): return 100*(p==g).mean()
print("clips",{t:len(G[t]) for t in TASKS})
V=("both","half","name","gen","sym")
for nm,fn in(("ACCURACY",ac),("MACRO F1",f1)):
    print("\n"+nm+"  normal, half, names only, label1..N, symbols | half-none | gain over best single")
    for bb in bbs:
        for st in("IT","Sym","Flip"):
            T={v:np.array([[fn(MD[bb,st,s,"both",t] if v=="half" else view(bb,st,s,"right",v,t),np.asarray(G[t])) for t in TASKS] for s in SDS]) for v in V}
            b=np.max([T[v].mean(0) for v in("name","gen","sym")],0); idx=np.argmax([T[v].mean(0) for v in("name","gen","sym")],0)
            g=np.mean([[T["both"][s,j]-T[("name","gen","sym")[idx[j]]][s,j] for j in range(4)] for s in range(3)],1); h=(T["half"]-T["name"])
            print(f"{bb:5}{st:5}"," ".join(f"{T[v].mean():5.1f}±{T[v].mean(1).std(ddof=1):3.1f}" for v in V),f"| {h.mean():+5.1f} (tasks {np.round(h.mean(0),0)}) | {g.mean():+.1f}±{g.std(ddof=1):.1f}")
