from common2 import *
t="ravdess_song"
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        for s in(1,2,3):
            k=(bb,st,s); p=perm(*k,t); F=D[k+("flip",)]; o=[]
            for c in LAB[t]:
                X=[x for x in CL[t] if GOLD[x]==c]
                f=lambda n: np.mean([cls(k+(n,),x)==c for x in X])*100
                top=Counter((F.get(x) or {}).get("name") for x in X).most_common(2)
                o.append(f"{c[:4]}[as {p[c][:4]}] real{f('real'):.0f} sym{f('sym'):.0f} gen{f('gen'):.0f} said:"+",".join(f"{str(a)[:4]}{100*b//len(X)}" for a,b in top))
            print(bb,st,s," | ".join(o)); print("     total said: real",{c[:4]:sum(cls(k+('real',),x)==c for x in CL[t]) for c in LAB[t]}," flip",{c[:4]:sum((F.get(x) or {}).get('name')==c for x in CL[t]) for c in LAB[t]})
