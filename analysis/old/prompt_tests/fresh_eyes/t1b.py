from common2 import *
print("accuracy by naming; flip: N=answered gold name, D=answered name on gold definition; n'/d' = relative to own real-name answer")
for t in TASKS:
    print("==",t)
    for bb in("qwen","af3"):
        for st in ST:
            o=[]
            for s in sd(st):
                p=perm(bb,st,s,t); r=[]
                for n in("real","sym","gen"): r.append(np.mean([cls((bb,st,s,n),x)==GOLD[x] for x in CL[t]]))
                F=D[(bb,st,s,"flip")]; f=[(F.get(x) or {}).get("name") for x in CL[t]]
                r+= [np.mean([a==GOLD[x] for a,x in zip(f,CL[t])]),np.mean([a==p[GOLD[x]] for a,x in zip(f,CL[t])])]
                own=[cls((bb,st,s,"real"),x) for x in CL[t]]
                r+= [np.mean([a==w for a,w in zip(f,own) if w]),np.mean([a==p[w] for a,w in zip(f,own) if w])]
                o.append(r)
            print(f"{bb:5}{st:5}"," | ".join(" ".join(f"{100*v:3.0f}" for v in r) for r in o))
