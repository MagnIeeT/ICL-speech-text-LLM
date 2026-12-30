from common2 import *
t="ravdess_song"
print("ravdess: % of clips answered 'calm' under real | flip (name 'calm' said) | sym/gen class calm; expected flip = rate its definition class chosen under gen")
for bb in("qwen","af3"):
    for st in ST:
        for s in sd(st):
            k=(bb,st,s); p=perm(*k,t); inv={b:a for a,b in p.items()}
            r=Counter(cls(k+("real",),x) for x in CL[t]); f=Counter((D[k+("flip",)].get(x) or {}).get("name") for x in CL[t]); g=Counter(cls(k+("gen",),x) for x in CL[t]); y=Counter(cls(k+("sym",),x) for x in CL[t])
            c0=[x for x in CL[t] if GOLD[x]==inv["calm"]]
            print(bb,st,s,"real",r["calm"],"flip",f["calm"],"sym",y["calm"],"gen",g["calm"],"| 'calm' sits on def of",inv["calm"],"recall there flip",round(np.mean([D[k+("flip",)][x]["name"]=="calm" for x in c0 if x in D[k+("flip",)]]),2),"| real recall of calm by gold; true calm answered:",Counter(cls(k+("real",),x) for x in CL[t] if GOLD[x]=="calm").most_common(3), "neutral->",Counter(cls(k+("real",),x) for x in CL[t] if GOLD[x]=="neutral").most_common(2))
