# honest test for the position effect: the order of lines is fixed, so line position = line identity. Permute positions over LINES (n=14 per list), not cells.
from i10_position_cells import *
def prep(st,bbs,tasks):
    R=sum((cells(b,st,tasks) for b in bbs),[])
    G=defaultdict(list)
    for r in R: r["line"]=r["i"]*13; G[(r["bb"],r["t"],r["c"])].append(r)
    return [r for g in G.values() if len(g)>1 for r in g],G
def slope(R,G,posmap,key):
    xs,ys=[],[]
    for g in G.values():
        if len(g)<2: continue
        x=np.array([posmap[r["t"][:4]][int(round(r["line"]))] for r in g]); y=np.array([r[key] for r in g]); xs.append(x-x.mean()); ys.append(y-y.mean())
    x=np.concatenate(xs); y=np.concatenate(ys); return (x*y).sum()/(x*x).sum()
rng=np.random.default_rng(1)
for st in("IT","Sym","Flip"):
    for bbs in(("qwen",),("af3",),("qwen","af3")):
        for T in(["skit_s2i"],["minds14_fr","minds14_ko"],INT):
            R,G=prep(st,bbs,T); base={l:np.arange(14)/13 for l in("skit","mind")}
            b=slope(R,G,base,"y"); z=[slope(R,G,{l:rng.permutation(14)/13 for l in base},"y") for _ in range(400)]
            print(st,"+".join(bbs),"+".join(SH[t] for t in T),f"slope {b:+.2f}  line-level p={(1+np.sum(np.abs(z)>=abs(b)))/401:.3f}")
print("mean name share (class-centred) by line carrying the gold name, thirds of list: first5 / mid4 / last5")
for st in("IT","Sym"):
    for bb in("qwen","af3"):
        for T in(["skit_s2i"],["minds14_fr"],["minds14_ko"]):
            R,G=prep(st,(bb,),T); o=[[],[],[]]
            for g in G.values():
                m=np.mean([r["y"] for r in g])
                for r in g: o[0 if r["line"]<4.5 else 1 if r["line"]<8.5 else 2].append(r["y"]-m)
            print(" ",st,bb,SH[T[0]]," ".join(f"{np.mean(v):+.2f}(n{len(v)})" for v in o))
print("per seed raw correlation of cell name share with (name line - definition line)")
for st in("IT","Sym"):
    for bb in("qwen","af3"):
        for s in(1,2,3): 
            R=[r for r in cells(bb,st,INT) if r["s"]==s]; print(" ",st,bb,s,"r=%.2f"%np.corrcoef([r["dist"] for r in R],[r["y"] for r in R])[0,1],len(R))
