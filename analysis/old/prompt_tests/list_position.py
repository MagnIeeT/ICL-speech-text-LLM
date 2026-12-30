# wrong-name test: is the name followed more when it is printed lower in the list? Lines keep a fixed order of definitions, so position = which line carries the gold class's name.
from per_task import *
rng=np.random.default_rng(0); I=TASKS[1:]
def cells(bb,st):
    out=[]
    for s in(1,2,3):
        run=AF3_FLIPPED[(st,s)] if bb=="af3" else f"2026-12-29/cf_qa_{st}_s{s}"; L=maps(bb,st,s,run)
        for t in I:
            m={k.lower():v.lower() for k,v in L[t].items()}; inv={v:k for k,v in m.items()}; g=np.array([GOLD[x] for x in BT[t]])
            for c in LAB[t]:
                A=X[(bb,st,s,t)][3:][:,g==c]/100; n=A.sum()
                if n>=3: out.append((t,c,s,LAB[t].index(inv[c]),A[1].sum()/n,n))   # line of the definition that now carries name c
    return out
def slope(C,pm):
    G=defaultdict(list)
    for t,c,s,p,y,n in C: G[(t,c)].append((pm["skit" if t=="skit_s2i" else "mind"][p],y))
    x=[];y=[]
    for v in G.values():
        if len(v)>1: a=np.array(v); a=a-a.mean(0); x+=list(a[:,0]); y+=list(a[:,1])
    x=np.array(x); y=np.array(y); return (x*y).sum()/(x*x).sum(),len(x)
for bb in("qwen","af3"):
    for st in("IT","Sym","Flip"):
        C=cells(bb,st); b={l:np.arange(14)/13 for l in("skit","mind")}; r,n=slope(C,b)
        z=np.array([slope(C,{l:rng.permutation(14)/13 for l in b})[0] for _ in range(2000)])
        thirds=[np.average([c[4] for c in C if lo<=c[3]<=hi]) for lo,hi in((0,4),(5,8),(9,13))]
        lo=[slope([c for c in C if c[3]!=k],b)[0] for k in range(14)]; ps=[slope([c for c in C if c[0]==t],b)[0] for t in I]
        print(f"{bb} {st:4} first to last line: {r:+.2f} p={np.mean(np.abs(z)>=abs(r)):.4f} (n={n} cells) | drop any line {min(lo):+.2f}..{max(lo):+.2f} | per task",[f"{v:+.2f}" for v in ps],"| name share by third of list",[f"{v:.2f}" for v in thirds])
