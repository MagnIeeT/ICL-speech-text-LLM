# One checkpoint, regular prompt (names + definitions) against renamed classes (symbols, label1..N).
# Strict: only an exactly listed label counts as an answer. Paper: the scoring used in the paper (Y1).
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): from main_f1 import *
def strict(bb,st,s,v,t):
    n="real" if v=="both" else v; o=[]
    for x in BT[t]:
        z=P[(bb,st,s)][n].get(x); o.append(LAB[t].index(z[1]) if z and z[0]=="listed" else -1)
    return np.array(o)
G2={t:np.array([LAB[t].index(GOLD[x]) for x in BT[t]]) for t in TASKS}
print("% of clips, mean of 4 tasks and 3 runs")
for bb in bbs:
    for st in("IT","Sym","Flip"):
        for v in("sym","gen"):
            r=[]
            for s in SDS:
                for t in TASKS:
                    a=strict(bb,st,s,"both",t); b=strict(bb,st,s,v,t); A=a==G2[t]; B=b==G2[t]
                    r.append([A.mean(),B.mean(),(np.asarray(Y1[bb,st,s,v,t])==g[t]).mean(),(A&~B&(b>=0)).sum()/A.sum(),(A&~B&(b<0)).sum()/A.sum(),(~A&B).mean()])
            m=100*np.mean(r,0); print(f"{bb:4} {st:4} {v:3} regular {m[0]:.1f} renamed strict {m[1]:.1f} (paper scoring {m[2]:.1f}) | of regular-right: wrong class {m[3]:.0f}%, not a listed label {m[4]:.0f}% | regular wrong, renamed right {m[5]:.1f}% of clips")
