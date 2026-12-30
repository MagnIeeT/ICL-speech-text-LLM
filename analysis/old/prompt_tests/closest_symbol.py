# Simple fix: match every answer to the closest listed label (edit distance). Symbols and label1..N, one checkpoint.
import contextlib,io,re
with contextlib.redirect_stdout(io.StringIO()): from main_f1 import *
c0=lambda z:re.sub(r"[^a-z0-9]","",str(z).lower())
def close(raw,sh):
    r=c0(raw.split(":")[0]); d=sorted((ed(r,c0(v))/max(len(r),len(c0(v)),1),c) for c,v in sh.items()); return d[0][1]
print("accuracy x100, 4 tasks and 3 runs | per task: emotion, Skit, French, Korean")
for bb in bbs:
    for st in("IT","Sym","Flip"):
        for v in("sym","gen"):
            A,B,R=[],[],[]
            for s in SDS:
                q=P[(bb,st,s)][v]; q0=P[(bb,st,s)]["real"]
                R.append([np.mean([x in q0 and q0[x][0]=="listed" and q0[x][1]==GOLD[x] for x in BT[t]]) for t in TASKS])
                A.append([np.mean([x in q and q[x][0]=="listed" and q[x][1]==GOLD[x] for x in BT[t]]) for t in TASKS])
                B.append([np.mean([x in q and (q[x][1] if q[x][0]=="listed" else close(q[x][3],shown(v,t)))==GOLD[x] for x in BT[t]]) for t in TASKS])
            f=lambda M:f"{100*np.mean(M):.1f} ("+" ".join(f"{100*m:.0f}" for m in np.mean(M,0))+")"
            print(f"{bb:4} {st:4} {v} regular {f(R)} | strict {f(A)} | closest label {f(B)}")
