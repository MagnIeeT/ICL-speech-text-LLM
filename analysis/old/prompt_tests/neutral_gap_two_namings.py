# control: how much does the banking gap between strategies move between two meaningless namings (symbols vs label1..N)?
from lib import *
P=table(); BT={t:sorted(x for x in KEEP if x[0]==t) for t in TASKS[1:]}
for bb in("qwen","af3"):
    A={}
    for st in("IT","Sym","Flip"):
        for n in("sym","gen"):
            A[(st,n)]=[np.mean([np.mean([(lambda e:bool(e) and (e[2] or e[1])==GOLD[x])(P[(bb,st,s)][n].get(x)) for x in BT[t]]) for t in BT])*100 for s in(1,2,3)]
    for st in("IT","Sym","Flip"): print(bb,st,"symbols %.0f (seeds %s) label1..N %.0f (seeds %s)"%(np.mean(A[(st,"sym")]),[round(v) for v in A[(st,"sym")]],np.mean(A[(st,"gen")]),[round(v) for v in A[(st,"gen")]]))
    for a in("Sym","Flip"): print("   %s-IT credited gap: symbols %+.0f, label1..N %+.0f"%(a,np.mean(A[(a,"sym")])-np.mean(A[("IT","sym")]),np.mean(A[(a,"gen")])-np.mean(A[("IT","gen")])))
