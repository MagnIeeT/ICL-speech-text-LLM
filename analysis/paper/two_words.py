# sad (RAVDESS) and branch_address (Skit): recall and top wrong answer per prompt, both models; and the IT-Sym gap and Sym's gain in macro F1 without the clips of these two classes. Correct names. Usage: python two_words.py [OUT.json]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from main_f1 import *
W=(("ravdess_song","sad"),("skit_s2i","branch_address")); VV=("both","name","gen","sym","half")
for t,c in W:
    k=LAB[t].index(c); print(f"\n{c} ({(g[t]==k).sum()} clips): {DEF[t][c]!r}")
    for bb in bbs:
        for st in STR:
            o=[]
            for v in VV:
                if st=="base" and v=="half": continue
                a=np.concatenate([Y1[bb,st,s,v,t][g[t]==k] for s in sd(st)]); per=[round(100*(Y1[bb,st,s,v,t][g[t]==k]==k).mean()) for s in sd(st)]; w=Counter(LAB[t][x] if x>=0 else "none" for x in a if x!=k).most_common(1)
                o.append(f"{v} {100*(a==k).mean():.0f} {per}"+(f" ->{w[0][0]} {100*w[0][1]/len(a):.0f}" if w else ""))
            print(f"  {bb:5}{st:5}"," | ".join(o))
keep={t:np.array([i for i in range(len(g[t])) if (t,LAB[t][g[t][i]]) not in W]) for t in TASKS}
def F(bb,st,s,v,t,i=None): i=np.arange(len(g[t])) if i is None else i; return f1(Y1[bb,st,s,v,t][i],g[t][i],K[t])
print("\nmacro F1, mean of four tasks: all clips -> without the two classes")
for bb in bbs:
    for a,b in(("IT","Sym"),("IT","Flip")):
        r=[[np.mean([F(bb,a,s,"both",t,q and q[t])-F(bb,b,s,"both",t,q and q[t]) for t in TASKS]) for s in SDS] for q in(None,keep)]; print(f"  {bb:5}{a}-{b} normal",[f"{np.mean(x):+.1f} ± {np.std(x,ddof=1):.1f}" for x in r])
    for st in("IT","Sym","Flip"):
        r=[]
        for q in(None,keep):
            B_={t:max(("name","gen","sym"),key=lambda v:np.mean([F(bb,st,s,v,t,q and q[t]) for s in SDS])) for t in TASKS}; r.append([np.mean([F(bb,st,s,"both",t,q and q[t])-F(bb,st,s,B_[t],t,q and q[t]) for t in TASKS]) for s in SDS])
        h=[[np.mean([F(bb,st,s,"half",t,q and q[t])-F(bb,st,s,"name",t,q and q[t]) for t in TASKS]) for s in SDS] for q in(None,keep)]
        print(f"  {bb:5}{st:5} gain",[f"{np.mean(x):+.1f}" for x in r],"half-none",[f"{np.mean(x):+.1f}" for x in h])
if len(sys.argv)>1:   # recall of the class (%) and macro F1 of its task, mean over runs
    json.dump({f"{bb}|{st}|{c}|{v}":dict(recall=float(np.mean([100*(Y1[bb,st,s,v,t][g[t]==LAB[t].index(c)]==LAB[t].index(c)).mean() for s in sd(st)])),f1=float(np.mean([F(bb,st,s,v,t) for s in sd(st)]))) for bb in bbs for st in("IT","Sym","Flip") for t,c in W for v in VV},open(sys.argv[1],"w"),indent=1)
