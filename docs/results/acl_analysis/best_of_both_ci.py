# error ranges for the combinations that matter; control: three meaningless tags, no real names at all (Qwen Sym only, sym2 = second symbol draw)
from best_of_both import *
for s in S:
    for t in TASKS:
        ix={c:i for i,c in enumerate(LAB[t])}
        Y[("qwen","Sym",s,"sym2",t)]=np.array([ix.get((lambda e:(e[2] or e[1]) if e else None)(P[("qwen","Sym",s)]["sym2"].get(x)),-1) for x in BT[t]])
three_p=lambda st:(lambda bb,w:[[(bb,st,s,w),(bb,st,s,"sym"),(bb,st,s,"gen")] for s in S])
idea=T["your idea: IT names, Sym symbols, Flip symbols"]
M={"IT names":one("IT"),"Sym names":one("Sym"),"Flip names":one("Flip"),"IT+Sym+Flip":idea,"Sym 3 prompts":three_p("Sym"),"Flip 3 prompts":three_p("Flip"),"IT 3 prompts":three_p("IT")}
def H(f,bb,w): return {t:np.stack([100.*(vote(ms,t)==G[t]) for ms in f(bb,N[w])]) for t in TASKS}
C={(k,bb,w):H(f,bb,w) for k,f in M.items() for bb in("qwen","af3") for w in("right","wrong")}
def diff(a,b,bb,w,ts,n=1000):
    A,B=C[(a,bb,w)],C[(b,bb,w)]; r=np.random.default_rng(0); d=[]
    p=np.mean([A[t].mean()-B[t].mean() for t in ts])
    for _ in range(n): d.append(np.mean([(lambda i:A[t][r.integers(0,len(A[t]),len(A[t]))][:,i].mean()-B[t][r.integers(0,len(B[t]),len(B[t]))][:,i].mean())(r.integers(0,len(G[t]),len(G[t]))) for t in ts]))
    return f"{p:+.0f} [{np.percentile(d,2.5):.0f},{np.percentile(d,97.5):.0f}]"
for nm,ts in(("banking",TASKS[1:]),("emotion",TASKS[:1])):
    print(nm)
    for a,b in(("Sym 3 prompts","IT names"),("Sym 3 prompts","Sym names"),("Sym 3 prompts","Flip names"),("Sym 3 prompts","IT+Sym+Flip"),("Flip 3 prompts","IT names"),("Flip 3 prompts","Flip names"),("IT+Sym+Flip","IT names"),("IT+Sym+Flip","Flip names")):
        print(f"   {a+' minus '+b:34}"," | ".join(f"{bb} right {diff(a,b,bb,'right',ts)} wrong {diff(a,b,bb,'wrong',ts)}" for bb in("qwen","af3")))
print("per task right/wrong"); 
for k in M: print(f"   {k:15}"," | ".join(bb+" "+" ".join(f"{t[:4]+t[-2:]} {C[(k,bb,'right')][t].mean():.0f}/{C[(k,bb,'wrong')][t].mean():.0f}" for t in TASKS) for bb in("qwen","af3")))
q=[[("qwen","Sym",s,n) for n in("sym","sym2","gen")] for s in S]; print("control, Qwen Sym, three meaningless tags, no names:"," ".join(f"{t[:4]+t[-2:]} {np.mean([100*np.mean(vote(m,t)==G[t]) for m in q]):.0f}" for t in TASKS))
print("per seed, Sym 3 prompts banking right/wrong:",{bb:[f"{np.mean([C[('Sym 3 prompts',bb,'right')][t][i].mean() for t in TASKS[1:]]):.0f}/{np.mean([C[('Sym 3 prompts',bb,'wrong')][t][i].mean() for t in TASKS[1:]]):.0f}" for i in range(3)] for bb in("qwen","af3")})
