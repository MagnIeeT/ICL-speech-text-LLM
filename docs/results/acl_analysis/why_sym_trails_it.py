# Correct names, names + definitions prompt. Why does Sym trail IT? Idea to test: the definition misses information that the name has, and Sym does not use the name.
# Clips IT gets right and Sym gets wrong, split by what the SAME Sym model does with one clue: (A) definition alone right -> adding the real name broke it,
# (B) definition alone wrong, name alone right -> the name had what the definition lacked, (C) both alone wrong.
# definition alone = two meaningless namings (symbols, label1..N), each counts half. Control: same split for clips one Sym seed gets right and another wrong.
from clue_views import *
import itertools
rng=np.random.default_rng(0)
def ok(bb,st,s,v,t): return (view(bb,st,s,"right",v,t)==G[t]).astype(float)
def split(d,n): return np.array([d,(1-d)*n,(1-d)*(1-n)])          # per clip shares of A, B, C
CELL={}
for bb in("qwen","af3"):
    for t in TASKS:
        for s in SDS:
            i,y=ok(bb,"IT",s,"both",t),ok(bb,"Sym",s,"both",t); d=(ok(bb,"Sym",s,"sym",t)+ok(bb,"Sym",s,"gen",t))/2; n=ok(bb,"Sym",s,"name",t); p=split(d,n)
            loss=100*(p*(i*(1-y))).mean(1); win=100*(p*((1-i)*y)).mean(1); CELL[bb,t,s]=(loss,win)
    print(f"\n{bb}: percent of all clips. lost = IT right, Sym wrong; won = Sym right, IT wrong. A definition alone was enough | B only the name was enough | C neither")
    for t in TASKS+["mean of 4"]:
        L,W=[np.array([np.mean([CELL[bb,u,s][k] for u in(TASKS if t=='mean of 4' else [t])],0) for s in SDS]) for k in(0,1)]
        f=lambda X:" ".join(f"{m:5.1f}±{e:3.1f}" for m,e in zip(X.mean(0),X.std(0,ddof=1)))
        print(f"  {t:14} lost {L.sum(1).mean():5.1f} = {f(L)} | won {W.sum(1).mean():5.1f} = {f(W)} | net {(L-W).sum(1).mean():+5.1f} = {f(L-W)}")
    C=[]
    for a,b in itertools.permutations(SDS,2):
        r=[]
        for t in TASKS:
            i,y=ok(bb,"Sym",a,"both",t),ok(bb,"Sym",b,"both",t); d=(ok(bb,"Sym",b,"sym",t)+ok(bb,"Sym",b,"gen",t))/2; r.append(100*(split(d,ok(bb,"Sym",b,"name",t))*(i*(1-y))).mean(1))
        C.append(np.mean(r,0))
    C=np.array(C); print(f"  control, one Sym seed right and another wrong: {C.sum(1).mean():.1f} = "+" ".join(f"{x:.1f}" for x in C.mean(0)))
print("\nPer class. info = name alone minus definition alone, measured on FLIP models only (not IT, not Sym). gap = IT minus Sym, normal prompt. Points.")
for bb in("qwen","af3"):
    R=[]
    for t in TASKS:
        for c,nm in enumerate(LAB[t]):
            m=G[t]==c
            if m.sum()<3: continue
            q=lambda st,v:100*np.mean([ok(bb,st,s,v,t)[m].mean() for s in SDS])
            R.append((t,nm,int(m.sum()),q("Flip","name")-(q("Flip","sym")+q("Flip","gen"))/2,q("IT","both")-q("Sym","both"),q("Sym","name"),(q("Sym","sym")+q("Sym","gen"))/2,q("Sym","both"),q("IT","both"),q("IT","name"),(q("IT","sym")+q("IT","gen"))/2))
    x,y=np.array([r[3] for r in R]),np.array([r[4] for r in R]); T=np.array([r[0] for r in R])
    rk=lambda v:np.argsort(np.argsort(v)); print(f"{bb}: {len(R)} classes, rank correlation info vs gap {np.corrcoef(rk(x),rk(y))[0,1]:+.2f}",{t:round(np.corrcoef(rk(x[T==t]),rk(y[T==t]))[0,1],2) for t in TASKS})
    for lo,hi,nm in((-101,-10,"definition better by 10+"),(-10,10,"about equal"),(10,101,"name better by 10+")):
        k=(x>=lo)&(x<hi); print(f"   {nm:26} {k.sum():3} classes, IT minus Sym {y[k].mean() if k.any() else float('nan'):+.1f}")
    print("   largest gaps (share of task gap = clips x gap):  class, clips | Sym: name, definition, both | IT: name, definition, both")
    for r in sorted(R,key=lambda r:-r[4]*r[2]/len(BT[r[0]]))[:9]: print(f"     {r[0]:13}{r[1]:26}{r[2]:4} | {r[5]:4.0f} {r[6]:4.0f} {r[7]:4.0f} | {r[9]:4.0f} {r[10]:4.0f} {r[8]:4.0f} | adds {r[4]*r[2]/len(BT[r[0]]):+.1f} to that task")
print("\nIT minus Sym, mean of 4 tasks, per seed: total, part from sad, part from branch_address, rest")
for bb in("qwen","af3"):
    o=[]
    for s in SDS:
        d={t:100*(ok(bb,"IT",s,"both",t)-ok(bb,"Sym",s,"both",t)) for t in TASKS}; one=lambda c:sum((d[t]*(G[t]==list(LAB[t]).index(c))).mean() for t in TASKS if c in LAB[t])/4
        a=np.mean([d[t].mean() for t in TASKS]); o.append([a,one("sad"),one("branch_address"),a-one("sad")-one("branch_address")])
    o=np.array(o); print(f"  {bb}: "+" | ".join(f"{n} {o[:,k].mean():+.1f} ± {o[:,k].std(ddof=1):.1f}" for k,n in enumerate(("total","sad","branch_address","rest"))))
