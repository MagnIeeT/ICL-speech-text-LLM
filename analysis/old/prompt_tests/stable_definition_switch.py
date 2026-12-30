# Method from the insight: a definition expert (Sym or Flip, names hidden) asked twice with two meaningless namings (symbols, label1..N).
# Same answer twice = the definitions are clear, take it. Different answers = definitions are not enough, ask the name expert (IT, or the same model with names).
from clue_views import *
import sys
BB=[sys.argv[1]] if len(sys.argv)>1 else ["qwen","af3"]; rng=np.random.default_rng(0); W=("right","wrong")
for bb in BB:
    g=lambda st,s,v,t,w="right":view(bb,st,s,w,v,t); R={}; ST={}
    for w in W:
        for t in TASKS:
            for s in SDS:
                for e in("Sym","Flip"):
                    a,b=g(e,s,"sym",t),g(e,s,"gen",t); m=(a==b)&(a>=0); ST.setdefault((e,t),{})[s]=(m,a==G[t],g("IT",s,"both",t)==G[t],g("IT",s,"name",t)==G[t],g(e,s,"both",t)==G[t])
                    for k,x in {f"{e} defs stable, else IT":g("IT",s,"both",t,w),f"{e} defs stable, else IT names only":g("IT",s,"name",t,w),f"{e} defs stable, else {e} with names":g(e,s,"both",t,w),f"{e} defs stable, else {e} names only":g(e,s,"name",t,w)}.items(): R.setdefault(k,{}).setdefault((w,t),[]).append(np.where(m,a,x)==G[t])
                for st in("IT","Sym","Flip"): R.setdefault(st+" alone",{}).setdefault((w,t),[]).append(g(st,s,"both",t,w)==G[t])
    R={k:{q:np.stack(v).astype(float) for q,v in d.items()} for k,d in R.items()}
    print(f"\n{bb}: is the definition answer stable? share of clips | when stable: definition answer right | when NOT stable: definition (symbols) / IT / IT names only / same model with names")
    for e in("Sym","Flip"):
        for t in TASKS:
            v=[ST[(e,t)][s] for s in SDS]; f=lambda i,neg:100*np.mean([(q[i][~q[0]] if neg else q[i][q[0]]).mean() for q in v])
            print(f"  {e:5}{t:13} {100*np.mean([q[0].mean() for q in v]):.0f}% | {f(1,0):.0f} | {f(1,1):.0f} / {f(2,1):.0f} / {f(3,1):.0f} / {f(4,1):.0f}   (IT on the stable clips {f(2,0):.0f})")
    print(f"{bb}: emotion / skit / french / korean, mean | minus IT [95%] seeds above IT | names wrong, mean")
    for k in R:
        D=[]
        for _ in range(800):
            s=rng.integers(0,3,3); D.append(100*np.mean([(lambda ix:(R[k][("right",t)][s][:,ix]-R["IT alone"][("right",t)][s][:,ix]).mean())(rng.integers(0,len(BT[t]),len(BT[t]))) for t in TASKS]))
        r=[100*R[k][("right",t)].mean() for t in TASKS]; d=[np.mean([R[k][("right",t)][s].mean()-R["IT alone"][("right",t)][s].mean() for t in TASKS]) for s in range(3)]
        print(f"  {k:36}"," / ".join(f"{x:.1f}" for x in r),f", {np.mean(r):.1f} | {100*np.mean(d):+.1f} [{np.percentile(D,2.5):.1f}, {np.percentile(D,97.5):.1f}] {sum(x>0 for x in d)}/3 | {np.mean([100*R[k][('wrong',t)].mean() for t in TASKS]):.1f}")
    # fair check: on the unstable clips, both definition prompts separately (AF3 often misspells symbols), against IT
    print(f"{bb}: Sym, unstable clips: definitions with symbols / with label1..N / IT with names | seeds where IT beats both")
    for t in TASKS:
        o=[]
        for s in SDS:
            a,b=g("Sym",s,"sym",t),g("Sym",s,"gen",t); m=~((a==b)&(a>=0)); o.append([100*(p==G[t])[m].mean() for p in(a,b,g("IT",s,"both",t))]+[100*(a<0)[m].mean()])
        o=np.array(o); print(f"  {t:13} {o[:,0].mean():.0f} / {o[:,1].mean():.0f} / {o[:,2].mean():.0f} | {(o[:,2]>o[:,:2].max(1)).sum()}/3 | symbol answer not readable {o[:,3].mean():.0f}%")
